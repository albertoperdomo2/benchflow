#!/usr/bin/env python3
"""
Generate a Mooncake-FAST25-format conversation trace that makes KV-cache
RESTORE PERFORMANCE (not GPU compute) the bottleneck — the regime where
GPUDirect Storage should beat POSIX-staged offloading.

Design rationale (see reports/gds-kv-cache-offload-report.html §12):
  - Long unique documents (32k tokens each) whose KV footprint far exceeds
    the GPU HBM (~1.9M tokens ≈ 232 GiB) and CPU tier (~2.0M tokens ≈ 256 GiB)
    budgets, so replays must be served by the NVMe tier.
  - Each document is replayed several times, spaced far enough apart that
    both the GPU and CPU tiers have evicted it — every replay is an external
    (NVMe) cache hit that skips prefill compute, making TTFT restore-bound.
  - Aggregate restore demand is sized near the local NVMe read ceiling
    (~6 GB/s Micron 7450 PRO), so the I/O path — not the GPU — is the
    bottleneck. POSIX staging (NVMe → page cache → user → pinned → HBM)
    must contend for host memory bandwidth and CPU; GDS DMAs NVMe → HBM.

Trace schema (identical to kvcache-ai/Mooncake FAST25 conversation_trace.jsonl):
  {"timestamp": <ms offset>, "input_length": N, "output_length": M,
   "hash_ids": [<chunk ids>, ...]}
Shared leading hash_ids ⇒ shared prefix content. aiperf's mooncake_trace
dataset type synthesizes deterministic content per hash id and replays the
schedule with --fixed_schedule.

KV sizing for Nemotron-Ultra-253B FP8 KV (fp8_e4m3, TP8): 128 KiB/token
(from the CPU tier config: 256 GiB / 2,097,152 tokens).

Sizing math (defaults below):
  corpus   = 480 docs × 32,000 tok × 128 KiB/tok ≈ 1.88 TiB  (fits 3.5 TiB NVMe tier)
  requests = 480 docs × 6 replays = 2,880
  restores = 2,400 replays × 4 GiB ≈ 9.4 TiB over 1,800 s ≈ 5.2 GB/s aggregate
  GPU tier holds ≈ 59 docs, CPU tier ≈ 64 docs — a doc replayed after its
  ~300 s spacing window is long gone from both DRAM tiers.
"""

import json
import random

# ---- tunables -------------------------------------------------------------
SEED = 20260707
N_DOCS = 480          # unique documents
N_REPLAYS = 6         # occurrences per document (first is a cold write)
DOC_ISL = 32000       # input tokens per document request
SYSTEM_CHUNK_TOKENS = 2000   # shared leading chunk (system prompt) across all docs
OUTPUT_LEN = 128      # short decode keeps the run restore-dominated
WINDOW_MS = 1800_000  # 30-minute profiling window
JITTER_MS = 250
TRACE_PATH = "gds-restore-storm-trace.jsonl"

random.seed(SEED)

# ---- corpus ---------------------------------------------------------------
# chunk hash ids: 0 = shared system chunk; doc d, chunk c -> id d*100 + c + 1
n_body_chunks = 8
body_chunk_tokens = (DOC_ISL - SYSTEM_CHUNK_TOKENS) // n_body_chunks

docs = []
for d in range(N_DOCS):
    hash_ids = [0] + [d * 100 + c + 1 for c in range(n_body_chunks)]
    docs.append(hash_ids)

# ---- schedule -------------------------------------------------------------
# Per-doc replays are spaced ~WINDOW/N_REPLAYS apart (≈300 s) so both DRAM
# tiers evict the doc between replays; jitter avoids thundering herds.
records = []
for d, hash_ids in enumerate(docs):
    spacing = WINDOW_MS / (N_REPLAYS + 1)
    for r in range(N_REPLAYS):
        t = int((r + 1) * spacing + random.uniform(0, JITTER_MS) + d * 37 % spacing)
        records.append({
            "timestamp": t,
            "input_length": DOC_ISL,
            "output_length": OUTPUT_LEN,
            "hash_ids": hash_ids,
        })

records.sort(key=lambda r: r["timestamp"])

with open(TRACE_PATH, "w") as f:
    for r in records:
        f.write(json.dumps(r, separators=(",", ":")) + "\n")

n = len(records)
isl_total = n * DOC_ISL
restore_bytes = (n - N_DOCS) * DOC_ISL * 131072
print(f"wrote {TRACE_PATH}: {n} records")
print(f"  ISL={DOC_ISL}, OSL={OUTPUT_LEN}, corpus={N_DOCS} docs × {N_REPLAYS} replays")
print(f"  KV corpus ≈ {N_DOCS * DOC_ISL * 131072 / 2**40:.2f} TiB "
      f"(GPU tier ≈ 0.23 TiB, CPU tier ≈ 0.25 TiB)")
print(f"  restore demand ≈ {restore_bytes / 2**40:.1f} TiB over {WINDOW_MS/1000:.0f}s "
      f"≈ {restore_bytes / WINDOW_MS / 1e3:,.0f} MB/s aggregate")
