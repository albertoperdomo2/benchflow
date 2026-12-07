# Study catalogs

The llm-d EPP tracing and KV fallback campaigns and the RHOAI Qwen 3.6 tracing reproduction keep their named profiles and experiments here. These studies include pinned images, placement and workload settings for the hardware used by each campaign. Review those settings for your target.

From a checkout, include the study catalog with the installed profiles.

```bash
bflow profiles list --profiles-dir studies/profiles
bflow experiment validate studies/experiments/llm-d/epp-tracing/epp-tracing-v1-primary.yaml --profiles-dir studies/profiles
```

For repeated commands, set `BENCHFLOW_PROFILES_PATH` to the absolute path of `studies/profiles` in your shell. [Tracing study](../docs/epp-tracing-v1-study.md) · [Profile inheritance](../docs/site/concepts/profiles.rst)
