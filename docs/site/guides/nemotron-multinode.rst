Benchmark Nemotron on two H100 nodes
====================================

The two RHOAI experiments use the same Nemotron Ultra 253B FP8 model, pinned
vLLM image, external Gateway and EPP routing, and WEKA 060826 AIPerf workload.
Each cell has one 1,800-second measurement at seed 42. A replica runs a complete
TP8 model on one node. Two replicas request 16 GPUs through Kueue.

.. list-table::
   :header-rows: 1

   * - Experiment
     - Configurations
     - Cells
   * - ``nemotron253-native-fs-multinode``
     - Native NVMe or CephFS at one or two replicas and concurrency 32 or 64
     - 8, run sequentially
   * - ``nemotron253-hbm-mooncake-multinode``
     - HBM only, Mooncake NVMe or Mooncake CephFS at two replicas and concurrency 32 or 64
     - 6, run sequentially

Prepare the target
------------------

The profiles select the Diadochos H100 nodes ending in ``mt46x`` and
``gjfjh`` in the ``h100-benchflow`` placement pool. Model pods, router pods
and target helper Jobs exclude the node ending in ``lljhv``. On another target,
author a deployment profile with that target's node names and storage.

* Install the NVIDIA DRA driver and the ``qwen3-tp8-gpus``
  ``ResourceClaimTemplate`` in the workload namespace. It must request eight
  ``gpu.nvidia.com`` devices per replica. Onboarding grants the target runner
  read access to that template and to allocations across the target. BenchFlow
  waits up to six hours for enough ready nodes with available GPUs and records
  the selection in the release owner. Kubernetes allocates the devices.
* Prepare the local XFS/NVMe directory
  ``/var/mnt/benchflow-nvme/benchflow-kv-cache/nemotron-multinode`` on each
  eligible node. The NVMe profiles use the ``benchflow-hostpath-runtime``
  service account and need permission to mount that directory. CephFS profiles
  create a release-scoped 6 TiB ReadWriteMany PVC using ``rook-cephfs-fast``.
* The Mooncake sidecars require the ``nvidia-legacy`` RuntimeClass for access
  to the driver libraries. Check that the external load balancer applies the
  study's 2,000-second idle timeout. A shorter listener timeout can interrupt
  requests during long prefills.

From a source checkout, use the registered target name to submit either matrix.

.. code-block:: bash

   bflow experiment run experiments/rhoai/offloading/nemotron253-native-fs-multinode.yaml --cluster psap-h100-diadochos --follow
   bflow experiment run experiments/rhoai/offloading/nemotron253-hbm-mooncake-multinode.yaml --cluster psap-h100-diadochos --follow

Each sealed child RunPlan records the claim template's complete spec and SHA-256
alongside the serving images and KServe presets. Replay checks that the target
has the same template, including device selectors. To restore a missing template
on another compatible target, extract it from a single saved child RunPlan,
review the namespace and spec, and have the target administrator create it.

.. code-block:: bash

   jq '.replay.platform.gpu_claim_template.manifest' run-plan.json > gpu-claim-template.json
   kubectl --context NEW_TARGET create -f gpu-claim-template.json

Interpret the storage comparison
--------------------------------

Native filesystem offload configures a 256 GiB CPU tier per replica, with one
block per chunk and 16 read and write threads. The HBM-only control has no
transfer connector. Each Mooncake model pod gets its own store sidecar, pod-IP
RPC endpoint and private directory. The store uses a ``256GB`` segment and
a 64 GiB restore buffer. Each rank has a ``4GB`` transfer buffer. NVMe sets
a 4 TiB logical quota per store, and CephFS sets 3 TiB per store on the shared
6 TiB claim. The native filesystem uses the available space directly.

The ``nemotron-fs-multinode`` metrics profile samples every 15 seconds. Check
request errors, completed sessions, per-replica traffic, positive cache readback
and disk or CephFS pressure before interpreting a throughput difference. Ceph
pool, OSD and MDS metrics also include activity from other workloads.

The Diadochos preflight returned pool I/O, health and OSD apply/commit latency.
MDS request counters and OSD client-operation latency counters were unavailable.
Treat an empty series as missing data. When moving the study to another target,
match the metrics profile's node and pool selectors to that cluster.
