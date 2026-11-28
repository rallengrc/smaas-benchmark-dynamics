---
title: "SMaaS Benchmark Dynamics: Rotor and Reactor TI-DeepONet"
description: "Runnable time-integrated DeepONet-compatible benchmark for rotor vibration and SMR-style transients, with adaptive ODE references, MPI sweeps, Apptainer, and Slurm."
keywords:
  - smaas
  - rotor dynamics
  - reactor transient
  - deeponet
  - ti-deeponet
  - mpi
  - slurm
  - apptainer
category: reference
last_updated: "2026-11-27"
author: "AI assistant using Copilot SDK in VS Code"
related:
  - ../../Projects/task-profiler/PLAN2.md
  - ../TI-DeepONet/README.md
  - ../TI-DeepONet/Codes/1D_KS/DON_TI.py
classification: 🟢🛡️ General
---

# 📌 SMaaS Benchmark Dynamics: Rotor and Reactor TI-DeepONet

> **Status:** Runnable synthetic transient benchmark with MPI and Slurm-ready
> packaging. Physical validation requires external solver or experiment data.  
> **Runtime target:** Bare-metal Slurm with rootless Apptainer.

## 🎯 TL;DR

This benchmark generates adaptive reference trajectories for a reduced rotor
model and a reduced reactor-transient model. A PyTorch TI-DeepONet-compatible
operator learns the instantaneous state derivative; the training data contract
mirrors the time-integration idea in the local `TI-DeepONet` reference.

The included equations are deterministic surrogate-pipeline fixtures. They are
not a certified rotordynamics, neutronics, or thermal-hydraulics solver.

## 🧱 Workload Contract

| Stage | Implementation | Input | Output |
|---|---|---|---|
| Reference integration | `dynamics.py` | Domain parameters | Adaptive DOP853 trajectories |
| Operator learning | `model.py` | State + parameters + time | Three-state derivative |
| Sweep placement | `mpi_sweep.py` | Case IDs + rank | Disjoint per-rank shard |
| Native kernels | `native/` | Rotor state and parameters | C++ RK4 and Fortran thermal probe |
| Submission | `slurm/job.sbatch` | Apptainer image | Per-rank checkpoints and rank-0 report |

## 🚀 Run Locally

```bash
.venv/bin/python3 -m pytest code/smaas-benchmark-dynamics/tests -v
.venv/bin/python3 code/smaas-benchmark-dynamics/run.py --smoke-test --device cpu
```

Production-shaped local run:

```bash
.venv/bin/python3 code/smaas-benchmark-dynamics/run.py \
  --domain both --cases 32 --steps 40 --epochs 5 \
  --work-dir code/smaas-benchmark-dynamics/results
```

MPI execution should be launched by an MPI implementation:

```bash
mpirun -n 4 .venv/bin/python3 code/smaas-benchmark-dynamics/run.py \
  --domain both --mpi --work-dir /shared/results
```

## 🧱 Apptainer and Slurm

```bash
cd code/smaas-benchmark-dynamics
apptainer build smaas-dynamics.sif Apptainer.hpc-deeponet.def
sbatch slurm/job.sbatch
```

The image is rootless at runtime, compiles the C++ RK4 and Fortran thermal
libraries during build, installs MPI development/runtime support, and runs a
non-root benchmark process on the cluster. Site paths and partition names in
`slurm/job.sbatch` are intentional template values that must be changed for the
target scheduler.

## 🧪 Data Path A — Seeded Adaptive ODE Cases

This is the reproducible default and must remain available. `generate_dataset()`
uses DOP853 to generate deterministic rotor or reactor trajectories:

```bash
.venv/bin/python3 code/smaas-benchmark-dynamics/run.py \
  --domain both --cases 32 --steps 40 --epochs 5 --seed 1234 \
  --device cpu --work-dir code/smaas-benchmark-dynamics/results/synthetic
```

The branch input is `[three states, three parameters]`, the trunk input is time,
and the target is the three-state derivative. `case_ids` prevent adjacent
trajectory samples from crossing the train/validation boundary.

On 2026-11-27, the default 32-case/40-step/five-epoch CPU run completed in 1.40
seconds for both domains. That result verifies pipeline plumbing, not physical
validity.

## 🌐 Data Path B1 — NASA IMS Bearing Measurements

### Source and retrieval

- Official catalog:
  <https://data.nasa.gov/dataset/ims-bearings>
- Tiny mirror used for a low-cost format check:
  <https://github.com/RicardoPSLopes/IMS-DATASET>
- Verified file URL:
  <https://raw.githubusercontent.com/RicardoPSLopes/IMS-DATASET/main/data/2004.02.12.10.32.39>
- The official archive remains the preferred provenance source. The mirror is
  used only to retrieve one small snapshot for inspection.

```bash
mkdir -p code/smaas-benchmark-dynamics/data/upstream/ims
curl -fL \
  "https://raw.githubusercontent.com/RicardoPSLopes/IMS-DATASET/main/data/2004.02.12.10.32.39" \
  -o code/smaas-benchmark-dynamics/data/upstream/ims/2004.02.12.10.32.39
```

### Tiny verification performed

The file was downloaded to temporary session storage. `numpy.loadtxt` produced
shape `(20480, 4)` and every value was finite. It is a 20 kHz, one-second
four-channel bearing-vibration snapshot.

For a loader-only experiment, the first three channels were reshaped into eight
80-point raw-state cases; time derivatives were calculated at 20 kHz and passed
through `train_model()` for one epoch. The run completed with 480 training and
160 validation samples. This proves the array/derivative/model interface, not
rotor physics, and the unnormalized acceleration losses are intentionally not
promoted as a quality result.

This is a real condition-monitoring signal, **not direct rotor displacement,
shaft speed or thermal-hydraulic ground truth**. Do not silently relabel it as
those quantities.

### Required transformation

1. Keep raw acceleration and the four channel/bearing mappings unchanged.
2. Add experiment, bearing, snapshot timestamp, sampling rate, sensor orientation
   and source checksum as case metadata.
3. Slice a complete snapshot into windows; use a case/group identifier shared by
   every window from the same experimental setup.
4. To train the existing three-state interface, use documented `acceleration`,
   `integrated velocity proxy` and `integrated displacement proxy` states. Record
   the integration method and its known drift/error.
5. Compute target derivatives with the recorded sample interval and the same
   filtering on train and holdout cases.
6. Split by experiment/configuration. Verify no snapshot or neighboring window
   leaks from a holdout experiment into training.

If true displacement or shaft-speed channels cannot be obtained, report the
adapter as a **bearing-vibration signal benchmark**, not a rotordynamics
surrogate validation.

## 🌐 Data Path B2 — NuSHRED Reactor Transients

### Source and retrieval

- Dataset page: <https://zenodo.org/records/15015236>
- DOI: `10.5281/zenodo.15015236`
- Verified archive: `NuSHRED_Datasets.zip`, 589,022,620 bytes
- License reported by the record: CC BY 4.0
- Public project described by the record:
  <https://github.com/ERMETE-Lab/NuSHRED>

The source archive is too large for a routine smoke test. First inspect its
record and checksum, then download it into local-only upstream storage:

```bash
mkdir -p code/smaas-benchmark-dynamics/data/upstream/nushred
curl -fL \
  "https://zenodo.org/api/records/15015236/files/NuSHRED_Datasets.zip/content" \
  -o code/smaas-benchmark-dynamics/data/upstream/nushred/NuSHRED_Datasets.zip
```

Expected MD5 from the Zenodo API:

```text
2511470ce99a3067e19b2bff4ce2b541
```

On 2026-11-27 the Zenodo metadata was checked and the file identity/license were
available, but the 589 MB payload was **not downloaded or parsed** in this
workspace. The reactor source is therefore metadata-verified, not yet
sample-verified.

### Required transformation

1. Select one named scenario (for example a loss-of-flow transient) and inspect
   its documentation before selecting channels.
2. Preserve `time`, `power`, `reactivity` or scenario parameter, and one named
   temperature signal; do not map unrelated state channels merely to reach three
   dimensions.
3. Preserve units, simulator/experiment version, transient ID, convergence status
   and source file.
4. Resample only when the model receives the original and resampled time axes.
   Derive derivatives after resampling and document the method.
5. Split by complete transient/parameter case.
6. Verify direct derivative MSE and a separate rolled-out trajectory error.

## 🔒 Correctness and Scope Gates

1. Adaptive reference states and derivatives are finite and deterministic.
2. Training and validation domains are split by cases before model fitting.
3. MPI shards are complete, disjoint, and rank-stable.
4. Slurm submission uses Apptainer without requiring a root daemon.
5. Native C++ and Fortran libraries are built only inside the Apptainer image;
   local synthetic execution uses the portable adaptive reference.
6. TI-DeepONet-compatible means derivative-operator training with a subsequent
   numerical integration boundary; it is not a byte-for-byte reimplementation
   of the upstream JAX paper code.
7. Synthetic losses do not establish rotor or nuclear safety validity.
