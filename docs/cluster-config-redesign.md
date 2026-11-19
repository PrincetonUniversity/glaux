# Plan: one cluster file per cluster, with node-type and toolchain sections (no .env files)

## Files: ONE file per cluster
- della: a single `machines/della.cluster`. `della-amd.cluster` and `della-intel.cluster` are deleted (merged in as `[node:genoa]`, `[node:cascade]`).
- Likewise a single `stellar.cluster` and a single `tiger.cluster`. No `.env` files remain.
- Final `machines/` = `TEMPLATE.cluster`, `della.cluster`, `stellar.cluster`, `tiger.cluster`.

## Context
On della, `della.cluster`, `della-amd.cluster` and `della-intel.cluster` are three ~60-line copies differing in ~6 values. The cluster is
inferred from the filename prefix (`name.split("_",1)[0]`, `cluster_family`, `startswith(cluster+"-")` in glaux.py and setup_wizard.py).
GPU data sits in a different file from the CPU nodes (amd/intel set `gpus_per_node=0`, so `Machine.can_build` refuses GPU there).
Architecture flags are hard-coded in ~90%-duplicated bash .env files and read by sourcing them in a subshell (`read_env_vars`).

Decisions (user): (1) per-node-type sections in ONE file per cluster; (2) toolchain (modules, compiler flags) moves into the
cluster file and .env files go away. Reviewed by Oscar (Systems Architect persona); his subtractions are folded in below.

## Target shape (machines/della.cluster)
```ini
[slurm]                 # shared defaults; precedence: [slurm] < [node:X] < user.ini
[paths]
[node:genoa]            # partition, extra, cores_per_node, max_nodes
[node:cascade]          # extra incl. --constraint=cascade and --exclude=...
[node:a100]             # gpus_per_node, gpu_extra, cores_per_node, max_nodes
[toolchain:aocc-ompi]
nodes = genoa
modules = gcc-toolset/14 aocc/5.0.0 openmpi/aocc-5.0.0/4.1.6 hdf5/aocc-5.0.0/openmpi-4.1.6/1.14.4
athena = --cxx=aocc --cflag=-march=znver4
athena_hdf5 = ...
athenak_cpu = -DCMAKE_CXX_COMPILER=mpicxx -DAthena_ENABLE_MPI=ON -DKokkos_ARCH_ZEN4=ON
env = OMP_PROC_BIND=close; OMP_PLACES=cores
[toolchain:nvhpc-cuda-ompi]   # nodes = a100; modules/modules_gpu, athenak_gpu, env/env_gpu (NVCC_WRAPPER_*, HDF5DIR, LD_LIBRARY_PATH)
```
Flags are spelled out (no `{arch}` templating, no `[machine:]` section, no `arch` key, no `hdf5 = module|build` switch).
Only placeholder kept: `$GLAUX_BUILD_ROOT`/`{build_dir}` for the NVHPC HDF5 prefix.

## Decisions
- 🪨 Machine name = `<cluster>_<node>_<toolchain>`; filename is the cluster. Removes `cluster_family` and the `-amd/-intel` prefix hacks.
  Old `build_root/<name>` dirs orphan (or one-line rename). user.ini `[della-amd slurm]` becomes `[della slurm]`.
- 🌿 Machines enumerated from `toolchain.nodes`. A toolchain needing GPU on a node with `gpus_per_node=0` fails at load.
- 🌿 Hard cut-over per cluster (a cluster is new-style iff it has `[toolchain:*]`); drop that branch once stellar/tiger are ported.
- 🌿 No `Kokkos_ARCH_NATIVE` on login builds: warn at load if present with `build_mode=login`.
- ⏳ Per-node user overrides (`[della:genoa slurm]`): add only if needed.

## Mechanism
- `render_setup(machine, device)` in glaux.py returns the `module purge; module load ...; export ...` lines (honouring the existing
  `GLAUX_GPU_ENABLED` contract: 0 for athena/hdf5 builds, per device for athenak). Replaces `read_env_vars` subshell with a direct dict read.
- job.sh (glaux.py ~677) inlines those lines instead of `source env_file` (job no longer depends on a repo path; note this in README).
  Build scripts (scripts/build_{athena,athenak,hdf5}.sh) take the rendered setup as a temp file/`ENV_SETUP` instead of `$ENV_FILE`.
- `Cluster` gains `nodes` and `toolchains`; `Machine = (cluster, node, toolchain)`. Callers needing cores/GPUs get the node, not the cluster:
  `benchmarks.define` (glaux.py ~213), `cmd_probe` (~1081), `sbatch_header` (~287), build_root/run_root keys (~194, 1152, 1193), setup_wizard.

## Sequence (walking skeleton first; one commit each)
1. Parser + `render_setup` + port only `della_genoa_aocc-ompi`; switch job.sh and one build script. Test: rendered lines equal the sourced legacy env.
2. Add `a100` node + NVHPC toolchain (GPU/CPU branches, HDF5DIR, export lines).
3. Port cascade; delete della-amd/della-intel files and `cluster_family`.
4. Port stellar (6 toolchains) and tiger; delete all .env, TEMPLATE.env, wizard env writing; update TEMPLATE.cluster, README (~335-414), user.ini.example.

## Verification
- `pytest tests/` (rewrite tests/test_environment.py, test_setup.py); per-machine equivalence test vs legacy env before deleting it.
- On della: list machines, `probe`, dry-run `build_command` and generated job.sh for genoa, cascade, a100; small build + `verify` for genoa.
- Check `build_hdf5.sh` prefix after rename.

## Status (2026-11-18)
- Steps 1-3 done together: della is a single `machines/della.cluster`; `della-amd`/`della-intel` files and all three della `.env` files are gone.
- Step 4 done: stellar and tiger are ported, and `.env` support is removed (`Machine`, `read_env_vars`, `TEMPLATE.env`). `setup` now writes `[node:cpu]` / `[node:gpu]` from `sinfo` into `TEMPLATE.cluster`, and adds a `[toolchain:*]` section per chosen MPI module (CUDA toolchains list the `gpu` node, others `cpu`). Old `[cpu]`/`[gpu]` cluster files are no longer read.
- tiger has one node type, `spr` (Sapphire Rapids, 112 cores), and one toolchain, `Intel-OneAPI-IntelMPI`; machine `tiger_spr_Intel-OneAPI-IntelMPI`. The old unconfirmed GPU numbers were dropped: with no GPU toolchain, a GPU node type would define no machine.
- Added after the plan: `cpu_node` on GPU node types (della rejects CPU-only jobs on A100 nodes; `a100` uses `cpu_node = genoa`), and `glaux.py setup-file <machine>` for `scripts/build_hdf5.sh`.
- The NVHPC toolchain pins `Kokkos_ARCH_ZEN2` (A100 nodes have AMD Rome CPUs) instead of `NATIVE`.
