# The benchmarks

[Back to the README](../README.md)

All problems are MHD (HLLD solver, second-order), 3D except the 2D Orszag-Tang
runs. Runs stop after a fixed number of cycles (`nlim`), so cost doesn't depend
on the time step. The linear-wave runs size the domain so that every run has
the same cubic cells.

| Benchmark | Code | What it measures |
|---|---|---|
| `athena-mhd-node`, `athenak-mhd-node` | both, CPU | Weak scaling 1, 2, 4, … ranks up to a full node, 64³ cells/rank (Athena++ in 32³ MeshBlocks, AthenaK in one 64³ block). The 1-rank number is single-core speed; the falloff shows memory-bandwidth saturation. |
| `*-mhd-multinode` | both, CPU | Weak scaling 1, 2, 4, … full nodes (up to `max_nodes`). Shows the interconnect. |
| `athenak-mhd-hybrid` | AthenaK, CPU | Full node, ranks × OpenMP threads = cores (1×64, 2×32, …), same work per core. `zcps_per_rank` grows with threads; compare `zcps` or `efficiency`. |
| `athena-blast-amr` | Athena++, CPU | Blast wave: 256³ root in 32³ MeshBlocks with 3 levels of AMR on a full node (exercises refinement and load balancing), then the same problem on a uniform 1024³ mesh, the finest AMR resolution, on `max_nodes` nodes. The uniform step needs roughly 650–950 GB in total; its `node_rss_gb` gives the smallest node count that fits. Compare `s_per_cycle` × `ranks` (rank-seconds per cycle). |
| `athenak-blast` | AthenaK, CPU | The same blast wave on a uniform 512³ mesh only (about 70–100 GB). AthenaK can only refine on density, which is uniform in this problem (`drat = 1`). Both codes use the same setup: unit cube, radius 0.1, sharp edge, B along x. |
| `*-ot2d` | both, CPU | 2D Orszag-Tang vortex, 4096² in 64² MeshBlocks, strong scaling on 1, 2, 4 full nodes (up to `max_nodes`). |
| `*-ot2d-mb32` | both, CPU | 2D Orszag-Tang sized to the node, in 32² MeshBlocks with square cells on the unit square. On the largest node count each rank gets the fewest blocks *k* that make the block grid square; on 4 nodes that is 512² with *k* = 1 for 64 cores/node, 1024² with *k* = 2 for 128, 1536² with *k* = 6 for 96. Strong scaling on 1, 2, 4 nodes (up to `max_nodes`); small and communication-heavy. |
| `athena-io-hdf5` | Athena++ | Same run with and without an HDF5 dump every 2 cycles. The wall-time difference is the I/O cost. Needs HDF5: the toolchain's, or one glaux builds (see HDF5 below). |
| `athenak-gpu-size` | AthenaK, GPU | One GPU, 32³ to 512³ cells. Shows where the GPU saturates. 512³ may not fit in 40 GB of GPU memory. |
| `athenak-gpu-node` | AthenaK, GPU | Weak scaling 1 to all GPUs on a node, 256³/GPU. |
| `athenak-gpu-multinode` | AthenaK, GPU | Weak scaling over full GPU nodes. |
| `athenak-gpu-blast` | AthenaK, GPU | All GPUs of a node: the blast wave on a uniform 512³ mesh in 128³ MeshBlocks. |
| `athenak-gpu-ot2d` | AthenaK, GPU | 2D Orszag-Tang vortex, 8192² in 512² MeshBlocks, strong scaling on 1, 2, 4 full GPU nodes (up to the GPU `max_nodes`). |

Each benchmark is one Slurm job script (`job.sh` in its run directory), and
each sweep point is one `srun` step. Steps run in their own subdirectory, so
restart and output files don't collide.

`submit` puts benchmark jobs that ask for the same resources (device, nodes,
tasks per node, CPUs and GPUs) into one job array, `runs/<machine>/arrays/
<stamp>/bench-<device>-<nodes>n-<i>.sh`, with one task per benchmark. A job
may have its time limit raised by at most a factor of 2
(`glaux.py: ARRAY_TIME_STRETCH`) to join an array: the longest job sets the
array's limit, every job at least half as long joins it, and the rest form
further arrays the same way. The grouping is worked out from the benchmark
definitions on each submit, so nothing needs changing when the benchmarks do.
Each task still logs to `slurm-<jobid>.out` in its benchmark's run directory,
so `collect` reads arrays and single jobs alike. An array waits on every build
its tasks need (`build_mode = job`), so one failed build holds the whole array
back. A job with nothing to share with is submitted on its own.

Builds (`benchmarks.py: ATHENA_BUILDS / ATHENAK_BUILDS`):

- Athena++ needs one executable per problem, so there are `linwave`,
  `linwave-hdf5`, `blast` and `ot`. Each is built in a private copy of the source
  tree, because `configure.py` writes into the tree. Athena++ is built with MPI
  only (no `-omp`) and always runs one rank per core: `-omp` makes it request
  `MPI_THREAD_MULTIPLE`, which can slow communication.
- AthenaK has `cpu` (MPI + Kokkos Serial), `cpu-omp` (+ OpenMP), `cpu-blast`,
  `gpu` and `gpu-blast`. The blast problem is not built into AthenaK, so it
  needs `-DPROBLEM=fluids/blast`.

Where builds happen is set by `build_mode` in the `.cluster` file:

- `login` (default): `glaux.py` compiles in the current shell before
  submitting, logging to `builds/<machine>/<code>-<variant>/build.log`. Use
  this where compute nodes have no compilers, e.g. Princeton Research
  Computing clusters. If a build fails, the benchmarks that need it are
  skipped and the others are still submitted.
- `job`: each build is a Slurm job on a compute node, and the runs wait on it
  with `--dependency=afterok`.

`build_mode_cpu` and `build_mode_gpu` in the `.cluster` file set the mode per
device and win over `build_mode`; `--build-mode` wins over everything. Use them
where CPU and GPU builds need different places, e.g. CPU on the login node and
GPU as jobs on a GPU node. On Stellar every build is `login`, and the GPU build
has to happen on the login node `stellar-vis1`, so run `build` and `submit`
from there.

**HDF5.** The `athena-io-hdf5` benchmark needs a parallel HDF5 built with the
toolchain's compiler and MPI. If the toolchain has one (an `hdf5` module is
loaded, or `HDF5_DIR`, `HDF5_ROOT` or `HDF5DIR` is set), `glaux.py` uses it.
If not, `build_hdf5` decides, in the `[slurm]` section of the `.cluster` file
or of `user.ini` (or `[<cluster> slurm]`; `user.ini` wins):

- `ask` (default): in a terminal, `build` and `submit` ask whether to build
  HDF5 from the `codes/hdf5` submodule into `<build_root>/<machine>/hdf5`.
  Without a terminal, or with `--dry-run`, the HDF5 benchmarks are skipped
  with a note. Declining skips them for that run only.
- `yes`: build it without asking.
- `no`: never; only the toolchain's `athena_hdf5` flags count, and the
  benchmark is skipped if they are empty.

The build uses the same `build_mode` as the other builds, once per machine
(`--rebuild` leaves it alone; `clean` removes it with the rest), and the
Athena++ HDF5 build waits for it. A toolchain with no `athena_hdf5` gets
`-hdf5 --hdf5_path=$HDF5DIR --lib_path=$HDF5DIR/lib64`, and the job scripts
set `HDF5DIR` and `LD_LIBRARY_PATH` to the install. A toolchain that already
sets `HDF5DIR={build_dir}/hdf5` in `env` builds it the same way, without a
prompt. `scripts/build_hdf5.sh` still works on its own.

With `login`, `-xHost` and `Kokkos_ARCH_NATIVE` target the login node's CPU.
If the compute nodes differ, name their arch in the toolchain, e.g.
`--cflag=-xSAPPHIRERAPIDS` or `-DKokkos_ARCH_SPR=ON`. The GPU arch is always
explicit (`-DKokkos_ARCH_HOPPER90=ON`, etc.), so login-node GPU builds are fine.

## Cleaning up builds

A build is not redone when its toolchain changes, so use `submit --rebuild`
for that. To delete builds instead, `./glaux.py clean`:

```bash
./glaux.py clean della_genoa_GCC-13-OpenMPI --dry-run     # list what would go, with sizes
./glaux.py clean della_genoa_GCC-13-OpenMPI               # remove all of its builds (asks first)
./glaux.py clean stellar_a100_NVHPC-OpenMPI --device gpu     # only the GPU builds
./glaux.py clean stellar_a100_NVHPC-OpenMPI --bench 'athenak-gpu-*'
./glaux.py clean stellar_a100_NVHPC-OpenMPI --orphans -y     # also builds of renamed or deleted machines
```

It removes only `builds/<machine>/<code>-<variant>/` directories, never run
directories, logs or `results/*.csv`. A build whose Slurm build job is still
queued or running is skipped. Without a terminal it needs `--yes`. `submit`
rebuilds whatever is missing.

A build is skipped when the toolchain leaves the flags it needs empty, e.g. no
GPU benchmarks for a toolchain without `ATHENAK_GPU_CMAKE_FLAGS`.
