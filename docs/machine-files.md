# Machine files

[Back to the README](../README.md)

**`machines/<cluster>.cluster`** (INI, committed) holds the Slurm and
hardware settings of that cluster (partitions, extra `#SBATCH` lines, `srun`
binding flags, cores and GPUs per node, and the largest multi-node run to
submit) and its toolchains. See `TEMPLATE.cluster`. It holds nothing personal.

Every full-node step uses all of `cores_per_node` (one rank per core) or
`gpus_per_node` (one rank per GPU), so these must be right: on a 112-core
node, the intra-node sweep runs 1, 2, 4, …, 64, 112 ranks and the hybrid
sweep 112×1, 56×2, 28×4, 14×8, 7×16. `./glaux.py probe <cluster>`, run on the
cluster, compares them with `sinfo` (physical cores, not hyperthreads), and
every job prints a `WARNING` line if its node has a different core count.

**Node types and toolchains.** Everything about a cluster is in one
`machines/<cluster>.cluster` (della has AMD Genoa, Intel Cascade Lake and A100
GPU nodes; tiger has one node type): a `[node:<node>]` section per
node type (`partition`, `extra`, `cores_per_node`, `max_nodes`, and
`gpus_per_node` for GPU nodes) and a `[toolchain:<name>]` section per toolchain
(`nodes`, `modules`, `env` with one `NAME=value` per line, and the build flags
`athena`, `athena_hdf5`, `athenak_cpu`, `athenak_gpu`, `athenak_*_cxx`;
`modules_cpu`, `env_cpu`, `modules_gpu` and `env_gpu` add to the shared ones for
one device). Each node a toolchain lists is one machine,
`<cluster>_<node>_<toolchain>` (`della_genoa_AOCC-5.0-OpenMPI-4.1.6`); section
names cannot contain `_`. Settings layer as `[slurm]` < `[node:*]` < `user.ini`.
`glaux.py` writes the module and export lines from the toolchain into each job
script, and into `<build_root>/<machine>/setup-<device>.sh` for the build scripts
(`./glaux.py setup-file <machine>` prints it, e.g. for `scripts/build_hdf5.sh`).
A toolchain with `athenak_gpu` may only list node types that have GPUs; the
CPU benchmarks of a GPU machine run on the node type named by `cpu_node`.
`machines/della.cluster` is the worked example and `machines/TEMPLATE.cluster`
documents every key.

**`user.ini`** (INI, never committed) holds your own settings: Slurm account,
`mail_user`, and where runs and builds go. `glaux.py` reads the first of

1. `user.ini` in the repo (git-ignored), and
2. `~/.config/glaux/user.ini`,

and warns if both exist. `[slurm]` and `[paths]` apply to every cluster;
`[<cluster> slurm]` and `[<cluster> paths]` to one, and win over the shared
sections. Any key there overrides
the `.cluster` file:

```ini
[slurm]
mail_user = me@princeton.edu

[della slurm]
account      = mygroup
verify_extra = --qos=test

[della paths]
run_root = /scratch/gpfs/$USER/glaux/runs
```

**Arbitrary `#SBATCH` directives.** `[sbatch]` (every cluster) and
`[<cluster> sbatch]` (one) add `#SBATCH --<name>=<value>` lines to every job
script: build, run and verify. An empty value gives a bare flag. They come
last, so they win over the same option set elsewhere.
A `.cluster` file can have a plain `[sbatch]` section too (it applies to that
cluster); the user file's sections override it.

```ini
[della sbatch]
reservation = my-reservation
mem         = 0
exclusive   =
```

They have their own section because the keys in `[slurm]` are glaux settings
(`account`, `build_time`, `cpu_bind`, ...), not `sbatch` options, so a typo
there would not be caught. Names are lower-cased, and a name can appear only
once per section.

`./glaux.py list <machine>` prints the account, `mail_user`, `build_root` and
`run_root` in effect and the file each came from. Without `mail_user`, jobs
send no mail; without `account`, Slurm uses your default account. A test
fails if a committed `.cluster` file sets `account` or `mail_user`.

**Toolchain keys.** Besides `nodes`, `modules` and `env`, a toolchain sets
the build flags:

| Key | Used for |
|---|---|
| `athena` | Appended to `configure.py`, e.g. `--cxx=icpx --mpiccmd=mpiicpx`. Leave it empty to skip Athena++. |
| `athena_hdf5` | e.g. `-hdf5 --hdf5_path=$HDF5DIR`. Enables the I/O benchmark. Leave it empty to use the HDF5 that `build_hdf5` builds. |
| `athenak_cpu` | Compiler, MPI, CPU arch. Leave it out to skip AthenaK on CPU. |
| `athenak_gpu` | e.g. `nvcc_wrapper` + `-DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_HOPPER90=ON`. Leave it out to skip GPU runs. `@ATHENAK@` expands to the AthenaK source dir. |
| `athenak_cpu_cxx`, `athenak_gpu_cxx` | Optional extra compiler flags, passed whole as `-DCMAKE_CXX_FLAGS` so they may contain spaces, e.g. `-Xcudafe --diag_suppress=20012` to silence an nvcc warning. |

Other runtime settings (`OMP_PROC_BIND`, `I_MPI_*`, `UCX_*`, ...) go in `env`,
one `NAME=value` per line.

**Different modules for CPU and GPU.** When the two need different modules
(e.g. a CUDA-aware MPI installed only on GPU nodes, so CPU binaries must not
link it), put the shared ones in `modules`/`env` and the rest in
`modules_cpu`/`env_cpu` and `modules_gpu`/`env_gpu`. `glaux.py` writes the lines
for the device being built or run, at the top of each `job.sh` and in
`setup-<device>.sh` for the build scripts, so a binary is built and run in the
same environment. It also sets `GLAUX_GPU_ENABLED` (`1` for AthenaK GPU builds
and every GPU job, `0` otherwise), overriding your shell, for anything that
wants to branch on it. See the NVHPC toolchain in `machines/della.cluster`.

A machine with GPUs and a CUDA toolchain lets a bare `./glaux.py submit` build
and run Athena++ (CPU) and AthenaK (CPU and GPU) without asking which
toolchain. GPU jobs request GPUs with both `--gres=gpu:N` and
`--gpus-per-node=N`; set `gpus_per_node_flag = 0` in `[slurm]` to drop the
latter (della does).
