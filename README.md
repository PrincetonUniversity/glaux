# glaux: HPC cluster performance gauges with Athena++ and AthenaK

<img src="img/glaux.jpg" align="right" width="260" alt="A little owl perched on an olive branch under a full moon, with a spear and shield behind it">

A small, repeatable benchmark suite for sizing up a new cluster, and for
comparing compiler/MPI toolchains on it. It builds
[Athena++](https://github.com/PrincetonUniversity/athena) and
[AthenaK](https://github.com/IAS-Astrophysics/athenak) with each toolchain,
runs fixed-work MHD problems on CPUs and GPUs, and reports
**zone-cycles per second** (total, per MPI rank, and scaling efficiency).
GPU runs use one rank per GPU, so their per-rank rate is the per-GPU rate.

The name: *glaux* (γλαύξ) is Greek for the little owl, *Athene noctua*,
the companion and symbol of Athena. The suite keeps a close watch on how
Athena's codes perform.

Presently Glaux is tested on Princeton Research Computing (PRC) clusters.

## Quick start on a new cluster

### Tooling

`glaux.py` needs only Python 3.6+ and its standard library, so the `python3` on
any PRC login node is enough. For colors, tables and arrow-key menus, install
[rich](https://github.com/Textualize/rich) and
[questionary](https://github.com/tmbo/questionary) (Python 3.8+) with
[uv](https://docs.astral.sh/uv/), conda or pip. Output and results are the
same either way (details in [Python and optional packages](#python-and-optional-packages)):

```bash
git clone --recursive git@github.com:PrincetonUniversity/glaux.git && cd glaux
curl -LsSf https://astral.sh/uv/install.sh | sh   # once: installs uv (to ~/.local/bin)
uv run ./glaux.py setup                           # installs the packages on first use
# or: conda env create -f environment.yml
# or: pip install --user rich questionary
```

> **Renamed:** `glaux.py` was `bench.py`. The old name still works: it prints a
> deprecation warning to stderr and runs `glaux.py` with the same arguments, so
> existing commands and job scripts keep running. It will be removed in a
> future release.

### Setup

**Guided setup:** on the cluster's login node, `./glaux.py setup` walks through
steps 1–3 below and asks before each change:

- **user.ini.** It creates one from `user.ini.example`, offering your
  Slurm account from `sacctmgr`, and opens it in an editor you pick.
- **Cluster.** It guesses the cluster from Slurm or the hostname and
  writes `machines/<cluster>.cluster` with the node types (`cpu`, and `gpu`
  if `sinfo` shows GPUs) and their sizes from `sinfo`.
- **Toolchain.** You pick an MPI module from `module avail`, and it adds a
  `[toolchain:<Compiler>-<MPI>-<version>]` section (e.g.
  `[toolchain:GCC-OpenMPI-4.1.6]`) to the cluster file, with the matching
  compiler, HDF5 and, on GPU clusters, CUDA modules. The machine is
  `<cluster>_<node>_<toolchain>`: `cpu` for CPU toolchains, `gpu` for CUDA
  ones. On GPU clusters the default is the CUDA-aware Open MPI built with
  NVHPC that has the newest CUDA.
- **Check.** It runs `probe` and `list`, and offers to start
  `submit --verify`.

It never overwrites a file, and running it again shows what is already
set up. `--dry-run` prints what it would write. `--rebuild` makes the final
`submit --verify` recompile every executable even if a build exists (e.g.
after you edit a toolchain). `--debug` makes it use debug builds (see `submit --debug`). Off the cluster, use it
with `--cluster` and `--module-avail FILE`, where FILE is saved output of
`module -t avail 2>&1`; add `--module-show DIR` with saved
`module show <compiler> 2>&1` output as `DIR/show-<module with / as ->.txt`.
Modules a compiler module loads itself are loaded explicitly in the
toolchain; where `module show` wasn't available, a comment says so. The written
files are a starting point: `--verify` shows whether the module names and
flags work.

By hand:

```bash
git clone --recursive git@github.com:PrincetonUniversity/glaux.git glaux && cd glaux
# (an existing clone without the codes: git submodule update --init --recursive)

# 1. Your settings (once), then the cluster: node types and a toolchain
cp user.ini.example user.ini                                 # edit: account, mail_user
cp machines/TEMPLATE.cluster machines/della.cluster   # edit: node types, toolchains

# 2. Check the node sizes against Slurm, then what will run (add -v for
#    every srun command line)
./glaux.py probe della
./glaux.py list della_genoa_GCC-13-OpenMPI

# 3. Quick check: build, then run every executable on a tiny mesh for
#    exactly 1 cycle (one short, small job per device), and report PASS/FAIL.
#    With build_mode = login (the default) every executable is compiled
#    here first, which takes a while.
./glaux.py submit della_genoa_GCC-13-OpenMPI --verify   # also queues a job that
#    runs `collect --verify` once the checks end; read runs/.../report.out
./glaux.py collect --verify                        # or run it yourself

# 4. Build (on this login node) any missing executables, then submit the runs
./glaux.py submit della_genoa_GCC-13-OpenMPI
./glaux.py submit della_genoa_GCC-13-OpenMPI --bench 'athenak-gpu-*'   # or a subset

# 5. When jobs finish
./glaux.py collect                 # prints tables, writes results/della.csv
                                   # (skips unfinished steps; --all keeps them)
```

To compare toolchains, add more `[toolchain:*]` sections and pass the machines
to `submit`. With no machine named, `submit` offers those of the inferred
cluster.

Useful options:

| Option | Meaning |
|---|---|
| `--verify` | Quick check instead of benchmarks (see below) |
| `--dry-run` | Write job scripts and print the `sbatch` commands without submitting |
| `--device cpu\|gpu` | Only CPU or only GPU benchmarks |
| `--profiler map\|perf-report\|ddt\|nsys\|vtune` | Wrap steps in a profiler |
| `--profile-steps last\|all\|n064,...` | Which steps get profiled (default: the last, largest one) |
| `--build-mode login\|job` | Override the cluster's `build_mode` (see below) |
| `build` | Only build, e.g. to check a new toolchain compiles |
| `--rebuild` | Rebuild even if `BUILD_OK` exists (e.g. after `git submodule update --remote`) |
| `--debug` | Compile in debug mode (Athena++ `configure.py -debug`; AthenaK `CMAKE_BUILD_TYPE=Debug`) into separate `<code>-<build>-debug` directories, and run those executables. Run directories get a `-debug` suffix and `collect` reports the build as `<build>-debug` |
| `clean` | Remove build directories (see [Cleaning up builds](#cleaning-up-builds)) |
| `-k`, `--keep-going` | After a failed build, carry on with the other builds and benchmarks instead of stopping (still exits 1) |

## Layout

```
glaux/
├── glaux.py                 # driver: setup / probe / list / build / clean / submit / collect
├── bench.py                 # deprecated: the old name for glaux.py; warns, then runs it
├── setup_wizard.py          # the guided `setup` (quick start)
├── ui.py                    # terminal output, prompts and menus
├── benchmarks.py            # what to build and run (edit this to change the suite)
├── codes/
│   ├── athena/              # submodule, tracks main
│   └── athenak/             # submodule, tracks main (contains kokkos submodule)
├── machines/
│   ├── <cluster>.cluster   # node types (partitions, cores, GPUs) and toolchains (modules, flags)
│   └── TEMPLATE.cluster    # documents every setting
├── inputs/
│   ├── athena/              # Athena++ input files (no outputs, sizes set by glaux.py)
│   └── athenak/             # AthenaK input files
├── scripts/
│   ├── build_athena.sh      # configure + make one Athena++ variant
│   └── build_athenak.sh     # cmake + build one AthenaK variant
├── tests/                   # python3 -m unittest discover tests (no cluster needed)
├── user.ini.example         # per-user settings: copy to user.ini (git-ignored)
├── pyproject.toml, uv.lock   # optional packages for nicer output (uv)
├── environment.yml          # the same for conda (generated: scripts/make_environment.py)
├── results/<cluster>.csv    # collected numbers (committed)
├── builds/                  # executables, one per toolchain x variant (git-ignored)
└── runs/                    # job scripts, logs, profiles (git-ignored)
```

Inside `builds/` and `runs/`:

```
builds/<machine>/<code>-<variant>/{athena, BUILD_OK, build_info.txt, build.log}
    (build_mode = job: build.sh, build_jobid and build-<jobid>.out instead of build.log)
runs/<machine>/<benchmark>/<YYYYmmdd-HHMMSS>/{job.sh, bench.json, build_info.*.txt,
    <step>/, <step>.log, <step>.time, sacct.txt, slurm-<jobid>.out}
runs/<machine>/arrays/<YYYYmmdd-HHMMSS>/bench-<device>-<nodes>n-<i>.sh   (job arrays)
```

`<machine>` is `<cluster>_<node>_<toolchain>`, e.g.
`tiger_spr_Intel-OneAPI-IntelMPI`, from the `[node:<node>]` and
`[toolchain:<toolchain>]` sections of `machines/<cluster>.cluster`. None of the
three can contain `_`.

## Python and optional packages

Presently Glaux is tested on PRC clusters. The `glaux.py` script needs only
Python 3.6 or newer and its standard library, so a PRC login node's system
`python3` is enough. With [rich](https://github.com/Textualize/rich) and
[questionary](https://github.com/tmbo/questionary) installed (Python 3.8+),
output gets colors, rules and tables, and `setup`'s menus take arrow
keys. Either way gives the same results:

```bash
uv sync                                         # uv: installs them (`uv run` does too)
conda env create -f environment.yml             # conda: the same packages
pip install --user rich questionary             # or plain pip
```

uv installs them by default (`pyproject.toml` makes every extra a default
group); `uv sync --no-default-groups` or `uv run --no-default-groups ...`
skips them.

Plain or pretty is decided by the first rule that applies:

| Rule | Output |
|---|---|
| `./glaux.py --plain ...` or `--pretty ...` (before the command) | as asked |
| `GLAUX_PLAIN` set (not `0`) | plain |
| `FORCE_COLOR` set (not `0`) | pretty, even into a pipe or log |
| otherwise | pretty on a terminal, plain in job logs and pipes |

Pretty output needs the packages: `--pretty` without them says what is
missing and stays plain. Arrow-key menus also need a real terminal.
`NO_COLOR` only removes color; tables and menus stay. uv keeps its
environment in `.venv/`, which is git-ignored. If the repo is in a synced
folder (e.g. Dropbox), point `UV_PROJECT_ENVIRONMENT` somewhere else.
`environment.yml` is generated from `pyproject.toml` by
`python3 scripts/make_environment.py`, and a test checks the two agree.

## The benchmarks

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
| `athenak-gpu-size` | AthenaK, GPU | One GPU, 32³ to 256³ cells. Shows where the GPU saturates. |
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

### Cleaning up builds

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

## Verification mode

`./glaux.py submit <machine> --verify` checks that every executable builds,
starts with each input file it is benchmarked with, and takes a time step,
without spending hours on benchmarks. It runs the checks in
`benchmarks.checks()`, not the benchmarks themselves:

- One check per (code, build, input file) that a benchmark uses, on a tiny
  mesh (at most 64³): 4 MPI ranks on CPUs (2 ranks × 2 threads for AthenaK's
  OpenMP build), 2 GPUs on GPU nodes. Athena++'s AMR blast keeps AMR on, so
  refinement and load balancing still run.
- Each check sets at least the input parameters the benchmarks override for
  that input, so a parameter a benchmark tweaks is also tried here. The tests
  fail if a benchmark uses a build, input or override that no check covers.
- Every check runs exactly 1 cycle (`time/nlim=1`).
- All checks go into one job per device (`verify-cpu`, `verify-gpu`) that asks
  for only the cores or GPUs the largest check needs, not a whole node, so it
  should start quickly. They use `verify_time` and `verify_extra` from the
  cluster file or `user.ini`; set a test/debug QOS there for faster turnaround.

Problems that show up only at full-node scale (binding, memory, launching
every rank) are not checked; the first steps of the real benchmarks catch
them.

`--bench` (matching check names, e.g. `'athenak-*'`) and `--device` narrow
it down as usual. `submit --verify` also queues a small `verify-report` job
(`afterany` the checks, so it runs even if one fails) whose output
`runs/<machine>/verify-report/<stamp>/report.out` holds the table; it exits 1,
which Slurm mails if `mail_user` is set, when a step failed. `--no-report`
skips it. `./glaux.py collect --verify`
reports the latest verification run of each machine as PASS (exit code 0 and
exactly 1 cycle), FAIL (with the log to look at) or NOT RUN, and exits non-zero
unless everything passed. Plain `collect` ignores verification runs.

## Machine files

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

## Profiling

`--profiler` inserts a tool into the `srun` line of the profiled steps:

| Profiler | Wraps | Output |
|---|---|---|
| `map`, `perf-report`, `ddt` (Linaro Forge) | the whole `srun` | `<step>.map`, `<step>.html` |
| `nsys` (NVIDIA) | each rank | `<step>.<rank>.nsys-rep` |
| `vtune` (Intel) | each rank | `<step>.vtune*/` |

The tool must be available in the job's environment, so add e.g.
`linaro-forge` to the toolchain's `modules`. Profiled steps run slower, so collect
timing numbers from unprofiled runs.

## Reading the results

`collect` prints one table per run and merges every step into
`results/<cluster>.csv`. A step already in the CSV (same machine, benchmark,
run and step) is replaced, and the other rows are kept, so collecting one
machine or pruning `runs/` doesn't drop committed results. To remove rows,
edit the CSV. `-o <file>` writes the collected rows to a fresh file instead.
The columns:

- `zcps`: total zone-cycles per second. For Athena++ this is
  `zone-cycles/cpu_second`, timed with `clock()` on rank 0: CPU time, which
  matches wall time while ranks busy-poll in MPI but leaves out time spent
  blocked. AthenaK's figure is wall time.
- `zcps_per_rank`: per MPI rank. GPU runs have one rank per GPU, so for them
  this is per GPU. This is the number to compare across clusters.
- `cells_per_rank`: cells per rank (per GPU on GPUs), where the benchmark
  sets it.
- `efficiency`: `zcps_per_rank` relative to the first step of the same run,
  divided by threads per rank so that AthenaK's hybrid sweep compares like
  with like (every other run has one thread per rank). This is weak-scaling
  efficiency for the sweeps and strong-scaling efficiency for the OT runs.
- `s_per_cycle`: solver time per cycle (CPU time for Athena++, as above). Use
  it to compare an AMR run with its uniform equivalent: both have the same
  finest cell size, so they take the same time step.
- `wall_s`: wall time of the whole `srun`, including startup. Use it for the
  I/O benchmark.
- `rss_gb`: peak resident memory of the largest rank, from Slurm accounting
  (`sacct` MaxRSS, saved in the run's `sacct.txt`). Slurm samples it every
  30 s or so by default, so very short steps may read low.
- `node_rss_gb`: `rss_gb` × ranks per node, an upper bound on the memory a
  node needs for that step. Use it to size memory-bound runs.
- `commit`: code commit, from the build's `build_info.txt`.

## Updating the codes

The submodules track `main`:

```bash
git submodule update --remote --recursive    # pull latest main of both codes
git commit -am "Bump Athena++/AthenaK"
./glaux.py submit ... --rebuild
```

The commit used for each run is recorded in the run directory and in the CSV.
