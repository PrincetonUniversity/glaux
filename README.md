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

### Minimal Dependencies Run

If you don't want to install any optional packages, you can run `glaux.py` with just Python 3.6+ and its standard library, otherwise jump to [Tooling](#tooling). The output for this mode is plain text, but the results are the same. On a PRC login node:

```bash
git clone --recursive https://github.com/PrincetonUniversity/glaux.git && cd glaux
```

If you just want the setup script to hold your hand, run

```bash
./glaux.py setup
```

and answer the questions. It will create `user.ini` and `machines/<cluster>.cluster` for you, prompt you to edit them, and offer to run the verification checks. Otherwise you can edit them manually: edit `user.ini` and `machines/<cluster>.cluster` (see [Setup](#setup) below).

After the configuration files are ready, the setup wizard runs the following commands in order. Use `--dry-run` to see what it would do without writing files or submitting jobs. The `<cluster>` and `<machine>` names come from the cluster file.

```bash
./glaux.py probe <cluster>                    # only if the .cluster file exists and sinfo is available
./glaux.py list <machine>...                  # the machines set up (no -v)
./glaux.py submit <machine>... --verify       # only if sbatch exists and you confirm; adds --rebuild / --debug if chosen
```

That last command compiles the executables that are missing (all of them with `--rebuild`) and runs a quick check on a tiny mesh for exactly one cycle. It reports PASS/FAIL for each step, and queues a small job that runs `./glaux.py collect --verify` once the checks end (skip it with `--no-report`). Read the report in `runs/<machine>/verify-report/<YYYYmmdd-HHMMSS>/report.out`. Once the verification passes, run the benchmarks with

```bash
./glaux.py submit <machine>...                # queues the benchmarks
./glaux.py collect                            # prints tables, writes results/<cluster>.csv
```

### Tooling

While the basic functionality of `glaux.py` requires only Python 3.6+ and its standard library, the full experience is enhanced with additional tools. For colors, tables and arrow-key menus, install
[rich](https://github.com/Textualize/rich) and
[questionary](https://github.com/tmbo/questionary) (Python 3.8+) with
[uv](https://docs.astral.sh/uv/), conda or pip. Output and results are the
same either way (details in [docs/python.md](docs/python.md)):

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
| `--verify` | Quick check instead of benchmarks (see [verification](docs/verification.md)) |
| `--dry-run` | Write job scripts and print the `sbatch` commands without submitting |
| `--device cpu\|gpu` | Only CPU or only GPU benchmarks |
| `--profiler map\|perf-report\|ddt\|nsys\|vtune` | Wrap steps in a profiler |
| `--profile-steps last\|all\|n064,...` | Which steps get profiled (default: the last, largest one) |
| `--build-mode login\|job` | Override the cluster's `build_mode` (see [benchmarks](docs/benchmarks.md)) |
| `build` | Only build, e.g. to check a new toolchain compiles |
| `--rebuild` | Rebuild even if `BUILD_OK` exists (e.g. after `git submodule update --remote`) |
| `--debug` | Compile in debug mode (Athena++ `configure.py -debug`; AthenaK `CMAKE_BUILD_TYPE=Debug`) into separate `<code>-<build>-debug` directories, and run those executables. Run directories get a `-debug` suffix and `collect` reports the build as `<build>-debug` |
| `clean` | Remove build directories (see [Cleaning up builds](docs/benchmarks.md#cleaning-up-builds)) |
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

## More documentation

| Page | Contents |
|---|---|
| [docs/benchmarks.md](docs/benchmarks.md) | What each benchmark measures, job arrays, builds, HDF5, cleaning up builds |
| [docs/verification.md](docs/verification.md) | `submit --verify`: the quick check that everything builds and runs |
| [docs/machine-files.md](docs/machine-files.md) | `.cluster` files (node types, toolchains), `user.ini`, `#SBATCH` directives |
| [docs/profiling.md](docs/profiling.md) | `--profiler` and the tools it supports |
| [docs/results.md](docs/results.md) | `collect`, the columns of the results CSV, and the web viewer |
| [docs/python.md](docs/python.md) | Optional packages (rich, questionary) and plain vs. pretty output |

## Updating the codes

The submodules track `main`:

```bash
git submodule update --remote --recursive    # pull latest main of both codes
git commit -am "Bump Athena++/AthenaK"
./glaux.py submit ... --rebuild
```

The commit used for each run is recorded in the run directory and in the CSV.
