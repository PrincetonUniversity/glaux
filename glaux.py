#!/usr/bin/env python3
"""Build, submit and collect Athena++ / AthenaK benchmarks on a Slurm cluster.

    ./glaux.py setup   [--dry-run]       (guided quick start)
    ./glaux.py probe   tiger
    ./glaux.py list    tiger_spr_Intel-OneAPI-IntelMPI
    ./glaux.py build   tiger_spr_Intel-OneAPI-IntelMPI [--build-mode job]
    ./glaux.py submit  tiger_spr_Intel-OneAPI-IntelMPI [--verify] [--bench 'athena-*']
    ./glaux.py collect [--verify] [--all] [--cluster tiger]

A machine is <cluster>_<node>_<toolchain>, from the [node:*] and
[toolchain:*] sections of machines/<cluster>.cluster.  Benchmarks are
defined in benchmarks.py.
"""

import argparse
import configparser
import csv
import datetime
import fnmatch
import glob
import json
import os
import re
import shlex
import shutil
import subprocess
import sys

import benchmarks
import ui

REPO = os.path.dirname(os.path.abspath(__file__))
MACHINES = os.path.join(REPO, "machines")


def command(env=None):
    """How to run glaux in the commands we suggest: `uv run ./glaux.py`
    when this run came from `uv run` (which sets UV_RUN_RECURSION_DEPTH),
    else `./glaux.py`."""
    env = os.environ if env is None else env
    return ("uv run ./glaux.py" if env.get("UV_RUN_RECURSION_DEPTH")
            else "./glaux.py")
# Per-user settings (account, mail_user, paths); the first that exists wins.
USER_CONFIGS = (os.path.join(REPO, "user.ini"), "~/.config/glaux/user.ini")

# Profilers.  "outer" wraps the whole srun command (Linaro Forge tools);
# "inner" sits between srun and the executable (one instance per rank).
# {out} is the per-step output prefix.
PROFILERS = {
    "none": ("", ""),
    "map": ("map --profile --output={out}.map", ""),
    "perf-report": ("perf-report --output={out}.html", ""),
    "ddt": ("ddt --offline --output={out}.ddt.html", ""),
    "nsys": ("", ("nsys profile --trace=cuda,mpi,nvtx,osrt --force-overwrite=true "
                  "-o {out}.%q{{SLURM_PROCID}}")),
    "vtune": ("", "vtune -collect hotspots -trace-mpi -result-dir {out}.vtune --"),
}


# --------------------------------------------------------------------------
# Machines
# --------------------------------------------------------------------------
def read_ini(path):
    cfg = configparser.ConfigParser(inline_comment_prefixes=("#",),
                                    interpolation=None)
    cfg.read(path)
    return cfg


_warned = set()


def user_config():
    """The per-user settings file: the first of USER_CONFIGS that exists, or
    None.  Warns (once) if more than one exists."""
    found = [p for p in map(os.path.expanduser, USER_CONFIGS)
             if os.path.exists(p)]
    if len(found) > 1 and tuple(found) not in _warned:
        _warned.add(tuple(found))
        print("WARNING: using %s; ignoring %s" % (found[0], ", ".join(found[1:])),
              file=sys.stderr)
    return found[0] if found else None


def known_clusters():
    """Names of the machines/<cluster>.cluster files, TEMPLATE excluded."""
    return sorted(os.path.basename(p)[:-len(".cluster")]
                  for p in glob.glob(os.path.join(MACHINES, "*.cluster"))
                  if os.path.basename(p) != "TEMPLATE.cluster")


def node_sections(cfg, kind):
    """{name: {key: value}} for the [<kind>:<name>] sections of `cfg`."""
    pre = kind + ":"
    return {sec[len(pre):].strip(): dict(cfg[sec]) for sec in cfg.sections()
            if sec.startswith(pre)}


def cluster_machines(cluster):
    """Machine names <cluster>_<node>_<toolchain> of a cluster file with
    [node:*] and [toolchain:*] sections: one per node a toolchain lists."""
    cfg = read_ini(os.path.join(MACHINES, cluster + ".cluster"))
    nodes = node_sections(cfg, "node")
    out = []
    for tc, conf in node_sections(cfg, "toolchain").items():
        for node in conf.get("nodes", "").replace(",", " ").split():
            if node not in nodes:
                sys.exit("%s.cluster: toolchain %r lists unknown node %r "
                         "(nodes: %s)" % (cluster, tc, node,
                                          ", ".join(nodes) or "none"))
            out.append("%s_%s_%s" % (cluster, node, tc))
    return out


def known_machines():
    """Names of the machines of every cluster file."""
    names = []
    for cluster in known_clusters():
        names += cluster_machines(cluster)
    return sorted(names)


class Cluster:
    """machines/<cluster>.cluster, with [node:*] and [toolchain:*] sections.
    `node` picks the node type this object describes (None: just the
    cluster-wide settings, for run_root etc.)."""

    # [node:<name>] keys that are not Slurm settings in their own right.
    NODE_KEYS = ("partition", "extra", "cores_per_node", "max_nodes",
                 "gpus_per_node", "cpu_node")

    def __init__(self, name, node=None):
        if "_" in name:
            sys.exit("Cluster names cannot contain '_' (%r): machine names "
                     "are <cluster>_<toolchain>" % name)
        path = os.path.join(MACHINES, name + ".cluster")
        if not os.path.exists(path):
            sys.exit("Unknown cluster %r: missing %s\n"
                     "Available clusters: %s\n"
                     "(to add one, copy machines/TEMPLATE.cluster)"
                     % (name, path, ", ".join(known_clusters()) or "none"))
        cfg = read_ini(path)
        self.name = name
        self.node = node
        self.nodes = node_sections(cfg, "node")
        self.toolchains = node_sections(cfg, "toolchain")
        slurm = dict(cfg["slurm"]) if cfg.has_section("slurm") else {}
        paths = dict(cfg["paths"]) if cfg.has_section("paths") else {}
        # Where each setting came from, for `list`.
        self.source = dict.fromkeys(list(slurm) + list(paths), path)
        cpu, gpu = {"cores_per_node": 0}, {}
        if node is not None:
            if node not in self.nodes:
                sys.exit("%s.cluster has no node type %r (nodes: %s)"
                         % (name, node, ", ".join(self.nodes)))
            # A node type's settings override [slurm].  A GPU node type's
            # CPU-device jobs run on the node type named by `cpu_node`
            # (sites may refuse CPU-only jobs on GPU nodes), else on itself.
            conf = dict(self.nodes[node])
            ngpu = int(conf.get("gpus_per_node", 0) or 0)
            cpu_node = conf.get("cpu_node") if ngpu else None
            if cpu_node and cpu_node not in self.nodes:
                sys.exit("%s.cluster: node %r has cpu_node = %r, which is "
                         "not a node type (nodes: %s)" % (
                             name, node, cpu_node, ", ".join(self.nodes)))
            cconf = self.nodes[cpu_node] if cpu_node else conf
            for dev, c in (("cpu", cconf), ("gpu", conf)):
                if dev == "gpu" and not ngpu:
                    continue
                for key in ("partition", "extra"):
                    if key in c:
                        slurm["%s_%s" % (dev, key)] = c[key]
                        self.source["%s_%s" % (dev, key)] = path
            slurm.update({k: v for k, v in conf.items()
                          if k not in self.NODE_KEYS})
            cpu = {"cores_per_node": cconf.get("cores_per_node", 0),
                   "max_nodes": cconf.get("max_nodes", 1)}
            gpu = {"gpus_per_node": ngpu,
                   "cores_per_node": conf.get("cores_per_node", 0),
                   "max_nodes": conf.get("max_nodes", 1)} if ngpu else {}
        # The user file's [slurm] and [paths] apply to every cluster;
        # [<cluster> slurm] and [<cluster> paths] to this one only.
        user = user_config()
        if user:
            ucfg = read_ini(user)
            for section, into in (("slurm", slurm), ("paths", paths)):
                for sec in (section, "%s %s" % (name, section)):
                    if ucfg.has_section(sec):
                        into.update(ucfg[sec])
                        self.source.update(dict.fromkeys(ucfg[sec], user))
        self.slurm = {k: os.path.expandvars(v) for k, v in slurm.items()}
        # [sbatch] / [<cluster> sbatch]: any #SBATCH --<key>=<value>.
        # The cluster file's [sbatch] comes first; the user's overrides it.
        self.sbatch = {k: os.path.expandvars(v) for k, v in
                       (cfg["sbatch"].items() if cfg.has_section("sbatch")
                        else ())}
        if user:
            for sec in ("sbatch", "%s sbatch" % name):
                if ucfg.has_section(sec):
                    self.sbatch.update({k: os.path.expandvars(v) for k, v
                                        in ucfg[sec].items()})
        self.cores_per_node = int(cpu["cores_per_node"])
        self.max_nodes = int(cpu.get("max_nodes", 1))
        self.gpus_per_node = int(gpu.get("gpus_per_node", 0))
        self.gpu_cores_per_node = int(gpu.get("cores_per_node",
                                              self.cores_per_node))
        self.gpu_max_nodes = int(gpu.get("max_nodes", 1))
        self.build_root = expand(paths.get("build_root") or
                                 os.path.join(REPO, "builds"))
        self.run_root = expand(paths.get("run_root") or
                               os.path.join(REPO, "runs"))

    def get(self, key, default=""):
        return self.slurm.get(key, default) or default

    def describe(self, key, value):
        """'value (source file)' for `list`."""
        src = self.source.get(key)
        if not src:
            src = "default"
        elif src.startswith(REPO + os.sep):
            src = os.path.relpath(src, REPO)
        else:
            src = src.replace(os.path.expanduser("~"), "~", 1)
        return "%s (%s)" % (value or "-", src)


class Machine:
    """<cluster>_<node>_<toolchain>, from the [node:<node>] and
    [toolchain:<toolchain>] sections of machines/<cluster>.cluster."""

    FLAG_NAMES = ("ATHENA_CONFIGURE_FLAGS", "ATHENA_HDF5_FLAGS",
                  "ATHENAK_CPU_CMAKE_FLAGS", "ATHENAK_GPU_CMAKE_FLAGS")

    def __init__(self, name):
        self.debug = False
        # Whether glaux builds (and the machine's builds use) its own HDF5,
        # decided by prepare_hdf5.
        self.local_hdf5 = False
        if name.count("_") != 2 or name.split("_")[0] not in known_clusters():
            sys.exit("No such machine: %s\nAvailable machines: %s\n"
                     "(to add one, run `%s setup` or see "
                     "machines/TEMPLATE.cluster)"
                     % (name, ", ".join(known_machines()) or "none",
                        command()))
        self.name = name
        cluster, node, toolchain = name.split("_")
        if name not in cluster_machines(cluster):
            sys.exit("No such machine: %s\nAvailable machines: %s"
                     % (name, ", ".join(known_machines())))
        self.cluster = Cluster(cluster, node)
        self.toolchain = tc = self.cluster.toolchains[toolchain]
        if "athenak_gpu" in tc and not self.cluster.gpus_per_node:
            sys.exit("%s.cluster: toolchain %r sets athenak_gpu but node %r "
                     "has no GPUs" % (cluster, toolchain, node))
        cpu = {"ATHENA_CONFIGURE_FLAGS": tc.get("athena", ""),
               "ATHENA_HDF5_FLAGS": tc.get("athena_hdf5", ""),
               "ATHENAK_CPU_CMAKE_FLAGS": tc.get("athenak_cpu", ""),
               "ATHENAK_GPU_CMAKE_FLAGS": ""}
        self.vars = cpu
        self.gpu_vars = (dict(cpu, ATHENAK_GPU_CMAKE_FLAGS=tc.get(
            "athenak_gpu", "")) if self.cluster.gpus_per_node
            else dict.fromkeys(self.FLAG_NAMES, ""))
        if "NATIVE" in tc.get("athenak_cpu", "") and \
                self.cluster.get("build_mode", "login") == "login":
            print("WARNING: %s: Kokkos_ARCH_NATIVE targets the login node's "
                  "CPU, not the compute nodes' (build_mode = login)" % name,
                  file=sys.stderr)

    def setup_script(self, device, local_hdf5=None):
        """Shell lines that set up the environment to build or run `device`
        code: the toolchain's modules and exports.  Always sets
        GLAUX_GPU_ENABLED, never inherited from the caller's shell.  With
        glaux's own HDF5 (`local_hdf5`, default: self.local_hdf5) it also
        points HDF5DIR and the library path at it."""
        tc, dev = self.toolchain, device
        if local_hdf5 is None:
            local_hdf5 = self.local_hdf5

        def get(key):
            """The shared `key` followed by the device's `key_<device>`."""
            return "\n".join(x for x in (tc.get(key, ""),
                                         tc.get("%s_%s" % (key, dev), ""))
                             if x)

        build_dir = os.path.join(self.cluster.build_root, self.name)
        lines = ["export %s=%s" % (GPU_TOGGLE, gpu_toggle(device)),
                 "module purge"]
        lines += ["module load %s" % m for m in get("modules").split()]
        lines += ["export " + line.strip()
                  for line in get("env").splitlines() if line.strip()]
        if local_hdf5 and dev == "cpu":
            lines.append("export HDF5DIR=%s" % self.hdf5_dir())
            lines.append("export LD_LIBRARY_PATH=$HDF5DIR/lib64"
                         "${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}")
        flags = [("ATHENA_CONFIGURE_FLAGS", "athena"),
                 ("ATHENA_HDF5_FLAGS", "athena_hdf5")] if dev == "cpu" else []
        flags += [("ATHENAK_%s_CMAKE_FLAGS" % dev.upper(), "athenak_" + dev),
                  ("ATHENAK_%s_CXX_FLAGS" % dev.upper(),
                   "athenak_%s_cxx" % dev)]
        for var, key in flags:
            value = tc.get(key)
            if var == "ATHENA_HDF5_FLAGS" and local_hdf5:
                value = value or LOCAL_HDF5_FLAGS
            if value:
                lines.append('export %s="%s"' % (var, value))
        return "\n".join(lines).replace("{build_dir}", build_dir)

    def setup_file(self, device):
        """A file to source (see setup_script) for build scripts, written
        under the machine's build directory."""
        path = os.path.join(self.cluster.build_root, self.name,
                            "setup-%s.sh" % device)
        text = self.setup_script(device) + "\n"
        try:
            with open(path) as f:
                if f.read() == text:
                    return path
        except OSError:
            pass
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
        return path

    def build_dir(self, code, build):
        return os.path.join(self.cluster.build_root, self.name,
                            "%s-%s%s" % (code, build,
                                         DEBUG_SUFFIX if self.debug else ""))

    def hdf5_dir(self):
        """Where glaux installs its own HDF5 (scripts/build_hdf5.sh's default
        prefix, which is {build_dir}/hdf5 in a toolchain's env)."""
        return os.path.join(self.cluster.build_root, self.name, "hdf5")

    def hdf5_built(self):
        return os.path.exists(os.path.join(self.hdf5_dir(), "BUILD_OK"))

    def use_local_hdf5(self):
        """Build and use glaux's own HDF5; a toolchain without athena_hdf5
        gets LOCAL_HDF5_FLAGS."""
        self.local_hdf5 = True
        if not self.vars["ATHENA_HDF5_FLAGS"]:
            self.vars["ATHENA_HDF5_FLAGS"] = LOCAL_HDF5_FLAGS

    def detect_hdf5(self):
        """What already provides HDF5 in this toolchain's environment (the
        setup script's modules and exports, on top of this shell's): a loaded
        hdf5 module or one of HDF5_DIR, HDF5_ROOT and HDF5DIR.  Returns
        (description, value of HDF5DIR), or None when there is nothing."""
        probe = self.setup_script("cpu", local_hdf5=False) + "\n" + "\n".join(
            'printf "%%s=%%s\\n" %s "${%s:-}"' % (v, v)
            for v in ("LOADEDMODULES",) + HDF5_VARS)
        try:
            # universal_newlines, not text=: text= needs Python 3.7 and
            # glaux.py runs on 3.6.  A failing probe is not an error here;
            # whatever it printed is parsed below.
            out = subprocess.run(["bash", "-c", probe], timeout=120, check=False,
                                 stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL,
                                 universal_newlines=True  # noqa: UP021
                                 ).stdout
        except (OSError, subprocess.SubprocessError):
            return None
        got = dict(line.split("=", 1) for line in out.splitlines()
                   if "=" in line)
        modules = [m for m in got.get("LOADEDMODULES", "").split(":")
                   if "hdf5" in m.lower()]
        if modules:
            return "module " + modules[0], got.get("HDF5DIR", "")
        for var in HDF5_VARS:
            if got.get(var):
                return "%s=%s" % (var, got[var]), got.get("HDF5DIR", "")
        return None

    def can_build(self, code, build):
        """Whether this toolchain defines the flags `build` needs."""
        if code == "athena":
            if not self.vars["ATHENA_CONFIGURE_FLAGS"]:
                return False
            if "@HDF5@" in benchmarks.ATHENA_BUILDS[build]:
                return bool(self.vars["ATHENA_HDF5_FLAGS"])
            return True
        device = benchmarks.ATHENAK_BUILDS[build][0]
        if device == "gpu" and self.cluster.gpus_per_node == 0:
            return False
        flags = self.gpu_vars if device == "gpu" else self.vars
        return bool(flags["ATHENAK_%s_CMAKE_FLAGS" % device.upper()])

    def benchmarks(self):
        return benchmarks.define(self.cluster)

    def checks(self):
        return benchmarks.checks(self.cluster)


# What a toolchain's HDF5 is told by default, for glaux's own build of it
# (installed with libdir lib64, like the site modules the wizard writes
# flags for).
LOCAL_HDF5_FLAGS = ("-hdf5 --hdf5_path=${HDF5DIR:-} "
                    "--lib_path=${HDF5DIR:-}/lib64")
# Variables that say where an HDF5 is.
HDF5_VARS = ("HDF5_DIR", "HDF5_ROOT", "HDF5DIR")


def expand(path):
    return os.path.abspath(os.path.expanduser(os.path.expandvars(path)))


GPU_TOGGLE = "GLAUX_GPU_ENABLED"


def gpu_toggle(device):
    """The value glaux gives GLAUX_GPU_ENABLED for a build or job on
    `device`: "1" on GPUs, "0" otherwise.  Always set explicitly, never
    inherited from the caller's shell, so builds and runs agree."""
    return "1" if device == "gpu" else "0"


def machines_for(names, debug=False):
    machines = [Machine(n) for n in (names or known_machines())]
    for m in machines:
        m.debug = debug
    return machines


def selected_machines(args):
    """The machines named on the command line, else the ones for the
    cluster (inferred, or --cluster) after asking, as `setup` does."""
    debug = getattr(args, "debug", False)
    if args.machine:
        return machines_for(args.machine, debug)
    sys.modules.setdefault("glaux", sys.modules[__name__])
    import setup_wizard
    return machines_for(setup_wizard.choose_machines(args), debug)


# --------------------------------------------------------------------------
# Slurm helpers
# --------------------------------------------------------------------------
def sbatch_header(cluster, job_name, nodes, ntasks_per_node, cpus_per_task,
                  time, device, output, gpus_per_node=0, exclusive=True,
                  mail_type="FAIL"):
    part = cluster.get("%s_partition" % device)
    lines = ["#!/usr/bin/env bash",
             "#SBATCH --job-name=%s" % job_name,
             "#SBATCH --nodes=%d" % nodes,
             "#SBATCH --ntasks-per-node=%d" % ntasks_per_node,
             "#SBATCH --cpus-per-task=%d" % cpus_per_task,
             "#SBATCH --time=%s" % time,
             "#SBATCH --output=%s" % output,
             "#SBATCH --export=ALL"]
    if gpus_per_node:
        # Both spellings by default: sites differ in which one they honour.
        # gpus_per_node_flag = 0 in the .cluster file leaves out the latter.
        lines.append("#SBATCH --gres=gpu:%d" % gpus_per_node)
        if cluster.get("gpus_per_node_flag", "1").lower() not in (
                "0", "false", "no", "off"):
            lines.append("#SBATCH --gpus-per-node=%d" % gpus_per_node)
    if cluster.get("account"):
        lines.append("#SBATCH --account=%s" % cluster.get("account"))
    if part:
        lines.append("#SBATCH --partition=%s" % part)
    if cluster.get("mail_user"):
        lines.append("#SBATCH --mail-user=%s" % cluster.get("mail_user"))
        lines.append("#SBATCH --mail-type=%s" % mail_type)
    for extra in cluster.get("%s_extra" % device).split(";"):
        if extra.strip() == "--exclusive" and not exclusive:
            continue
        if extra.strip():
            lines.append("#SBATCH %s" % extra.strip())
    # Last, so a user directive wins over the same option above.
    for key, value in cluster.sbatch.items():
        lines.append("#SBATCH --%s=%s" % (key, value) if value
                     else "#SBATCH --%s" % key)
    return "\n".join(lines) + "\n"


class SubmitError(Exception):
    """sbatch refused a job script (its own message is already on stderr)."""


def sbatch(script, dependency=None, dry_run=False, when="afterok"):
    cmd = ["sbatch", "--parsable"]
    if dependency:
        cmd.append("--dependency=%s:%s" % (when, ":".join(dependency)))
    cmd.append(script)
    if dry_run:
        print("    [dry-run] " + " ".join(cmd))
        return "DRYRUN"
    try:
        out = subprocess.check_output(cmd, universal_newlines=True)
    except subprocess.CalledProcessError:
        raise SubmitError("sbatch rejected %s" % script)
    return out.strip().split(";")[0]


def slurm_seconds(time):
    """Seconds in a Slurm time limit: MM, MM:SS, HH:MM:SS, D-HH, D-HH:MM or
    D-HH:MM:SS."""
    days, _, rest = time.strip().rpartition("-")
    parts = [int(x) for x in rest.split(":")]
    if days:                                    # D-HH[:MM[:SS]]
        h, m, s = parts + [0] * (3 - len(parts))
    else:                                       # MM, MM:SS or HH:MM:SS
        h, m, s = {1: [0, parts[0], 0], 2: [0] + parts}.get(len(parts), parts)
    return ((int(days or 0) * 24 + h) * 60 + m) * 60 + s


# A job may join a job array whose time limit is up to this many times its own.
ARRAY_TIME_STRETCH = 2


def array_groups(jobs):
    """Split jobs into job arrays.

    `jobs` is a list of (key, time, item); jobs with equal keys ask for the
    same resources.  Among those, the longest job opens an array that every
    job at least 1/ARRAY_TIME_STRETCH as long joins, then the longest job
    left opens the next, and so on: the fewest arrays possible.  Returns
    [(key, time, [item, ...])] with each array's (longest) time limit, items
    in their original order.
    """
    by_key = {}
    for i, (key, time, item) in enumerate(jobs):
        by_key.setdefault(key, []).append((slurm_seconds(time), i, time, item))
    groups = []
    for key, members in by_key.items():
        members.sort(key=lambda m: -m[0])       # longest first (stable)
        while members:
            n = sum(m[0] * ARRAY_TIME_STRETCH >= members[0][0]
                    for m in members)
            longest = members[0][2]
            group, members = sorted(members[:n], key=lambda m: m[1]), members[n:]
            groups.append((group[0][1], key, longest, [m[3] for m in group]))
    return [g[1:] for g in sorted(groups, key=lambda g: g[0])]


# sacct query for peak memory per job step (MaxRSS: the largest task's peak).
SACCT_ARGS = "-n -P --format=JobID,MaxRSS,NTasks"


def job_active(jobid):
    try:
        out = subprocess.check_output(["squeue", "-h", "-j", jobid],
                                      universal_newlines=True,
                                      stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return False
    return bool(out.strip())


JOB_BANNER = r'''
lscpu_out=$(lscpu)
lscpu_field() { sed -n "s/^$1: *//p" <<< "$lscpu_out" | head -1; }
sockets=$(lscpu_field 'Socket(s)')
cores=$(lscpu_field 'Core(s) per socket')
threads=$(lscpu_field 'Thread(s) per core')
cpu_info() {
  echo "$(lscpu_field 'Model name'), $sockets x $cores cores, $threads thread(s)/core"
}
echo "Job       $SLURM_JOB_ID ($SLURM_JOB_NAME) on partition $SLURM_JOB_PARTITION"
echo "Nodes     $SLURM_JOB_NUM_NODES: $SLURM_JOB_NODELIST"
echo "CPU       $(cpu_info)"
nvidia-smi -L 2>/dev/null | grep '^GPU' | sed 's/ (UUID.*//; s/^/GPU       /'
echo "Modules   $(module -t list 2>&1 | grep -v ':$' | xargs)"
echo "Started   $(date)"
# check_cores <cores_per_node> <cluster>: full-node steps use the cluster
# file's core count, so warn if this node has a different number.
check_cores() {
  local n=$(( sockets * cores ))
  if [[ $n -ne $1 ]]; then
    echo "WARNING   node has $n physical cores, machines/$2.cluster says $1"
  fi
}
'''


# step <label> <layout> names the next step; run_step <command...> then runs
# it in <label>/, logs the command and its output to <label>.log, times it to
# <label>.time, and prints one status line.  The command is
# `srun ... env ... athena ...`, so each step is one srun and therefore Slurm
# step $SLURM_JOB_ID.$step_id (for sacct memory).
RUN_STEP = r'''
step_id=0
npass=0
failed=()
step() { label=$1; layout=$2; }
run_step() {
  local t0 t1 rc zc status
  mkdir -p "$label"
  printf '  [%2d/%d] %-34s %-26s ' $((step_id + 1)) "$nsteps" "$label" "$layout"
  t0=$(date +%s.%N)
  { echo "+ $*"; (cd "$label" && "$@"); } > "$label.log" 2>&1
  rc=$?
  t1=$(date +%s.%N)
  echo "rc=$rc start=$t0 end=$t1 slurm_step=$step_id" > "$label.time"
  step_id=$((step_id + 1))
  zc=$(grep -E -o 'zone-cycles/(cpu_second|omp_wsecond) *= *[-+0-9.eE]+' \
       "$label.log" | tail -1 | sed 's/.*= *//')
  if [[ $rc -eq 0 && -n $zc ]]; then
    status=$(printf 'ok    %9.3e zone-cycles/s' "$zc")
    npass=$((npass + 1))
  else
    status=$(printf 'FAIL  rc=%-3d see %s.log' "$rc" "$label")
    failed+=("$label")
  fi
  printf '%s  %6.1f s\n' "$status" "$(awk "BEGIN {print $t1 - $t0}")"
}
'''


# --------------------------------------------------------------------------
# Builds
# --------------------------------------------------------------------------
DEBUG_SUFFIX = "-debug"


def build_command(machine, code, build):
    dest = machine.build_dir(code, build)
    if code == "athena":
        args = shlex.split(benchmarks.ATHENA_BUILDS[build])
        if machine.debug:
            args.append("-debug")
        script = os.path.join(REPO, "scripts", "build_athena.sh")
        return [script, machine.setup_file("cpu"), dest] + args
    device, extra = benchmarks.ATHENAK_BUILDS[build]
    args = shlex.split(extra)
    if machine.debug:
        # After build_athenak.sh's -DCMAKE_BUILD_TYPE=Release, so it wins.
        args.append("-DCMAKE_BUILD_TYPE=Debug")
    script = os.path.join(REPO, "scripts", "build_athenak.sh")
    return [script, machine.setup_file(device), dest, device] + args


def build_device(code, build):
    return "cpu" if code == "athena" else benchmarks.ATHENAK_BUILDS[build][0]


BUILD_FAILED = "FAILED"


def build_mode(machine, args, device=None):
    """Where to build: --build-mode, else the cluster's build_mode_<device>,
    else its build_mode, else login."""
    cl = machine.cluster
    mode = (args.build_mode
            or (device and cl.get("build_mode_%s" % device))
            or cl.get("build_mode", "login"))
    if mode not in ("login", "job"):
        sys.exit("build_mode must be 'login' or 'job', not %r" % mode)
    return mode


def ensure_build(machine, code, build, args, submitted):
    """Make sure a build exists or is on its way.

    With build_mode "login" (the default) the build runs here, in the current
    shell; with "job" it is submitted as a Slurm job.  Returns a Slurm job id
    to depend on, None if the build is ready, or BUILD_FAILED.
    `submitted` caches results for this invocation.  An Athena++ build with
    HDF5 waits for glaux's own HDF5 first when the machine uses it.
    """
    def hdf5_first():
        if (code == "athena" and machine.local_hdf5
                and "@HDF5@" in benchmarks.ATHENA_BUILDS[build]):
            return ensure_hdf5(machine, args, submitted)
        return None

    return run_build(machine, (machine.name, code, build), "%s-%s" % (code, build),
                     machine.build_dir(code, build),
                     lambda: build_command(machine, code, build),
                     build_device(code, build), args, submitted, hdf5_first,
                     rebuild=args.rebuild)


def ensure_hdf5(machine, args, submitted):
    """ensure_build for glaux's own HDF5, installed in machine.hdf5_dir().
    It is built once: --rebuild leaves it alone."""
    script = os.path.join(REPO, "scripts", "build_hdf5.sh")
    dest = machine.hdf5_dir()
    return run_build(machine, (machine.name, "hdf5", ""), "hdf5", dest,
                     lambda: [script, machine.setup_file("cpu"), dest], "cpu",
                     args, submitted)


def run_build(machine, key, label, dest, make_cmd, device, args, submitted,
              first=None, rebuild=False):
    """The common part of ensure_build and ensure_hdf5: build `label` into
    `dest` with the command make_cmd() unless it is built (BUILD_OK) or its
    job is active.  `first()` runs just before a build starts and gives a job
    id the build waits for, None, or BUILD_FAILED."""
    if key in submitted:
        return submitted[key]
    if os.path.exists(os.path.join(dest, "BUILD_OK")) and not rebuild:
        return None
    jobid_file = os.path.join(dest, "build_jobid")
    if os.path.exists(jobid_file) and not rebuild:
        with open(jobid_file) as f:
            jobid = f.read().strip()
        if job_active(jobid):
            print("  build %s: waiting on job %s" % (label, jobid))
            submitted[key] = jobid
            return jobid

    wait = first() if first else None
    if wait == BUILD_FAILED:
        print("  build %s: skipped, its HDF5 build failed" % label)
        submitted[key] = BUILD_FAILED
        return BUILD_FAILED
    cmd = make_cmd()
    os.makedirs(dest, exist_ok=True)
    cl = machine.cluster
    ncpu = int(cl.get("build_cpus", "8"))
    if build_mode(machine, args, device) == "login":
        submitted[key] = build_here(label, cmd, dest, ncpu, args.dry_run)
        if (submitted[key] == BUILD_FAILED
                and not getattr(args, "keep_going", False)):
            sys.exit("Build %s failed on %s; stopping.  Use --keep-going "
                     "to carry on past failed builds." % (label, machine.name))
        return submitted[key]

    script = os.path.join(dest, "build.sh")
    with open(script, "w") as f:
        f.write(sbatch_header(cl, "build-%s" % label, 1, 1, ncpu,
                              cl.get("build_time", "00:45:00"), device,
                              os.path.join(dest, "build-%j.out"),
                              gpus_per_node=1 if device == "gpu" else 0,
                              exclusive=False))
        f.write("\nset -eo pipefail\nexport BUILD_JOBS=%d\n" % ncpu)
        f.write(" ".join(shlex.quote(c) for c in cmd) + "\n")
    jobid = sbatch(script, dependency=[wait] if wait else None,
                   dry_run=args.dry_run)
    print("  build %s: submitted job %s" % (label, jobid))
    if not args.dry_run:
        with open(jobid_file, "w") as f:
            f.write(jobid + "\n")
    submitted[key] = jobid
    return jobid


# What marks a real failure in a build log, as opposed to the warnings
# that can fill its tail (make runs on past the first error with -j).
BUILD_ERROR = re.compile(
    r"\berror\b|\bfatal\b|undefined reference|NVC\+\+-[SF]-|\*\*\*",
    re.IGNORECASE)
BUILD_ERROR_IGNORE = re.compile(r"Waiting for unfinished jobs")


def failure_excerpt(lines, max_errors=10, tail=5):
    """The text to show for a failed build: the first error lines of the
    log (what broke), then its last few lines.  Falls back to a longer
    tail when nothing looks like an error."""
    errors = [ln for ln in lines
              if BUILD_ERROR.search(ln) and not BUILD_ERROR_IGNORE.search(ln)]
    if not errors:
        shown = ["    last lines of the log:"]
        shown += ["      " + ln.rstrip("\n") for ln in lines[-15:]]
        return "\n".join(shown)
    shown = ["    first error lines of the log:"]
    shown += ["      " + ln.rstrip("\n") for ln in errors[:max_errors]]
    if len(errors) > max_errors:
        shown.append("      ... (%d more)" % (len(errors) - max_errors))
    shown.append("    last lines of the log:")
    shown += ["      " + ln.rstrip("\n") for ln in lines[-tail:]]
    return "\n".join(shown)


def build_here(label, cmd, dest, ncpu, dry_run):
    """Build in the current shell (login node), logging to <dest>/build.log."""
    log = os.path.join(dest, "build.log")
    print("  build %s here (make -j%d), log: %s" % (label, ncpu, log))
    if dry_run:
        print("    [dry-run] " + " ".join(shlex.quote(c) for c in cmd))
        return None
    env = dict(os.environ, BUILD_JOBS=str(ncpu))
    start = datetime.datetime.now()
    with open(log, "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    if rc != 0:
        with open(log, errors="replace") as f:
            lines = f.readlines()
        print("    FAILED (rc=%d)" % rc)
        print(failure_excerpt(lines))
        return BUILD_FAILED
    print("    done in %ds" % (datetime.datetime.now() - start).seconds)
    return None


# --------------------------------------------------------------------------
# Run jobs
# --------------------------------------------------------------------------
def candidates(machine, args):
    """Benchmarks (verification checks with --verify) matching the
    command-line filters, whether or not this machine can build them."""
    chosen = []
    verify = getattr(args, "verify", False)
    for b in machine.checks() if verify else machine.benchmarks():
        if args.bench and not any(fnmatch.fnmatch(b["name"], p)
                                  for p in args.bench):
            continue
        if args.device and b["device"] != args.device:
            continue
        chosen.append(b)
    return chosen


def select(machine, args):
    """The candidates that this machine can run."""
    return [b for b in candidates(machine, args)
            if machine.can_build(b["code"], b["build"])]


# --------------------------------------------------------------------------
# HDF5 for the Athena++ I/O benchmark
# --------------------------------------------------------------------------
def hdf5_mode(cluster):
    """The build_hdf5 setting: "yes", "no" or "ask" (the default)."""
    value = cluster.get("build_hdf5", "ask").strip().lower()
    if value in ("yes", "true", "1", "on"):
        return "yes"
    if value in ("no", "false", "0", "off"):
        return "no"
    if value == "ask":
        return "ask"
    sys.exit("build_hdf5 must be yes, no or ask, not %r" % value)


def prepare_hdf5(machine, args):
    """Decide, before the builds are chosen, whether this machine builds its
    own HDF5 for the Athena++ benchmarks that need it (build_hdf5 in the
    cluster file or user.ini).  It does when the toolchain has none (no
    hdf5 module loaded, HDF5_DIR, HDF5_ROOT and HDF5DIR unset) and
    build_hdf5 is yes, or is ask and the user agrees at the prompt;
    "no" keeps the toolchain's athena_hdf5 flags as they are."""
    mode = hdf5_mode(machine.cluster)
    if mode == "no" or machine.local_hdf5:
        return
    flags = machine.vars["ATHENA_HDF5_FLAGS"]
    if flags and not any(v in flags for v in HDF5_VARS):
        return                          # names its own HDF5
    if not any(b["code"] == "athena" and "@HDF5@" in
               benchmarks.ATHENA_BUILDS[b["build"]]
               and machine.vars["ATHENA_CONFIGURE_FLAGS"]
               for b in candidates(machine, args)):
        return
    found = machine.detect_hdf5()
    if found:
        # HDF5DIR pointing where we install: the toolchain wants our own.
        ours = (found[1] and os.path.realpath(found[1])
                == os.path.realpath(machine.hdf5_dir()))
        if ours:
            machine.use_local_hdf5()
        return
    if not machine.hdf5_built() and mode == "ask":
        where = machine.hdf5_dir()
        none = ("%s has no HDF5: no hdf5 module is loaded and HDF5_DIR, "
                "HDF5_ROOT and HDF5DIR are unset" % machine.name)
        hint = ("set build_hdf5 = yes (build it) or no (never ask) in "
                "user.ini or the .cluster file")
        outcome = ("the HDF5 benchmarks are skipped" if not flags else
                   "its athena_hdf5 flags may not find one")
        if getattr(args, "dry_run", False) or not sys.stdin.isatty():
            print("  %s; %s (%s)" % (none, outcome, hint))
            return
        print("  " + none + ".")
        if not ui.confirm("  Build parallel HDF5 from codes/hdf5 into %s?"
                          % where, default=True):
            print("  %s (%s)" % (outcome, hint))
            return
    machine.use_local_hdf5()


def step_command(machine, b, s, profiler, out_prefix, nlim=None,
                 step_time=None, job=None):
    """The command for one step.  `job` is the (nodes, tasks per node) the
    job script asks for in its #SBATCH lines; srun inherits those, so flags
    that repeat them are left out."""
    cl = machine.cluster
    exe = os.path.join(machine.build_dir(b["code"], b["build"]), "athena")
    inp = os.path.join(REPO, s["input"] or b["input"])
    ntasks = s["nodes"] * s["ranks_per_node"]
    job_nodes, job_tpn = job or (None, None)
    srun = ["srun"]
    if s["nodes"] != job_nodes:
        srun.append("--nodes=%d" % s["nodes"])
    if ntasks != job_nodes * job_tpn if job else True:
        srun.append("--ntasks=%d" % ntasks)
    if s["ranks_per_node"] != job_tpn:
        srun.append("--ntasks-per-node=%d" % s["ranks_per_node"])
    if s["threads"] != 1:  # srun's default; newer Slurm ignores the job's
        srun.append("--cpus-per-task=%d" % s["threads"])
    if step_time:
        srun.append("--time=%s" % step_time)
    srun += shlex.split(cl.get("srun_%s_flags" % b["device"]))
    overrides = dict(s["overrides"])
    overrides["time/nlim"] = nlim or b["nlim"]
    app = [exe, "-i", inp] + ["%s=%s" % kv for kv in sorted(overrides.items())]
    outer, inner = PROFILERS[profiler]
    cmd = shlex.split(outer.format(out=out_prefix)) + srun
    if b["code"] != "athena":  # Athena++ is built without OpenMP
        cmd += ["env", "OMP_NUM_THREADS=%d" % s["threads"]]
    cmd += shlex.split(inner.format(out=out_prefix)) + app
    return cmd


def step_layout(s, device):
    """Short description of a step's layout, e.g. '2 nodes x 64 ranks'."""
    plural = lambda n, word: "%d %s%s" % (n, word, "" if n == 1 else "s")
    out = "%s x %s" % (plural(s["nodes"], "node"),
                       plural(s["ranks_per_node"], "rank"))
    if s["threads"] > 1:
        out += " x %d thr" % s["threads"]
    if device == "gpu":
        out = "%s x %s" % (plural(s["nodes"], "node"),
                           plural(s["ranks_per_node"] * s["gpus_per_rank"],
                                  "GPU"))
    return out


def job_shape(machine, entries, device, verify=False):
    """(nodes, tasks per node, CPUs per task, GPUs per node) of the job for a
    list of (benchmark, step, label).

    A normal job has whole nodes; a verification job asks for only the
    cores or GPUs the largest check needs.
    """
    cl = machine.cluster
    nodes = max(s["nodes"] for _, s, _ in entries)
    if device == "gpu":
        ntasks = (max(s["ranks_per_node"] * s["gpus_per_rank"]
                      for _, s, _ in entries) if verify else cl.gpus_per_node)
        return (nodes, ntasks, max(1, cl.gpu_cores_per_node // cl.gpus_per_node),
                ntasks)
    ntasks = (max(s["ranks_per_node"] * s["threads"] for _, s, _ in entries)
              if verify else cl.cores_per_node)
    return (nodes, ntasks, 1, 0)


def write_job(machine, entries, run_dir, job_name, device, time, desc,
              mode="bench", profiler="none", profiled=(), nlim=None,
              step_time=None):
    """Write job.sh and bench.json for a list of (benchmark, step, label).

    A normal job holds the steps of one benchmark; a verification job holds
    many small checks, each run for `nlim` cycles.  See job_shape for the
    resources each asks for.
    """
    cl = machine.cluster
    gpu = device == "gpu"
    verify = mode == "verify"
    nodes, ntasks, cpus, gpus = job_shape(machine, entries, device, verify)

    header = sbatch_header(cl, job_name, nodes, ntasks, cpus, time, device,
                           os.path.join(run_dir, "slurm-%j.out"),
                           gpus_per_node=gpus, exclusive=not verify)
    if verify:
        for extra in cl.get("verify_extra").split(";"):
            if extra.strip():
                header += "#SBATCH %s\n" % extra.strip()
    lines = [header,
             "# %s" % desc,
             "# Generated by glaux.py -- edit benchmarks.py, not this file.",
             "",
             "cd %s" % shlex.quote(run_dir),
             "# Source before set -u: modulefiles (e.g. anaconda3) may read",
             "# unset variables such as PS1 in a batch shell.",
             "# The setup branches on GLAUX_GPU_ENABLED (modules that exist",
             "# only on GPU nodes); it is set to match how the code was built.",
             machine.setup_script(device),
             "set -u"]
    if not gpu and cl.get("cpu_bind"):
        lines.append("export SLURM_CPU_BIND=%s" % cl.get("cpu_bind"))
    lines += ["echo %s" % shlex.quote("%s  (%s)" % (desc, machine.name)),
             JOB_BANNER,
             "check_cores %d %s" % (cl.gpu_cores_per_node if gpu
                                    else cl.cores_per_node, cl.name),
             "echo",
             "echo 'Builds (details in build_info.*.txt)'"]
    builds = []
    for b, _, _ in entries:
        if (b["code"], b["build"]) not in builds:
            builds.append((b["code"], b["build"]))
    for code, build in builds:
        info = os.path.join(machine.build_dir(code, build), "build_info.txt")
        copy = "build_info.%s-%s.txt" % (code, build)
        lines += ["cp %s %s" % (shlex.quote(info), copy),
                  "printf '  %%-26s %%-22s built %%s\\n' %s "
                  "\"$(sed -n 's/^describe=//p' %s)\" "
                  "\"$(sed -n 's/^date=//p' %s | cut -c1-16 | tr T ' ')\""
                  % (shlex.quote("%s-%s" % (code, build)), copy, copy)]
    lines += [RUN_STEP,
              "nsteps=%d" % len(entries),
              "echo",
              "echo 'Steps (command and full output in <step>.log)'"]
    steps_meta = []
    for b, s, label in entries:
        prof = profiler if label in profiled else "none"
        cmd = step_command(machine, b, s, prof, os.path.join(run_dir, label),
                           nlim=nlim, step_time=step_time, job=(nodes, ntasks))
        lines.append("step %s %s" % (
            shlex.quote(label), shlex.quote(step_layout(s, b["device"]))))
        lines.append("run_step " + " ".join(shlex.quote(c) for c in cmd))
        meta = dict(s)
        meta.update(label=label, step=s["label"], bench=b["name"],
                    code=b["code"], build=b["build"], device=b["device"],
                    nlim=nlim or b["nlim"], profiler=prof, debug=machine.debug,
                    build_info="build_info.%s-%s.txt" % (b["code"], b["build"]))
        steps_meta.append(meta)
    lines += ["",
              "echo",
              "echo \"Summary   $npass of $nsteps steps ok\"",
              "for f in \"${failed[@]}\"; do echo \"  FAILED  $f\"; done",
              "echo \"Finished  $(date)\"",
              "",
              ("# Peak memory per step; collect re-queries sacct if this is "
               "incomplete."),
              "sacct %s -j \"$SLURM_JOB_ID\" > sacct.txt 2>/dev/null || true"
              % SACCT_ARGS, ""]

    script = os.path.join(run_dir, "job.sh")
    with open(script, "w") as f:
        f.write("\n".join(lines))
    first = entries[0][0]
    meta = {"machine": machine.name, "cluster": cl.name, "mode": mode,
            "bench": job_name if mode == "verify" else first["name"],
            "code": first["code"], "build": first["build"], "device": device,
            "desc": desc, "profiler": profiler,
            "created": run_dir.rsplit(os.sep, 1)[-1], "steps": steps_meta}
    with open(os.path.join(run_dir, "bench.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return script


def write_array(machine, scripts, path, job_name, device, time, shape):
    """Write a job-array script whose task i runs scripts[i].

    The scripts are job.sh files from write_job with the same job_shape
    `shape`; their #SBATCH lines are ignored here.  Each task logs to
    slurm-<jobid>.out in its script's run directory, as a job of its own
    would.
    """
    nodes, ntasks, cpus, gpus = shape
    header = sbatch_header(machine.cluster, job_name, nodes, ntasks, cpus,
                           time, device, path[:-len(".sh")] + "-%A_%a.out",
                           gpus_per_node=gpus)
    header += "#SBATCH --array=0-%d\n" % (len(scripts) - 1)
    lines = [header,
             "# Generated by glaux.py: one task per benchmark job script.",
             "scripts=(",
             *("  %s" % shlex.quote(s) for s in scripts),
             ")",
             "script=${scripts[$SLURM_ARRAY_TASK_ID]}",
             'exec bash "$script" > "${script%/*}/slurm-$SLURM_JOB_ID.out" 2>&1',
             ""]
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return path


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------
NUM = r"([-+0-9.eE]+|inf|nan)"
PATTERNS = {
    "zc_cpu": re.compile(r"zone-cycles/cpu_second\s*=\s*" + NUM),
    "zc_omp": re.compile(r"zone-cycles/omp_wsecond\s*=\s*" + NUM),
    "cpu_time": re.compile(r"cpu time used\s*=\s*" + NUM),
    "omp_time": re.compile(r"omp wtime used\s*=\s*" + NUM),
    "cycle": re.compile(r"time=\S+\s+cycle=(\d+)"),
}

FIELDS = ["cluster", "machine", "bench", "code", "build", "device", "run",
          "jobid", "step", "nodes", "ranks", "threads", "gpus",
          "cells_per_rank", "cycles", "zcps", "zcps_per_rank", "efficiency",
          "solver_s", "s_per_cycle", "wall_s", "rss_gb", "node_rss_gb", "rc",
          "profiler", "commit"]


def parse_step(run_dir, s):
    res = {}
    log = os.path.join(run_dir, s["label"] + ".log")
    if os.path.exists(log):
        with open(log, errors="replace") as f:
            text = f.read()
        for k, pat in PATTERNS.items():
            m = pat.findall(text)
            if m:
                res[k] = float(m[-1])
    tfile = os.path.join(run_dir, s["label"] + ".time")
    if os.path.exists(tfile):
        with open(tfile) as f:
            kv = dict(x.split("=", 1) for x in f.read().split())
        res["rc"] = int(kv["rc"])
        res["wall"] = float(kv["end"]) - float(kv["start"])
        if "slurm_step" in kv:
            res["slurm_step"] = int(kv["slurm_step"])
    return res


def rss_bytes(text):
    """A sacct memory figure ("123456K", "1.50G", "0") in bytes, or None."""
    m = re.match(r"([0-9.]+)([KMGTP]?)$", text.strip())
    if not m:
        return None
    return float(m.group(1)) * 1024**" KMGTP".index(m.group(2) or " ")


def parse_sacct(text):
    """{step number: MaxRSS in bytes} from `sacct SACCT_ARGS` output (job IDs
    "<job>.<step>", or "<array job>_<task>.<step>" for array tasks)."""
    out = {}
    for line in text.splitlines():
        fields = line.split("|")
        m = re.match(r"\d+(?:_\d+)?\.(\d+)$", fields[0])
        rss = rss_bytes(fields[1]) if m and len(fields) > 1 else None
        if rss is not None:
            out[int(m.group(1))] = rss
    return out


def step_memory(run_dir, jobid, nsteps):
    """Peak memory of each Slurm step of a run, from the sacct.txt the job
    wrote, or from sacct (cached in sacct.txt) if that file is incomplete."""
    path = os.path.join(run_dir, "sacct.txt")
    mem = {}
    if os.path.exists(path):
        with open(path) as f:
            mem = parse_sacct(f.read())
    if len(mem) < nsteps and jobid:
        try:
            text = subprocess.check_output(
                ["sacct"] + shlex.split(SACCT_ARGS) + ["-j", jobid],
                universal_newlines=True, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.CalledProcessError):
            return mem
        fresh = parse_sacct(text)
        if len(fresh) > len(mem):
            mem = fresh
            with open(path, "w") as f:
                f.write(text)
    return mem


def read_kv(path):
    out = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if "=" in line:
                    k, v = line.rstrip("\n").split("=", 1)
                    out[k] = v
    return out


def latest_jobid(run_dir):
    """The highest Slurm job id among a run's slurm-<jobid>.out files, or ""."""
    ids = [int(m.group(1)) for m in (
        re.match(r"slurm-(\d+)\.out$", os.path.basename(p))
        for p in glob.glob(os.path.join(run_dir, "slurm-*.out"))) if m]
    return str(max(ids)) if ids else ""


def bench_runs(machine, name):
    """Run directories of benchmark `name` on `machine` (matching its debug
    setting), newest first."""
    base = os.path.join(machine.cluster.run_root, machine.name, name)
    if not os.path.isdir(base):
        return []
    return [os.path.join(base, d) for d in sorted(os.listdir(base),
                                                  reverse=True)
            if d.endswith(DEBUG_SUFFIX) == bool(machine.debug)
            and os.path.exists(os.path.join(base, d, "bench.json"))]


def run_state(run_dir):
    """'active' if a job of the run is queued or running, 'complete' if every
    step finished with rc=0, else 'incomplete' (unfinished or failed)."""
    ids = set()
    try:
        with open(os.path.join(run_dir, "submitted_jobid")) as f:
            ids.add(f.read().strip())
    except OSError:
        pass
    ids.add(latest_jobid(run_dir))
    if any(j and job_active(j) for j in ids):
        return "active"
    try:
        with open(os.path.join(run_dir, "bench.json")) as f:
            steps = json.load(f)["steps"]
    except (OSError, ValueError, KeyError):
        return "incomplete"
    if all(parse_step(run_dir, s).get("rc") == 0 for s in steps):
        return "complete"
    return "incomplete"


def collect_rows(run_root, cluster=None, machine=None):
    rows = []
    for meta_file in sorted(glob.glob(os.path.join(run_root, "*", "*", "*",
                                                   "bench.json"))):
        run_dir = os.path.dirname(meta_file)
        with open(meta_file) as f:
            meta = json.load(f)
        if cluster and meta["cluster"] != cluster:
            continue
        if machine and meta["machine"] != machine:
            continue
        jobid = latest_jobid(run_dir)
        base = {}
        mem = step_memory(run_dir, jobid, len(meta["steps"]))
        for s in meta["steps"]:
            # Older runs kept benchmark details only at the top level.
            for k in ("bench", "code", "build", "device"):
                s.setdefault(k, meta[k])
            info = read_kv(os.path.join(run_dir, s.get("build_info",
                                                       "build_info.txt")))
            r = parse_step(run_dir, s)
            ranks = s["nodes"] * s["ranks_per_node"]
            gpus = ranks * s["gpus_per_rank"]
            # Rates are per MPI rank; GPU runs have one rank per GPU.
            cells = s.get("cells_per_rank")
            if cells is None and s.get("cells_per_unit"):
                # Older runs: cells per core (CPU) or per GPU.
                cells = s["cells_per_unit"] * (
                    s["threads"] if s["device"] == "cpu" else s["gpus_per_rank"])
            # Athena++ built with OpenMP (older runs) reports a wall-clock rate
            # too; prefer it because cpu_second sums CPU time over threads.
            # Pure-MPI Athena++ only has cpu_second: clock() CPU time of rank
            # 0, which leaves out time spent blocked (not busy-polling).
            zcps = r.get("zc_omp", r.get("zc_cpu"))
            # Solver time: Athena++'s OpenMP wall time if present, else its
            # CPU time; AthenaK reports wall time.
            solver = r.get("omp_time", r.get("cpu_time"))
            spc = solver / r["cycle"] if solver and r.get("cycle") else None
            per = zcps / ranks if zcps else None
            # Largest rank's peak RSS; times ranks per node, an upper bound
            # on the memory a node needs.
            rss = mem.get(r.get("slurm_step"))
            rss = rss / 1024**3 if rss is not None else None
            # Efficiency: rate per rank per thread, relative to the run's
            # first step.  With one thread per rank (every run but AthenaK's
            # hybrid sweep) that is the per-rank ratio.
            eff = per / s["threads"] if per else None
            if eff and s["bench"] not in base:
                base[s["bench"]] = eff
            b0 = base.get(s["bench"])
            row = {"cluster": meta["cluster"], "machine": meta["machine"],
                   "mode": meta.get("mode", "bench"), "job": meta["bench"],
                   "bench": s["bench"], "code": s["code"],
                   "build": s["build"] + (DEBUG_SUFFIX if s.get("debug")
                                          else ""),
                   "device": s["device"], "run": meta["created"], "jobid": jobid,
                   "run_dir": run_dir,
                   "step": s.get("step", s["label"]), "label": s["label"],
                   "done": "rc" in r,
                   "nodes": s["nodes"], "ranks": ranks, "threads": s["threads"],
                   "gpus": gpus, "cells_per_rank": cells or "",
                   "cycles": int(r["cycle"]) if "cycle" in r else "",
                   "zcps": "%.4g" % zcps if zcps else "",
                   "zcps_per_rank": "%.4g" % per if per else "",
                   "efficiency": "%.3f" % (eff / b0) if eff and b0 else "",
                   "solver_s": "%.2f" % solver if solver else "",
                   "s_per_cycle": "%.4g" % spc if spc else "",
                   "wall_s": "%.2f" % r["wall"] if "wall" in r else "",
                   "rss_gb": "%.2f" % rss if rss is not None else "",
                   "node_rss_gb": ("%.1f" % (rss * s["ranks_per_node"])
                                   if rss is not None else ""),
                   "rc": r.get("rc", ""), "profiler": s.get("profiler", ""),
                   "commit": info.get("commit", "")[:12]}
            rows.append(row)
    return rows


def row_key(r):
    return tuple(str(r[k]) for k in ("machine", "bench", "run", "step"))


def write_csv(path, rows, merge=False):
    """Write rows to a CSV.  With `merge`, keep the rows already in the file
    that `rows` doesn't replace (same machine, bench, run and step), so a
    filtered collect or a pruned runs/ directory doesn't drop committed
    results.  Returns the number of earlier rows kept."""
    merged = {}
    if merge and os.path.exists(path):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                merged[row_key(r)] = r
    kept = len(merged)
    for r in rows:
        if row_key(r) in merged:
            kept -= 1
        merged[row_key(r)] = r
    # Group by run; the sort is stable, so steps keep their order.
    out = sorted(merged.values(), key=lambda r: (r["machine"], r["bench"],
                                                 r["run"]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    return kept


def print_table(rows):
    cols = ["step", "nodes", "ranks", "threads", "gpus", "cycles", "zcps",
            "zcps_per_rank", "efficiency", "s_per_cycle", "wall_s",
            "node_rss_gb", "rc"]
    groups = []                 # [(title, rows)], one per run
    key = None
    for r in rows:
        k = (r["machine"], r["job"], r["run"])
        if k != key:
            key = k
            unit = "rank = per-GPU" if r["device"] == "gpu" else "rank"
            groups.append(("\n%s  %s  run %s  job %s  (%s, per-%s rates)" % (
                r["machine"], r["bench"], r["run"], r["jobid"] or "-",
                r["commit"] or "?", unit), []))
        groups[-1][1].append([r[c] for c in cols])
    for title, group in groups:
        ui.table(cols, group, title=title)


def print_verify(rows):
    """Pass/fail table for verification runs; returns the number of failures."""
    failures, key = 0, None
    for r in rows:
        k = (r["machine"], r["job"], r["run"])
        if k != key:
            key = k
            print("\n%s  %s  job %s\n  %s" % (r["machine"], r["job"],
                                             r["jobid"] or "-", r["run_dir"]))
        if not r["done"]:
            status = "NOT RUN"
        elif r["rc"] == 0 and r["cycles"] == 1:
            status = "PASS"
        else:
            status = "FAIL"
        failures += status != "PASS"
        print("  %s %-36s rc=%-4s cycles=%-4s %s" % (
            ui.status("%-8s" % status), r["label"], r["rc"], r["cycles"],
            "-> %s.log" % r["label"] if status == "FAIL" else ""))
    return failures


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------
def cmd_list(args):
    for m in machines_for(args.machine):
        cl = m.cluster
        print("%s  (cluster %s: %d cores/node, %d GPUs/node)" % (
            m.name, cl.name, cl.cores_per_node, cl.gpus_per_node))
        for key in ("account", "mail_user"):
            print("  %-10s %s" % (key, cl.describe(key, cl.get(key))))
        print("  %-10s %s" % ("build_hdf5", cl.describe(
            "build_hdf5", hdf5_mode(cl) if cl.get("build_hdf5") else "ask")))
        for key in ("build_root", "run_root"):
            print("  %-10s %s" % (key, cl.describe(key, getattr(cl, key))))
        for b in m.benchmarks():
            ok = m.can_build(b["code"], b["build"])
            print("  %-26s %-4s %-18s %s" % (
                b["name"], b["device"], "%s-%s" % (b["code"], b["build"]),
                b["desc"] if ok else "(skipped: toolchain lacks flags)"))
            if args.verbose and ok:
                for s in b["steps"]:
                    cmd = step_command(m, b, s, "none", s["label"])
                    print("      %s: %s" % (s["label"], " ".join(cmd)))
        print()


# Per-node sinfo output: name, sockets:cores:threads, GRES, partition.
SINFO_FORMAT = "%N|%z|%G|%P"


def sinfo_cmd(partition=None):
    cmd = ["sinfo", "-h", "-N", "-o", SINFO_FORMAT]
    return cmd + ["-p", partition] if partition else cmd


def sinfo_nodes(sinfo_text):
    """{node: (physical cores, GPUs, GPU type, {partitions})} from
    `sinfo -h -N -o SINFO_FORMAT` (or without the partition field).  %z is
    sockets:cores:threads; %G is e.g. gpu:h100:4(S:0-1).  A node is listed
    once per partition; the default partition ends with '*'."""
    nodes = {}
    for line in sinfo_text.splitlines():
        fields = line.strip().split("|")
        if len(fields) not in (3, 4):
            continue
        name, sct, gres = fields[:3]
        sockets, cores = sct.split(":")[:2]
        gpus = re.findall(r"gpu(?::([^:,(]+))?:(\d+)", gres)
        node = nodes.setdefault(name, (
            int(sockets) * int(cores), sum(int(n) for _, n in gpus),
            next((t for t, _ in gpus if t), ""), set()))
        if len(fields) == 4:
            node[3].add(fields[3])
    return nodes


def node_shapes(sinfo_text):
    """{(physical cores, GPUs): node count} from sinfo_nodes."""
    shapes = {}
    for cores, gpus, _, _ in sinfo_nodes(sinfo_text).values():
        shapes[(cores, gpus)] = shapes.get((cores, gpus), 0) + 1
    return shapes


def cmd_probe(args):
    """Compare each cluster file's node sizes with what Slurm reports."""
    names = args.cluster or known_clusters()
    clusters = []
    for name in names:
        base = Cluster(name)
        clusters += [Cluster(name, n) for n in base.nodes] or [base]
    for cl in clusters:
        print("%s%s" % (cl.name, " (%s)" % cl.node if cl.node else ""))
        for device, cores, gpus in (
                ("cpu", cl.cores_per_node, 0),
                ("gpu", cl.gpu_cores_per_node, cl.gpus_per_node)):
            if device == "gpu" and not gpus:
                continue
            part = cl.get("%s_partition" % device)
            cmd = sinfo_cmd(part)
            try:
                text = subprocess.check_output(cmd, universal_newlines=True)
            except (OSError, subprocess.CalledProcessError) as e:
                sys.exit("  %s failed: %s (run probe on the cluster)"
                         % (" ".join(cmd), e))
            shapes = node_shapes(text)
            if device == "gpu":
                shapes = {s: n for s, n in shapes.items() if s[1]}
            print("  %s partition %s: config says %d cores%s" % (
                device, part or "(default)", cores,
                ", %d GPUs" % gpus if gpus else ""))
            for (c, g), n in sorted(shapes.items(), key=lambda x: -x[1]):
                ok = c == cores and (device == "cpu" or g == gpus)
                print("    %4d nodes: %3d cores, %d GPUs  %s" % (
                    n, c, g, "ok" if ok else "<-- differs"))


def cmd_setup_file(args):
    """Print the path of the environment setup file for a machine."""
    print(Machine(args.machine).setup_file(args.device))


def cmd_build(args):
    failed = False
    for m in selected_machines(args):
        print(m.name)
        prepare_hdf5(m, args)
        needed = []
        for b in select(m, args):
            if (b["code"], b["build"]) not in needed:
                needed.append((b["code"], b["build"]))
        submitted = {}
        for code, build in needed:
            ensure_build(m, code, build, args, submitted)
        failed |= BUILD_FAILED in submitted.values()
    if failed:
        sys.exit(1)


def dir_size(path):
    """Bytes under `path` (files only; symlinks are not followed)."""
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def human_size(n):
    for unit in ("B", "kB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return "%.0f %s" % (n, unit) if unit == "B" else "%.1f %s" % (n, unit)
        n /= 1000.0


def clean_targets(machine, args):
    """The build directories of `machine` that `clean` would remove, as
    (path, reason-to-skip or None).  With --bench, only the builds those
    benchmarks need; otherwise every build directory the machine has,
    including variants the suite no longer defines.  --device keeps the
    builds for that device (variants the suite doesn't know are kept then)."""
    root = os.path.join(machine.cluster.build_root, machine.name)
    if args.bench:
        names = set()
        for b in select(machine, args):
            name = "%s-%s" % (b["code"], b["build"])
            names |= {name, name + DEBUG_SUFFIX}
    elif os.path.isdir(root):
        names = set(os.listdir(root))
    else:
        names = set()
    out = []
    for name in sorted(names):
        path = os.path.join(root, name)
        if not os.path.isdir(path):
            continue
        code, _, build = name.partition("-")
        if build.endswith(DEBUG_SUFFIX):
            build = build[:-len(DEBUG_SUFFIX)]
        known = (benchmarks.ATHENA_BUILDS if code == "athena"
                 else benchmarks.ATHENAK_BUILDS if code == "athenak" else {})
        if args.device and (build not in known
                            or build_device(code, build) != args.device):
            continue
        skip = None
        jobid_file = os.path.join(path, "build_jobid")
        if os.path.exists(jobid_file):
            with open(jobid_file) as f:
                jobid = f.read().strip()
            if jobid and job_active(jobid):
                skip = "build job %s is still active" % jobid
        out.append((path, skip))
    return out


def orphan_targets(machines):
    """Build directories under the machines' clusters' build roots that
    belong to no machine any more (e.g. after a rename).  Only directories
    named <cluster>_... are considered."""
    known = set(known_machines())
    out, seen = [], set()
    for m in machines:
        root = m.cluster.build_root
        if root in seen or not os.path.isdir(root):
            continue
        seen.add(root)
        for name in sorted(os.listdir(root)):
            if (name not in known and "_" in name
                    and name.startswith(m.cluster.name + "_")
                    and os.path.isdir(os.path.join(root, name))):
                out.append((os.path.join(root, name), None))
    return out


def cmd_clean(args):
    """Remove build directories (never run directories or results)."""
    machines = selected_machines(args)
    targets = []
    for m in machines:
        targets += clean_targets(m, args)
    if args.orphans:
        if args.bench or args.device:
            sys.exit("--orphans removes whole machines' builds: it cannot be "
                     "combined with --bench or --device.")
        targets += orphan_targets(machines)
    if not targets:
        ui.info("No builds to remove.")
        return
    total = 0
    for path, skip in targets:
        size = dir_size(path)
        if not skip:
            total += size
        ui.info("  %-9s %s%s" % (human_size(size), os.path.relpath(path)
                                 if path.startswith(REPO + os.sep) else path,
                                 "   (skipped: %s)" % skip if skip else ""))
    doomed = [p for p, skip in targets if not skip]
    ui.info("%d build director%s, %s" % (len(doomed),
                                          "y" if len(doomed) == 1 else "ies",
                                          human_size(total)))
    if args.dry_run or not doomed:
        if args.dry_run:
            ui.info("[dry-run] nothing removed")
        return
    if not args.yes:
        if not sys.stdin.isatty():
            sys.exit("Not removing anything: no terminal to ask on.  Pass "
                     "--yes to remove without asking, or --dry-run to list.")
        if not ui.confirm("Remove them?", False):
            ui.info("Nothing removed.")
            return
    for path in doomed:
        shutil.rmtree(path)
    ui.info("Removed %d director%s.  `submit` rebuilds what it needs."
            % (len(doomed), "y" if len(doomed) == 1 else "ies"))


def cmd_submit(args):
    if getattr(args, "missing", False) and args.verify:
        sys.exit("--missing applies to benchmarks, not --verify")
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    failed = False
    for m in selected_machines(args):
        print(m.name)
        prepare_hdf5(m, args)
        submitted = {}
        ready = []                      # (benchmark, build job id or None)
        for b in select(m, args):
            if getattr(args, "missing", False):
                done = [(run_state(d), d) for d in bench_runs(m, b["name"])]
                done = [x for x in done if x[0] != "incomplete"]
                if done:
                    print("  %-26s skipped: run %s %s" % (
                        b["name"], os.path.basename(done[0][1]), done[0][0]))
                    continue
            dep = None if args.no_build else ensure_build(
                m, b["code"], b["build"], args, submitted)
            if dep == BUILD_FAILED:
                print("  %-26s skipped: build %s-%s failed" % (
                    b["name"], b["code"], b["build"]))
                continue
            ready.append((b, dep))
        failed |= BUILD_FAILED in submitted.values()
        if args.verify:
            submit_verify_report(
                m, submit_verify(m, ready, args, stamp), args, stamp)
            continue
        jobs = []               # (shape, time, (benchmark, dep, script, dir))
        for b, dep in ready:
            run_dir = os.path.join(m.cluster.run_root, m.name, b["name"],
                                   stamp + (DEBUG_SUFFIX if m.debug else ""))
            os.makedirs(run_dir, exist_ok=True)
            if args.profile_steps == "all":
                profiled = {s["label"] for s in b["steps"]}
            elif args.profile_steps == "last":
                profiled = {b["steps"][-1]["label"]}
            else:
                profiled = set(args.profile_steps.split(","))
            entries = [(b, s, s["label"]) for s in b["steps"]]
            time = args.time or b["time"]
            script = write_job(
                m, entries, run_dir, "bench-%s" % b["name"], b["device"], time,
                b["desc"], profiler=args.profiler, profiled=profiled)
            shape = (b["device"],) + job_shape(m, entries, b["device"])
            jobs.append((shape, time, (b, dep, script, run_dir)))
        failed |= submit_arrays(m, jobs, args, stamp)
    if failed:
        sys.exit(1)


def record_jobid(run_dir, jobid, dry_run):
    """Note the job id in the run directory, so `submit --missing` can tell
    that a job still waiting in the queue is active."""
    if dry_run:
        return
    with open(os.path.join(run_dir, "submitted_jobid"), "w") as f:
        f.write("%s\n" % jobid)


def submit_arrays(machine, jobs, args, stamp):
    """Submit benchmark jobs, those asking for the same resources as one job
    array (see array_groups).  An array waits on every build its tasks
    need; a job alone in its group is submitted as it is.  A job sbatch
    rejects is reported and the others are still submitted; returns True
    if any was rejected."""
    arrays_dir = os.path.join(machine.cluster.run_root, machine.name, "arrays",
                              stamp)
    rejected = False
    for i, (shape, time, group) in enumerate(array_groups(jobs)):
        deps = sorted({dep for _, dep, _, _ in group if dep}) or None
        names = ", ".join(b["name"] for b, _, _, _ in group)
        try:
            if len(group) == 1:
                b, _, script, run_dir = group[0]
                jobid = sbatch(script, deps, args.dry_run)
                record_jobid(run_dir, jobid, args.dry_run)
                print("  %-26s job %-10s %s" % (b["name"], jobid, run_dir))
                continue
            device, nodes = shape[:2]
            name = "bench-%s-%dn" % (device, nodes)
            os.makedirs(arrays_dir, exist_ok=True)
            script = write_array(
                machine, [s for _, _, s, _ in group],
                os.path.join(arrays_dir, "%s-%d.sh" % (name, i)),
                name, device, time, shape[1:])
            jobid = sbatch(script, deps, args.dry_run)
        except SubmitError as e:
            rejected = True
            print("  NOT SUBMITTED (%s): %s" % (e, names), file=sys.stderr)
            continue
        print("  array %s: %d jobs, %s, %s" % (jobid, len(group), time, script))
        for task, (b, _, _, run_dir) in enumerate(group):
            record_jobid(run_dir, "%s_%d" % (jobid, task), args.dry_run)
            print("  %-26s job %-10s %s" % (b["name"], "%s_%d" % (jobid, task),
                                            run_dir))
    return rejected


def submit_verify(machine, ready, args, stamp):
    """One small job per device running every check for exactly one cycle."""
    cl = machine.cluster
    jobids = []
    for device in ("cpu", "gpu"):
        chosen = [(b, dep) for b, dep in ready if b["device"] == device]
        if not chosen:
            continue
        entries = [(b, b["steps"][0], b["name"]) for b, _ in chosen]
        deps = sorted({dep for _, dep in chosen if dep})
        name = "verify-%s" % device
        run_dir = os.path.join(cl.run_root, machine.name, name, stamp)
        os.makedirs(run_dir, exist_ok=True)
        script = write_job(
            machine, entries, run_dir, name, device,
            args.time or cl.get("verify_time", "00:15:00"),
            "Verification: one small run per executable and input, 1 cycle",
            mode="verify", nlim=1,
            step_time=cl.get("verify_step_time", "00:03:00"))
        jobid = sbatch(script, deps or None, args.dry_run)
        jobids.append(jobid)
        print("  %-26s job %-10s %d steps, %s" % (name, jobid, len(entries),
                                                  run_dir))
    return jobids


def submit_verify_report(machine, jobids, args, stamp):
    """A tiny job that runs `collect --verify` once every verify job has
    ended (however it ended), so the PASS/FAIL table is waiting in its
    output file.  Slurm mails when it ends, pass or fail; it exits 1 if any
    step failed, so the mail's subject says FAILED."""
    if not jobids or getattr(args, "no_report", False):
        return
    cl = machine.cluster
    run_dir = os.path.join(cl.run_root, machine.name, "verify-report", stamp)
    os.makedirs(run_dir, exist_ok=True)
    script = os.path.join(run_dir, "report.sh")
    with open(script, "w") as f:
        f.write(sbatch_header(cl, "verify-report", 1, 1, 1, "00:05:00", "cpu",
                              os.path.join(run_dir, "report.out"),
                              exclusive=False, mail_type="END"))
        f.write("\ncd %s\n%s glaux.py collect --verify %s\n" % (
            shlex.quote(REPO), shlex.quote(sys.executable),
            shlex.quote(machine.name)))
    os.chmod(script, 0o755)
    jobid = sbatch(script, jobids, args.dry_run, when="afterany")
    print("  %-26s job %-10s %s" % ("verify-report", jobid,
                                    os.path.join(run_dir, "report.out")))


def cmd_collect(args):
    if args.machine:
        run_roots = {Machine(n).cluster.run_root for n in args.machine}
    else:
        run_roots = {os.path.join(REPO, "runs")}
        for name in known_clusters():
            run_roots.add(Cluster(name).run_root)
    if args.run_root:
        run_roots = {expand(args.run_root)}
    rows = []
    for root in sorted(run_roots):
        rows += collect_rows(root, args.cluster)
    if args.machine:
        names = {Machine(n).name for n in args.machine}
        rows = [r for r in rows if r["machine"] in names]
    if args.verify:
        # Only the latest verification run of each machine/device.
        latest = {}
        for r in rows:
            if r["mode"] == "verify":
                k = (r["machine"], r["job"])
                latest[k] = max(latest.get(k, ""), r["run"])
        rows = [r for r in rows if r["mode"] == "verify"
                and r["run"] == latest[(r["machine"], r["job"])]]
    else:
        rows = [r for r in rows if r["mode"] != "verify"]
        if not args.all:
            # Skip steps that never ran to completion (queued, cancelled...).
            rows = [r for r in rows if r["done"]]
    if not rows:
        sys.exit("No results found under %s" % ", ".join(sorted(run_roots)))
    if args.verify:
        failures = print_verify(rows)
        print("\n%d of %d steps did not pass" % (failures, len(rows))
              if failures else "\nAll %d steps passed" % len(rows))
        sys.exit(1 if failures else 0)
    print_table(rows)
    if args.output:
        write_csv(args.output, rows)
        print("\nWrote %s (%d rows)" % (args.output, len(rows)))
        return
    os.makedirs(os.path.join(REPO, "results"), exist_ok=True)
    for cluster in sorted({r["cluster"] for r in rows}):
        out = os.path.join(REPO, "results", cluster + ".csv")
        new = [r for r in rows if r["cluster"] == cluster]
        kept = write_csv(out, new, merge=True)
        print("\nUpdated %s (%d rows collected, %d earlier rows kept)"
              % (out, len(new), kept))


def cmd_setup(args):
    # setup_wizard imports glaux: let it share this module when glaux.py
    # runs as a script, rather than loading a second copy.
    sys.modules.setdefault("glaux", sys.modules[__name__])
    import setup_wizard
    setup_wizard.main(args)


def main():
    p = argparse.ArgumentParser(
        description=__doc__.replace("./glaux.py", command()),
        formatter_class=argparse.RawDescriptionHelpFormatter)
    look = p.add_mutually_exclusive_group()
    look.add_argument("--pretty", dest="ui_mode", action="store_const",
                      const="pretty",
                      help="colors, tables and arrow-key menus even into a "
                           "pipe (needs rich and questionary)")
    look.add_argument("--plain", dest="ui_mode", action="store_const",
                      const="plain", help="plain text only")
    sub = p.add_subparsers(dest="command")
    sub.required = True

    def add_selection(sp):
        sp.add_argument("machine", nargs="*",
                        help="machine names (default: ask, among the "
                             "inferred cluster's machines)")
        sp.add_argument("--cluster", help="cluster whose machines to offer "
                                          "(default: inferred from Slurm and "
                                          "the hostname)")
        sp.add_argument("--bench", action="append",
                        help="benchmark name glob, repeatable "
                             "(e.g. 'athenak-gpu-*')")
        sp.add_argument("--device", choices=["cpu", "gpu"])
        sp.add_argument("--dry-run", action="store_true",
                        help="write scripts but do not call sbatch/build")

    sp = sub.add_parser("setup",
                        help="guided quick start: user.ini, cluster and "
                             "toolchain files, then a check")
    sp.add_argument("--cluster", help="cluster name (default: inferred from "
                                      "Slurm and the hostname)")
    sp.add_argument("--module-avail", metavar="FILE",
                    help="read `module -t avail` output from FILE instead "
                         "of running it (e.g. to try setup off-cluster)")
    sp.add_argument("--module-show", metavar="DIR",
                    help="read `module show X` output from DIR/show-<X with "
                         "/ as ->.txt instead of running it")
    sp.add_argument("--dry-run", action="store_true",
                    help="show what would be written and run, and change "
                         "nothing")
    sp.add_argument("--rebuild", action="store_true",
                    help="have the final `submit --verify` rebuild every "
                         "executable even if a build exists")
    sp.add_argument("--debug", action="store_true",
                    help="have the final `submit --verify` use debug builds "
                         "(see `build --debug`)")
    sp.set_defaults(func=cmd_setup)

    sp = sub.add_parser("list", help="show machines and benchmarks")
    sp.add_argument("machine", nargs="*")
    sp.add_argument("-v", "--verbose", action="store_true",
                    help="also print every step's command line")
    sp.set_defaults(func=cmd_list)

    sp = sub.add_parser("probe", help="compare the .cluster files' cores and "
                                      "GPUs per node with sinfo (run on the "
                                      "cluster)")
    sp.add_argument("cluster", nargs="*",
                    help="cluster names (default: all in machines/)")
    sp.set_defaults(func=cmd_probe)

    sp = sub.add_parser("setup-file", help="write and print the environment "
                                           "setup file of a machine (for "
                                           "scripts/build_hdf5.sh)")
    sp.add_argument("machine")
    sp.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    sp.set_defaults(func=cmd_setup_file)

    def add_build_mode(sp):
        sp.add_argument("--build-mode", choices=["login", "job"],
                        help="build in this shell (login, the default) or as "
                             "Slurm jobs (job); overrides build_mode in the "
                             ".cluster file")
        sp.add_argument("-k", "--keep-going", action="store_true",
                        help="after a failed build, carry on with the other "
                             "builds (and benchmarks) instead of stopping; "
                             "still exits 1 at the end")
        sp.add_argument("--debug", action="store_true",
                        help="compile in debug mode (Athena++ configure.py "
                             "-debug, AthenaK CMAKE_BUILD_TYPE=Debug) into "
                             "separate <code>-<build>-debug directories, "
                             "and run those executables")

    sp = sub.add_parser("build", help="build executables")
    add_selection(sp)
    add_build_mode(sp)
    sp.add_argument("--rebuild", action="store_true",
                    help="rebuild even if a build exists")
    sp.set_defaults(func=cmd_build)

    sp = sub.add_parser("clean", help="remove build directories (not runs "
                                      "or results)")
    add_selection(sp)
    for action in sp._actions:
        if action.dest == "dry_run":
            action.help = "list what would be removed; remove nothing"
    sp.add_argument("--orphans", action="store_true",
                    help="also remove build directories of machines that no "
                         "longer exist (e.g. renamed "
                         "toolchains)")
    sp.add_argument("-y", "--yes", action="store_true",
                    help="remove without asking")
    sp.set_defaults(func=cmd_clean)

    sp = sub.add_parser("submit", help="submit benchmark jobs (building missing "
                                       "executables first)")
    add_selection(sp)
    add_build_mode(sp)
    sp.add_argument("--profiler", choices=sorted(PROFILERS), default="none")
    sp.add_argument("--profile-steps", default="last",
                    help="'last' (default), 'all', or comma-separated labels")
    sp.add_argument("--time", help="override job time limit (HH:MM:SS)")
    sp.add_argument("--rebuild", action="store_true",
                    help="rebuild executables before running")
    sp.add_argument("--no-build", action="store_true",
                    help="never build; assume executables exist")
    sp.add_argument("--verify", action="store_true",
                    help="quick check: one small job per device that runs "
                         "each executable and input file for 1 cycle "
                         "(benchmarks.checks)")
    sp.add_argument("--missing", action="store_true",
                    help="skip benchmarks that already have a complete run "
                         "(every step rc=0) or one still queued/running; "
                         "submit the rest (never run, unfinished, failed)")
    sp.add_argument("--no-report", action="store_true",
                    help="with --verify, do not queue the job that runs "
                         "`collect --verify` afterwards")
    sp.set_defaults(func=cmd_submit)

    sp = sub.add_parser("collect", help="parse run logs into results/<cluster>.csv")
    sp.add_argument("machine", nargs="*",
                    help="restrict to these machines (also locates run_root)")
    sp.add_argument("--cluster")
    sp.add_argument("--run-root", help="directory holding the runs")
    sp.add_argument("--verify", action="store_true",
                    help="report the latest --verify runs as PASS/FAIL "
                         "(exit status 1 if any failed)")
    sp.add_argument("--all", action="store_true",
                    help="keep steps that haven't finished (queued, "
                         "cancelled, failed to start); skipped by default")
    sp.add_argument("-o", "--output",
                    help="write all collected rows to this CSV instead of "
                         "merging them into results/<cluster>.csv")
    sp.set_defaults(func=cmd_collect)

    args = p.parse_args()
    ui.set_mode(args.ui_mode)
    try:
        args.func(args)
    except SubmitError as e:
        sys.exit("error: %s" % e)


if __name__ == "__main__":
    main()
