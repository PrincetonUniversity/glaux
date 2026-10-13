#!/usr/bin/env python3
"""Build, submit and collect Athena++ / AthenaK benchmarks on a Slurm cluster.

    ./bench.py list    stellar-ai_Intel-OneAPI_IntelMPI
    ./bench.py build   stellar-ai_Intel-OneAPI_IntelMPI [--build-mode job]
    ./bench.py submit  stellar-ai_Intel-OneAPI_IntelMPI [--bench 'athena-*']
    ./bench.py collect [--cluster stellar-ai]

A machine is named by its env file, machines/<cluster>_<toolchain>.env; the
cluster settings come from machines/<cluster>.cluster.  Benchmarks are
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
import subprocess
import sys

import benchmarks

REPO = os.path.dirname(os.path.abspath(__file__))
MACHINES = os.path.join(REPO, "machines")

# Profilers.  "outer" wraps the whole srun command (Linaro Forge tools);
# "inner" sits between srun and the executable (one instance per rank).
# {out} is the per-step output prefix.
PROFILERS = {
    "none": ("", ""),
    "map": ("map --profile --output={out}.map", ""),
    "perf-report": ("perf-report --output={out}.html", ""),
    "ddt": ("ddt --offline --output={out}.ddt.html", ""),
    "nsys": ("", "nsys profile --trace=cuda,mpi,nvtx,osrt --force-overwrite=true "
                 "-o {out}.%q{{SLURM_PROCID}}"),
    "vtune": ("", "vtune -collect hotspots -trace-mpi -result-dir {out}.vtune --"),
}


# --------------------------------------------------------------------------
# Machines
# --------------------------------------------------------------------------
class Cluster:
    def __init__(self, name):
        path = os.path.join(MACHINES, name + ".cluster")
        if not os.path.exists(path):
            sys.exit("Missing cluster file %s (copy machines/TEMPLATE.cluster)"
                     % path)
        cfg = configparser.ConfigParser(inline_comment_prefixes=("#",))
        cfg.read(path)
        self.name = name
        self.slurm = dict(cfg["slurm"]) if cfg.has_section("slurm") else {}
        self.cores_per_node = cfg.getint("cpu", "cores_per_node")
        self.max_nodes = cfg.getint("cpu", "max_nodes", fallback=1)
        self.gpus_per_node = cfg.getint("gpu", "gpus_per_node", fallback=0)
        self.gpu_cores_per_node = cfg.getint("gpu", "cores_per_node",
                                             fallback=self.cores_per_node)
        self.gpu_max_nodes = cfg.getint("gpu", "max_nodes", fallback=1)
        paths = dict(cfg["paths"]) if cfg.has_section("paths") else {}
        self.build_root = expand(paths.get("build_root") or
                                 os.path.join(REPO, "builds"))
        self.run_root = expand(paths.get("run_root") or
                               os.path.join(REPO, "runs"))

    def get(self, key, default=""):
        return self.slurm.get(key, default) or default


class Machine:
    """A cluster + toolchain, defined by machines/<cluster>_<toolchain>.env."""

    def __init__(self, name):
        path = name if name.endswith(".env") else os.path.join(MACHINES,
                                                               name + ".env")
        if not os.path.exists(path):
            sys.exit("No such machine file: %s" % path)
        self.env_file = os.path.abspath(path)
        self.name = os.path.basename(path)[:-len(".env")]
        if "_" not in self.name:
            sys.exit("Machine file must be named <cluster>_<toolchain>.env")
        self.cluster = Cluster(self.name.split("_", 1)[0])
        self.vars = read_env_vars(self.env_file, (
            "ATHENA_CONFIGURE_FLAGS", "ATHENA_HDF5_FLAGS",
            "ATHENAK_CPU_CMAKE_FLAGS", "ATHENAK_GPU_CMAKE_FLAGS"))

    def build_dir(self, code, build):
        return os.path.join(self.cluster.build_root, self.name,
                            "%s-%s" % (code, build))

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
        return bool(self.vars["ATHENAK_%s_CMAKE_FLAGS" % device.upper()])

    def benchmarks(self):
        return benchmarks.define(self.cluster)


def expand(path):
    return os.path.abspath(os.path.expanduser(os.path.expandvars(path)))


def read_env_vars(env_file, names):
    """Source the env file with a no-op `module` and read some variables.

    Only used to decide what can be built, so module loads are skipped.
    """
    script = 'module() { :; }; ml() { :; }; source "$1" >/dev/null 2>&1; '
    script += "".join('printf "%%s\\0" "${%s:-}"; ' % n for n in names)
    out = subprocess.check_output(["bash", "-c", script, "_", env_file],
                                  universal_newlines=True)
    return dict(zip(names, out.split("\0")))


def machines_for(names):
    if names:
        return [Machine(n) for n in names]
    return [Machine(p) for p in sorted(glob.glob(os.path.join(MACHINES, "*.env")))
            if not os.path.basename(p).startswith("TEMPLATE")]


# --------------------------------------------------------------------------
# Slurm helpers
# --------------------------------------------------------------------------
def sbatch_header(cluster, job_name, nodes, ntasks_per_node, cpus_per_task,
                  time, device, output, gpus_per_node=0, exclusive=True):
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
        lines.append("#SBATCH --gpus-per-node=%d" % gpus_per_node)
    if cluster.get("account"):
        lines.append("#SBATCH --account=%s" % cluster.get("account"))
    if part:
        lines.append("#SBATCH --partition=%s" % part)
    if cluster.get("mail_user"):
        lines.append("#SBATCH --mail-user=%s" % cluster.get("mail_user"))
        lines.append("#SBATCH --mail-type=FAIL")
    for extra in cluster.get("%s_extra" % device).split(";"):
        if extra.strip() == "--exclusive" and not exclusive:
            continue
        if extra.strip():
            lines.append("#SBATCH %s" % extra.strip())
    return "\n".join(lines) + "\n"


def sbatch(script, dependency=None, dry_run=False):
    cmd = ["sbatch", "--parsable"]
    if dependency:
        cmd.append("--dependency=afterok:%s" % ":".join(dependency))
    cmd.append(script)
    if dry_run:
        print("    [dry-run] " + " ".join(cmd))
        return "DRYRUN"
    out = subprocess.check_output(cmd, universal_newlines=True)
    return out.strip().split(";")[0]


def job_active(jobid):
    try:
        out = subprocess.check_output(["squeue", "-h", "-j", jobid],
                                      universal_newlines=True,
                                      stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return False
    return bool(out.strip())


JOB_BANNER = r'''
echo "================= SLURM JOB INFO ================="
echo "Job ID          : $SLURM_JOB_ID"
echo "Job Name        : $SLURM_JOB_NAME"
echo "Partition       : $SLURM_JOB_PARTITION"
echo "Nodes Allocated : $SLURM_JOB_NUM_NODES"
echo "Node List       : $SLURM_JOB_NODELIST"
echo "Running on host : $(hostname)"
echo "Start Time      : $(date)"
echo "--------------------------------------------------"
lscpu | grep -E '^(Model name|Socket|Core|Thread|NUMA node\(s\))' || true
command -v nvidia-smi > /dev/null && nvidia-smi -L || true
echo "=================================================="
'''


# --------------------------------------------------------------------------
# Builds
# --------------------------------------------------------------------------
def build_command(machine, code, build):
    dest = machine.build_dir(code, build)
    if code == "athena":
        args = shlex.split(benchmarks.ATHENA_BUILDS[build])
        script = os.path.join(REPO, "scripts", "build_athena.sh")
        return [script, machine.env_file, dest] + args
    device, extra = benchmarks.ATHENAK_BUILDS[build]
    script = os.path.join(REPO, "scripts", "build_athenak.sh")
    return [script, machine.env_file, dest, device] + shlex.split(extra)


def build_device(code, build):
    return "cpu" if code == "athena" else benchmarks.ATHENAK_BUILDS[build][0]


BUILD_FAILED = "FAILED"


def build_mode(machine, args):
    mode = args.build_mode or machine.cluster.get("build_mode", "login")
    if mode not in ("login", "job"):
        sys.exit("build_mode must be 'login' or 'job', not %r" % mode)
    return mode


def ensure_build(machine, code, build, args, submitted):
    """Make sure a build exists or is on its way.

    With build_mode "login" (the default) the build runs here, in the current
    shell; with "job" it is submitted as a Slurm job.  Returns a Slurm job id
    to depend on, None if the build is ready, or BUILD_FAILED.
    `submitted` caches results for this invocation.
    """
    dest = machine.build_dir(code, build)
    key = (machine.name, code, build)
    if key in submitted:
        return submitted[key]
    if os.path.exists(os.path.join(dest, "BUILD_OK")) and not args.rebuild:
        return None
    jobid_file = os.path.join(dest, "build_jobid")
    if os.path.exists(jobid_file) and not args.rebuild:
        with open(jobid_file) as f:
            jobid = f.read().strip()
        if job_active(jobid):
            print("  build %s-%s: waiting on job %s" % (code, build, jobid))
            submitted[key] = jobid
            return jobid

    cmd = build_command(machine, code, build)
    os.makedirs(dest, exist_ok=True)
    cl = machine.cluster
    ncpu = int(cl.get("build_cpus", "8"))
    if build_mode(machine, args) == "login":
        submitted[key] = build_here(code, build, cmd, dest, ncpu, args.dry_run)
        return submitted[key]

    device = build_device(code, build)
    script = os.path.join(dest, "build.sh")
    with open(script, "w") as f:
        f.write(sbatch_header(cl, "build-%s-%s" % (code, build), 1, 1, ncpu,
                              cl.get("build_time", "00:45:00"), device,
                              os.path.join(dest, "build-%j.out"),
                              gpus_per_node=1 if device == "gpu" else 0,
                              exclusive=False))
        f.write("\nset -eo pipefail\nexport BUILD_JOBS=%d\n" % ncpu)
        f.write(" ".join(shlex.quote(c) for c in cmd) + "\n")
    jobid = sbatch(script, dry_run=args.dry_run)
    print("  build %s-%s: submitted job %s" % (code, build, jobid))
    if not args.dry_run:
        with open(jobid_file, "w") as f:
            f.write(jobid + "\n")
    submitted[key] = jobid
    return jobid


def build_here(code, build, cmd, dest, ncpu, dry_run):
    """Build in the current shell (login node), logging to <dest>/build.log."""
    log = os.path.join(dest, "build.log")
    print("  build %s-%s here (make -j%d), log: %s" % (code, build, ncpu, log))
    if dry_run:
        print("    [dry-run] " + " ".join(shlex.quote(c) for c in cmd))
        return None
    env = dict(os.environ, BUILD_JOBS=str(ncpu))
    start = datetime.datetime.now()
    with open(log, "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    if rc != 0:
        with open(log, errors="replace") as f:
            tail = f.readlines()[-15:]
        print("    FAILED (rc=%d); last lines of the log:" % rc)
        sys.stdout.write("".join("      " + line for line in tail))
        return BUILD_FAILED
    print("    done in %ds" % (datetime.datetime.now() - start).seconds)
    return None


# --------------------------------------------------------------------------
# Run jobs
# --------------------------------------------------------------------------
def select(machine, args):
    """Benchmarks matching the command-line filters that this machine can run."""
    chosen = []
    for b in machine.benchmarks():
        if args.bench and not any(fnmatch.fnmatch(b["name"], p)
                                  for p in args.bench):
            continue
        if args.device and b["device"] != args.device:
            continue
        if not machine.can_build(b["code"], b["build"]):
            continue
        chosen.append(b)
    return chosen


def step_command(machine, b, s, profiler, out_prefix):
    cl = machine.cluster
    exe = os.path.join(machine.build_dir(b["code"], b["build"]), "athena")
    inp = os.path.join(REPO, s["input"] or b["input"])
    ntasks = s["nodes"] * s["ranks_per_node"]
    srun = ["srun", "--nodes=%d" % s["nodes"], "--ntasks=%d" % ntasks,
            "--ntasks-per-node=%d" % s["ranks_per_node"],
            "--cpus-per-task=%d" % s["threads"]]
    srun += shlex.split(cl.get("srun_%s_flags" % b["device"]))
    overrides = dict(s["overrides"])
    overrides["time/nlim"] = b["nlim"]
    app = [exe, "-i", inp] + ["%s=%s" % kv for kv in sorted(overrides.items())]
    outer, inner = PROFILERS[profiler]
    cmd = ["env", "OMP_NUM_THREADS=%d" % s["threads"]]
    cmd += shlex.split(outer.format(out=out_prefix)) + srun
    cmd += shlex.split(inner.format(out=out_prefix)) + app
    return cmd


def write_job(machine, b, args, run_dir):
    cl = machine.cluster
    gpu = b["device"] == "gpu"
    nodes = max(s["nodes"] for s in b["steps"])
    if gpu:
        ntasks = cl.gpus_per_node
        cpus = max(1, cl.gpu_cores_per_node // cl.gpus_per_node)
    else:
        ntasks, cpus = cl.cores_per_node, 1

    if args.profile_steps == "all":
        profiled = {s["label"] for s in b["steps"]}
    elif args.profile_steps == "last":
        profiled = {b["steps"][-1]["label"]}
    else:
        profiled = set(args.profile_steps.split(","))

    build_dir = machine.build_dir(b["code"], b["build"])
    lines = [sbatch_header(cl, "bench-%s" % b["name"], nodes, ntasks, cpus,
                           args.time or b["time"], b["device"],
                           os.path.join(run_dir, "slurm-%j.out"),
                           gpus_per_node=cl.gpus_per_node if gpu else 0),
             "# %s" % b["desc"],
             "# Generated by bench.py -- edit benchmarks.py, not this file.",
             "",
             "set -u",
             "cd %s" % shlex.quote(run_dir),
             "source %s" % shlex.quote(machine.env_file),
             "module list 2>&1",
             JOB_BANNER,
             "cp %s ." % shlex.quote(os.path.join(build_dir, "build_info.txt")),
             "cat build_info.txt",
             "",
             "# run_step <label> <command...>: run in <label>/, log to "
             "<label>.log, time to <label>.time",
             "run_step() {",
             "  local label=$1; shift",
             "  mkdir -p \"$label\"",
             "  echo \"=== $label: $*\"",
             "  local t0 t1 rc",
             "  t0=$(date +%s.%N)",
             "  (cd \"$label\" && \"$@\") > \"$label.log\" 2>&1",
             "  rc=$?",
             "  t1=$(date +%s.%N)",
             "  echo \"rc=$rc start=$t0 end=$t1\" > \"$label.time\"",
             "  grep -E 'zone-cycles/(cpu_second|omp_wsecond)' \"$label.log\""
             " || echo \"    (no zone-cycles reported, rc=$rc)\"",
             "}",
             ""]
    steps_meta = []
    for s in b["steps"]:
        prof = args.profiler if s["label"] in profiled else "none"
        cmd = step_command(machine, b, s, prof,
                           os.path.join(run_dir, s["label"]))
        lines.append("run_step %s %s" % (
            shlex.quote(s["label"]), " ".join(shlex.quote(c) for c in cmd)))
        meta = dict(s)
        meta["profiler"] = prof
        steps_meta.append(meta)
    lines.append("\necho \"End Time        : $(date)\"\n")

    script = os.path.join(run_dir, "job.sh")
    with open(script, "w") as f:
        f.write("\n".join(lines))
    meta = dict(machine=machine.name, cluster=cl.name, bench=b["name"],
                code=b["code"], build=b["build"], device=b["device"],
                nlim=b["nlim"], desc=b["desc"], profiler=args.profiler,
                created=run_dir.rsplit(os.sep, 1)[-1], steps=steps_meta)
    with open(os.path.join(run_dir, "bench.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return script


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
          "jobid", "step", "nodes", "ranks", "threads", "gpus", "units",
          "cells_per_unit", "cycles", "zcps", "zcps_per_unit", "efficiency",
          "solver_s", "s_per_cycle", "wall_s", "rc", "profiler", "commit"]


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
    return res


def read_kv(path):
    out = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if "=" in line:
                    k, v = line.rstrip("\n").split("=", 1)
                    out[k] = v
    return out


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
        jobs = sorted(glob.glob(os.path.join(run_dir, "slurm-*.out")))
        jobid = re.sub(r".*slurm-(\d+)\.out", r"\1", jobs[-1]) if jobs else ""
        info = read_kv(os.path.join(run_dir, "build_info.txt"))
        base = None
        for s in meta["steps"]:
            r = parse_step(run_dir, s)
            ranks = s["nodes"] * s["ranks_per_node"]
            gpus = ranks * s["gpus_per_rank"]
            units = gpus if meta["device"] == "gpu" else ranks * s["threads"]
            # Athena++ built with OpenMP reports a wall-clock rate too; prefer
            # it because cpu_second sums CPU time over threads.
            zcps = r.get("zc_omp", r.get("zc_cpu"))
            # Solver time: Athena++'s OpenMP wall time if present (its "cpu
            # time used" is CPU time); AthenaK reports wall time.
            solver = r.get("omp_time", r.get("cpu_time"))
            spc = solver / r["cycle"] if solver and r.get("cycle") else None
            per = zcps / units if zcps else None
            if per and base is None:
                base = per
            row = dict(cluster=meta["cluster"], machine=meta["machine"],
                       bench=meta["bench"], code=meta["code"],
                       build=meta["build"], device=meta["device"],
                       run=meta["created"], jobid=jobid, step=s["label"],
                       nodes=s["nodes"], ranks=ranks, threads=s["threads"],
                       gpus=gpus, units=units,
                       cells_per_unit=s.get("cells_per_unit") or "",
                       cycles=int(r["cycle"]) if "cycle" in r else "",
                       zcps="%.4g" % zcps if zcps else "",
                       zcps_per_unit="%.4g" % per if per else "",
                       efficiency="%.3f" % (per / base) if per and base else "",
                       solver_s="%.2f" % solver if solver else "",
                       s_per_cycle="%.4g" % spc if spc else "",
                       wall_s="%.2f" % r["wall"] if "wall" in r else "",
                       rc=r.get("rc", ""), profiler=s.get("profiler", ""),
                       commit=info.get("commit", "")[:12])
            rows.append(row)
    return rows


def print_table(rows):
    cols = ["step", "nodes", "ranks", "threads", "gpus", "cycles", "zcps",
            "zcps_per_unit", "efficiency", "s_per_cycle", "wall_s", "rc"]
    key = None
    for r in rows:
        k = (r["machine"], r["bench"], r["run"])
        if k != key:
            key = k
            unit = "GPU" if r["device"] == "gpu" else "core"
            print("\n%s  %s  run %s  job %s  (%s, per-%s rates)" % (
                r["machine"], r["bench"], r["run"], r["jobid"] or "-",
                r["commit"] or "?", unit))
            print("  " + "".join("%-14s" % c for c in cols))
        print("  " + "".join("%-14s" % r[c] for c in cols))


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------
def cmd_list(args):
    for m in machines_for(args.machine):
        cl = m.cluster
        print("%s  (cluster %s: %d cores/node, %d GPUs/node)" % (
            m.name, cl.name, cl.cores_per_node, cl.gpus_per_node))
        for b in m.benchmarks():
            ok = m.can_build(b["code"], b["build"])
            print("  %-26s %-4s %-18s %s" % (
                b["name"], b["device"], "%s-%s" % (b["code"], b["build"]),
                b["desc"] if ok else "(skipped: toolchain lacks flags)"))
            if args.verbose and ok:
                for s in b["steps"]:
                    cmd = step_command(m, b, s, "none", s["label"])
                    print("      %s: %s" % (s["label"], " ".join(cmd[2:])))
        print()


def cmd_build(args):
    failed = False
    for m in machines_for(args.machine):
        print(m.name)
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


def cmd_submit(args):
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    for m in machines_for(args.machine):
        print(m.name)
        submitted = {}
        for b in select(m, args):
            dep = None if args.no_build else ensure_build(
                m, b["code"], b["build"], args, submitted)
            if dep == BUILD_FAILED:
                print("  %-26s skipped: build %s-%s failed" % (
                    b["name"], b["code"], b["build"]))
                continue
            run_dir = os.path.join(m.cluster.run_root, m.name, b["name"], stamp)
            os.makedirs(run_dir, exist_ok=True)
            script = write_job(m, b, args, run_dir)
            jobid = sbatch(script, [dep] if dep else None, args.dry_run)
            print("  %-26s job %-10s %s" % (b["name"], jobid, run_dir))


def cmd_collect(args):
    if args.machine:
        run_roots = {Machine(n).cluster.run_root for n in args.machine}
    else:
        run_roots = {os.path.join(REPO, "runs")}
        for path in glob.glob(os.path.join(MACHINES, "*.cluster")):
            name = os.path.basename(path)[:-len(".cluster")]
            if name != "TEMPLATE":
                run_roots.add(Cluster(name).run_root)
    if args.run_root:
        run_roots = {expand(args.run_root)}
    rows = []
    for root in sorted(run_roots):
        rows += collect_rows(root, args.cluster)
    if args.machine:
        names = {Machine(n).name for n in args.machine}
        rows = [r for r in rows if r["machine"] in names]
    if not rows:
        sys.exit("No results found under %s" % ", ".join(sorted(run_roots)))
    print_table(rows)
    os.makedirs(os.path.join(REPO, "results"), exist_ok=True)
    for cluster in sorted({r["cluster"] for r in rows}):
        out = args.output or os.path.join(REPO, "results", cluster + ".csv")
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(r for r in rows if r["cluster"] == cluster)
        print("\nWrote %s" % out)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command")
    sub.required = True

    def add_selection(sp):
        sp.add_argument("machine", nargs="*",
                        help="machine env names or paths (default: all in "
                             "machines/)")
        sp.add_argument("--bench", action="append",
                        help="benchmark name glob, repeatable "
                             "(e.g. 'athenak-gpu-*')")
        sp.add_argument("--device", choices=["cpu", "gpu"])
        sp.add_argument("--dry-run", action="store_true",
                        help="write scripts but do not call sbatch/build")

    sp = sub.add_parser("list", help="show machines and benchmarks")
    sp.add_argument("machine", nargs="*")
    sp.add_argument("-v", "--verbose", action="store_true",
                    help="also print every step's command line")
    sp.set_defaults(func=cmd_list)

    def add_build_mode(sp):
        sp.add_argument("--build-mode", choices=["login", "job"],
                        help="build in this shell (login, the default) or as "
                             "Slurm jobs (job); overrides build_mode in the "
                             ".cluster file")

    sp = sub.add_parser("build", help="build executables")
    add_selection(sp)
    add_build_mode(sp)
    sp.add_argument("--rebuild", action="store_true",
                    help="rebuild even if a build exists")
    sp.set_defaults(func=cmd_build)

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
    sp.set_defaults(func=cmd_submit)

    sp = sub.add_parser("collect", help="parse run logs into results/<cluster>.csv")
    sp.add_argument("machine", nargs="*",
                    help="restrict to these machines (also locates run_root)")
    sp.add_argument("--cluster")
    sp.add_argument("--run-root", help="directory holding the runs")
    sp.add_argument("-o", "--output", help="CSV path (default "
                                           "results/<cluster>.csv)")
    sp.set_defaults(func=cmd_collect)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
