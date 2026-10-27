"""Guided setup: `./bench.py setup` (aliases `auto`, `hand-hold`).

Walks through the README's quick start: your user.ini, the cluster file
and a toolchain file, then a check of what will run.  Each step is skipped
when its file exists, so running it again shows where you are.

The functions at the top are pure (tested in tests/test_setup.py); the
interactive steps below take a Context, which holds everything that
touches the outside world (environment, `which`, subprocesses, answers).
"""

import argparse
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys

import bench
import ui


# --------------------------------------------------------------------------
# Editors
# --------------------------------------------------------------------------
# (label, candidates): the first candidate found on PATH is offered.
EDITORS = [("vim", ["vim", "vi"]), ("neovim", ["nvim"]),
           ("nano", ["nano", "pico"]), ("VS Code", ["code"]),
           ("emacs", ["emacs"])]
OTHER = "other (type a command)"


def editor_argv(command, which):
    """The argv for an editor command line, or None if its program isn't
    found.  VS Code returns at once unless told to --wait."""
    argv = shlex.split(command)
    if not argv or not which(argv[0]):
        return None
    if os.path.basename(argv[0]) == "code" and "--wait" not in argv \
            and "-w" not in argv:
        argv.append("--wait")
    return argv


def editor_choices(env, which):
    """[(label, argv)] of the editors found, $VISUAL and $EDITOR first, then
    vim (or vi), neovim, nano (or pico), VS Code and emacs; the same
    program is offered once.  Ends with (OTHER, None)."""
    out, seen = [], set()

    def add(label, argv):
        path = os.path.realpath(which(argv[0]))
        if path not in seen:
            seen.add(path)
            out.append((label, argv))

    for var in ("VISUAL", "EDITOR"):
        argv = editor_argv(env.get(var, ""), which)
        if argv:
            add("%s ($%s)" % (" ".join(argv), var), argv)
    for label, names in EDITORS:
        for name in names:
            argv = editor_argv(name, which)
            if argv:
                add(label if name == names[0] else "%s (no %s)"
                    % (name, names[0]), argv)
                break
    out.append((OTHER, None))
    return out


def is_emacs(argv):
    return "emacs" in os.path.basename(argv[0])


# --------------------------------------------------------------------------
# user.ini
# --------------------------------------------------------------------------
PLACEHOLDERS = ("<", "you@example.edu")


def user_ini_text(example, cluster, account="", mail_user=""):
    """user.ini.example with the [della ...] sections renamed to `cluster`,
    and account and mail_user filled in (or commented out if empty)."""
    text = example.replace("[della ", "[%s " % cluster)
    if account:
        text = text.replace("# [%s slurm]" % cluster, "[%s slurm]" % cluster)
        text = re.sub(r"(?m)^# account( *)= .*$",
                      lambda m: "account%s= %s" % (m.group(1), account), text)
    text = re.sub(r"(?m)^mail_user = .*$",
                  "mail_user = %s" % mail_user if mail_user
                  else "# mail_user = you@example.edu", text)
    return text


def user_ini_problems(path):
    """What is wrong with a user.ini: parse errors and placeholders."""
    try:
        cfg = bench.read_ini(path)
    except Exception as e:         # configparser has many error classes
        return ["%s does not parse: %s" % (path, e)]
    out = []
    for sec in cfg.sections():
        for key, value in cfg[sec].items():
            if any(p in value for p in PLACEHOLDERS):
                out.append("[%s] %s = %s is still a placeholder"
                           % (sec, key, value))
    return out


# --------------------------------------------------------------------------
# Clusters
# --------------------------------------------------------------------------
# Princeton Research Computing clusters, as (name, pattern) tried in order
# on each dot-separated label of a Slurm cluster name or hostname.  Login
# nodes carry suffixes (della-gpu, tiger3, adroit5), hence prefixes.
# stellarai comes before stellar, and is also called sai.
CLUSTER_PATTERNS = [
    ("stellarai", r"stellar[-_]?ai|^sai(\d|[-_]|$)"),
    ("stellar", r"^stellar"),
    ("della", r"^della"),
    ("tiger", r"^tiger"),
    ("adroit", r"^adroit"),
    ("citadel", r"^citadel"),
]
PRC_CLUSTERS = tuple(name for name, _ in CLUSTER_PATTERNS)
ALIASES = {"stellar-ai": "stellarai", "sai": "stellarai"}
CLUSTER_NAME = re.compile(r"^[a-z0-9][a-z0-9.-]*$")
SLURM_CONFS = ("/etc/slurm/slurm.conf", "/run/slurm/conf/slurm.conf")


def match_cluster(text):
    """The known cluster that a name or hostname points to, or None."""
    for label in text.lower().split("."):
        for name, pattern in CLUSTER_PATTERNS:
            if re.search(pattern, label):
                return name
    return None


def canonical(name):
    """A cluster name as machines/ uses it: lower case, no '_', aliases
    resolved."""
    name = name.strip().lower().replace("_", "-")
    return ALIASES.get(name, name)


def slurm_cluster_name(text):
    """ClusterName from slurm.conf or `scontrol show config` output."""
    m = re.search(r"(?mi)^\s*ClusterName\s*=\s*(\S+)", text)
    return m.group(1) if m else None


def infer_cluster(env, hostname, slurm_texts=()):
    """(best guess or None, where it came from).  Slurm's own name wins:
    SLURM_CLUSTER_NAME (set inside jobs), then ClusterName from each
    (source, text) in `slurm_texts`, then the hostname."""
    sources = [("$SLURM_CLUSTER_NAME", env.get("SLURM_CLUSTER_NAME"))]
    sources += [(src, slurm_cluster_name(text)) for src, text in slurm_texts]
    for src, name in sources:
        if name:
            return (match_cluster(name) or canonical(name),
                    "Slurm cluster name %r from %s" % (name, src))
    name = match_cluster(hostname or "")
    if name:
        return name, "hostname %s" % hostname
    return None, "hostname %s matches no known cluster" % hostname


def parse_accounts(text):
    """Slurm accounts from `sacctmgr -nP show assoc ... format=account`,
    most associations first."""
    counts = {}
    for line in text.splitlines():
        acct = line.strip().strip("|")
        if acct:
            counts[acct] = counts.get(acct, 0) + 1
    return sorted(counts, key=lambda a: -counts[a])


def most_common(items):
    counts = {}
    for x in items:
        counts[x] = counts.get(x, 0) + 1
    return max(counts, key=lambda x: counts[x]) if counts else None


def cluster_values(nodes):
    """Settings for a .cluster file from bench.sinfo_nodes(): the most
    common CPU-node and GPU-node shapes, and the partition holding most GPU
    nodes unless that is the default one.  {(section, key): value}, plus
    the GPU type under ("gpu", "type")."""
    cpu = [n for n in nodes.values() if not n[1]] or list(nodes.values())
    gpu = [n for n in nodes.values() if n[1]]
    out = {("cpu", "cores_per_node"): most_common(n[0] for n in cpu),
           ("gpu", "gpus_per_node"): 0}
    if gpu:
        cores, gpus, kind = most_common(n[:3] for n in gpu)
        part = most_common(p for n in gpu for p in n[3])
        out.update({("gpu", "gpus_per_node"): gpus,
                    ("gpu", "cores_per_node"): cores,
                    ("gpu", "type"): kind,
                    ("slurm", "gpu_partition"):
                        "" if not part or part.endswith("*") else part})
    return out


def set_ini_values(text, values):
    """Replace `key = value` lines of an INI text, keeping comments and
    layout.  `values` is {(section, key): value}; other keys are ignored."""
    out, section = [], None
    for line in text.splitlines(True):
        m = re.match(r"\[([^]]+)\]", line)
        if m:
            section = m.group(1)
        m = re.match(r"(\s*(\w+)\s*=)( *)([^#\n]*?)( *#.*)?(\n?)$", line)
        if m and (section, m.group(2)) in values:
            value = str(values[(section, m.group(2))])
            gap = m.group(3) or (" " if value else "")
            comment = m.group(5) or ""
            if comment:         # keep the comment where it was if possible
                width = len(m.group(4)) + len(comment) - len(comment.lstrip())
                value += " " * max(1, width - len(value))
            line = m.group(1) + gap + value + comment.lstrip() + m.group(6)
        out.append(line)
    return "".join(out)


def cluster_file_text(template, cluster, values):
    """TEMPLATE.cluster filled in for `cluster` (from sinfo if `values`)."""
    text = template.replace(
        "# Copy to machines/<cluster>.cluster and fill in.",
        "# Written by `bench.py setup`%s; check with\n"
        "# `./bench.py probe %s`." % (" from sinfo" if values else
                                      " (fill in cores and GPUs)", cluster))
    return set_ini_values(text, values)


def cluster_problems(path):
    """What is wrong with a .cluster file."""
    try:
        cfg = bench.read_ini(path)
        cores = cfg.getint("cpu", "cores_per_node")
        cfg.getint("gpu", "gpus_per_node", fallback=0)
    except Exception as e:         # configparser has many error classes
        return ["%s: %s" % (path, e)]
    return [] if cores > 0 else ["%s: cores_per_node must be > 0" % path]


# --------------------------------------------------------------------------
# Interactive steps
# --------------------------------------------------------------------------
def run_cmd(argv, timeout=60):
    """(returncode, stdout + stderr) of a command; (127, message) if it
    can't run or times out."""
    try:
        p = subprocess.Popen(argv, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT,
                             universal_newlines=True)
    except OSError as e:
        return 127, str(e)
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        p.communicate()
        return 124, "timed out after %d s" % timeout
    return p.returncode, out


class Context:
    """Everything the steps need from outside: options, environment,
    `which`, a command runner and a hostname.  Tests replace them."""

    def __init__(self, args, env=None, which=shutil.which, run=run_cmd,
                 hostname=None, interactive=None):
        self.dry_run = getattr(args, "dry_run", False)
        self.cluster = getattr(args, "cluster", None)
        self.module_avail = getattr(args, "module_avail", None)
        self.env = os.environ if env is None else env
        self.which = which
        self.run = run
        self.hostname = socket.gethostname() if hostname is None else hostname
        self.slurm_confs = [p for p in (self.env.get("SLURM_CONF"),)
                            + SLURM_CONFS if p]
        self.nodes = None           # bench.sinfo_nodes(), once read
        self.interactive = (sys.stdin.isatty() if interactive is None
                            else interactive)
        self.editor = None          # argv, once chosen
        self.machines = []          # env files set up in this session

    # Questions: without a terminal (only allowed with --dry-run) every
    # answer is the default.
    def ask(self, prompt, default=None):
        if not self.interactive:
            if default is None:
                sys.exit("%s: no default without a terminal" % prompt)
            ui.info("%s: %s" % (prompt, default))
            return default
        return ui.ask(prompt, default)

    def confirm(self, prompt, default=False):
        if not self.interactive:
            ui.info("%s: %s" % (prompt, "yes" if default else "no"))
            return default
        return ui.confirm(prompt, default)

    def choose(self, prompt, options, default=0):
        if not self.interactive:
            o = options[default]
            ui.info("%s: %s" % (prompt, o[0] if isinstance(o, tuple) else o))
            return o[1] if isinstance(o, tuple) else o
        return ui.choose(prompt, options, default)

    # Files
    def write(self, path, text):
        """Write a new file (never overwrites; callers check first)."""
        if self.dry_run:
            ui.info("[dry-run] would write %s:" % path)
            ui.info("".join("    | " + line
                            for line in text.splitlines(True)))
            return
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(path, "x") as f:
            f.write(text)
        ui.info("Wrote %s" % path)

    def pick_editor(self):
        choices = editor_choices(self.env, self.which)
        while True:
            argv = self.choose("Which editor?", choices)
            if argv is None:
                argv = editor_argv(self.ask("Editor command"), self.which)
                if argv is None:
                    ui.warn("not found on PATH")
                    continue
            vim = editor_argv("vim", self.which) or editor_argv("vi",
                                                                self.which)
            if is_emacs(argv) and vim and \
                    self.confirm("Would you rather try vim?", False):
                argv = vim
            return argv

    def edit(self, path, check=None):
        """Open `path` in the editor (chosen once per session), then offer
        to reopen it while `check(path)` reports problems."""
        if not self.confirm("Open %s in an editor?" % path, True):
            return
        if self.dry_run:
            ui.info("[dry-run] would open %s in an editor" % path)
            return
        if self.editor is None:
            self.editor = self.pick_editor()
        while True:
            rc = subprocess.call(self.editor + [path])
            if rc:
                ui.warn("%s exited with %d" % (self.editor[0], rc))
            problems = check(path) if check else []
            for p in problems:
                ui.warn(p)
            if not problems or not self.confirm("Edit it again?", True):
                return


def step_submodules(ctx):
    ui.heading("Codes (git submodules)")
    missing = [p for p in ("codes/athena/configure.py",
                           "codes/athenak/CMakeLists.txt",
                           "codes/athenak/kokkos/CMakeLists.txt")
               if not os.path.exists(os.path.join(bench.REPO, p))]
    if not missing:
        ui.info("Athena++ and AthenaK are checked out.")
        return
    ui.info("Missing: %s" % ", ".join(missing))
    cmd = ["git", "-C", bench.REPO, "submodule", "update", "--init",
           "--recursive"]
    if not ctx.confirm("Run `%s`?" % " ".join(cmd[3:]), True):
        return
    if ctx.dry_run:
        ui.info("[dry-run] would run %s" % " ".join(cmd))
    elif subprocess.call(cmd):
        ui.warn("git submodule update failed; run it yourself")


def slurm_texts(ctx):
    """[(source, text)] for infer_cluster: slurm.conf files, else
    `scontrol show config`."""
    out = []
    for path in ctx.slurm_confs:
        try:
            with open(path, errors="replace") as f:
                out.append((path, f.read()))
        except OSError:
            pass
    if not out and ctx.which("scontrol"):
        rc, text = ctx.run(["scontrol", "show", "config"])
        if rc == 0:
            out.append(("scontrol show config", text))
    return out


def choose_cluster(ctx):
    """The cluster's name: --cluster, or a confirmed or corrected guess."""
    ui.heading("Cluster")
    if ctx.cluster:
        name = canonical(ctx.cluster)
        ui.info("Cluster %s (from --cluster)" % name)
    else:
        guess, why = infer_cluster(ctx.env, ctx.hostname, slurm_texts(ctx))
        ui.info("Best guess: %s (%s)" % (guess or "none", why))
        ui.info("Clusters with a machines/ file: %s"
                % (", ".join(bench.known_clusters()) or "none"))
        name = None
        if not guess and not ctx.interactive:
            sys.exit("Cannot guess the cluster: pass --cluster")
    while not name or not CLUSTER_NAME.match(name):
        if name:
            ui.warn("use lower-case letters, digits, '.' and '-' only")
        name = canonical(ctx.ask("Cluster name (Enter for the guess)", guess)
                         or "")
    return name


def guess_account(ctx):
    """Your Slurm account with the most associations, or ""."""
    user = ctx.env.get("USER")
    if not user or not ctx.which("sacctmgr"):
        return ""
    rc, out = ctx.run(["sacctmgr", "-nP", "show", "assoc", "user=%s" % user,
                       "format=account"])
    accounts = parse_accounts(out) if rc == 0 else []
    if len(accounts) > 1:
        ui.info("Your Slurm accounts: %s" % ", ".join(accounts))
    return accounts[0] if accounts else ""


def read_nodes(ctx):
    """bench.sinfo_nodes() for the whole cluster ({} without Slurm)."""
    if ctx.nodes is None:
        ctx.nodes = {}
        if ctx.which("sinfo"):
            rc, out = ctx.run(bench.sinfo_cmd())
            if rc == 0:
                ctx.nodes = bench.sinfo_nodes(out)
            else:
                ui.warn("sinfo failed: %s" % out.strip())
    return ctx.nodes


def step_cluster_file(ctx, cluster):
    """Make machines/<cluster>.cluster if needed.  Returns its GPU facts,
    {"gpus": per node, "type": e.g. "h100"}."""
    ui.heading("Cluster file")
    path = os.path.join(bench.MACHINES, cluster + ".cluster")
    nodes = read_nodes(ctx)
    values = cluster_values(nodes) if nodes else {}
    gpu_type = values.pop(("gpu", "type"), "")
    if os.path.exists(path):
        cfg = bench.read_ini(path)
        gpus = cfg.getint("gpu", "gpus_per_node", fallback=0)
        ui.info("%s exists: %s cores/node, %d GPUs/node" % (
            os.path.relpath(path, bench.REPO),
            cfg.get("cpu", "cores_per_node", fallback="?"), gpus))
        return {"gpus": gpus, "type": gpu_type}
    if nodes:
        ui.info("From sinfo (%d nodes): %d cores per CPU node; %s" % (
            len(nodes), values[("cpu", "cores_per_node")],
            "%d x %s GPUs and %d cores per GPU node, partition %s" % (
                values[("gpu", "gpus_per_node")], gpu_type or "?",
                values[("gpu", "cores_per_node")],
                values[("slurm", "gpu_partition")] or "(default)")
            if values[("gpu", "gpus_per_node")] else "no GPU nodes"))
    else:
        ui.info("No sinfo here, so fill in cores and GPUs per node by hand.")
    with open(os.path.join(bench.MACHINES, "TEMPLATE.cluster")) as f:
        template = f.read()
    ctx.write(path, cluster_file_text(template, cluster, values))
    ctx.edit(path, cluster_problems)
    if ctx.dry_run or not os.path.exists(path):
        gpus = values.get(("gpu", "gpus_per_node"), 0)
    else:
        gpus = bench.read_ini(path).getint("gpu", "gpus_per_node",
                                           fallback=0)
    return {"gpus": gpus, "type": gpu_type}


def step_user_ini(ctx, cluster):
    ui.heading("Your settings (user.ini)")
    path = bench.user_config()
    if path:
        ui.info("Using %s" % path)
        for p in user_ini_problems(path):
            ui.warn(p)
        if ctx.confirm("Edit it?", False):
            ctx.edit(path, user_ini_problems)
        return
    home, repo = [os.path.expanduser(p) for p in reversed(bench.USER_CONFIGS)]
    path = ctx.choose("Where should your user.ini go?", [
        ("%s (survives a fresh clone)" % home, home),
        ("%s (this clone only, git-ignored)" % repo, repo)])
    account = ctx.ask("Slurm account (blank: your default)",
                      guess_account(ctx))
    user = ctx.env.get("USER", "")
    mail = ctx.ask("Email for failed-job mail (blank: none)",
                   "%s@princeton.edu" % user
                   if user and cluster in PRC_CLUSTERS else "")
    with open(os.path.join(bench.REPO, "user.ini.example")) as f:
        example = f.read()
    ctx.write(path, user_ini_text(example, cluster, account, mail))
    if not ctx.dry_run:
        ctx.edit(path, user_ini_problems)


def step_check(ctx, cluster):
    ui.heading("Check")
    if os.path.exists(os.path.join(bench.MACHINES, cluster + ".cluster")) \
            and ctx.which("sinfo"):
        bench.cmd_probe(argparse.Namespace(cluster=[cluster]))
    have = [m for m in ctx.machines if os.path.exists(
        os.path.join(bench.MACHINES, m + ".env"))]
    if not have:
        ui.info("Nothing to check yet%s." % (
            " (dry run: no files written)" if ctx.dry_run else ""))
        return
    bench.cmd_list(argparse.Namespace(machine=have, verbose=False))


def main(args):
    ctx = Context(args)
    if not ctx.interactive and not ctx.dry_run:
        sys.exit("setup asks questions, so it needs a terminal.  Without one,"
                 " follow the quick start in README.md, or try --dry-run.")
    step_submodules(ctx)
    cluster = choose_cluster(ctx)
    step_user_ini(ctx, cluster)
    step_cluster_file(ctx, cluster)
    step_check(ctx, cluster)
