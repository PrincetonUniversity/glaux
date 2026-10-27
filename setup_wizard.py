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
        self.hostname = hostname
        self.interactive = (sys.stdin.isatty() if interactive is None
                            else interactive)
        self.editor = None          # argv, once chosen
        self.machines = []          # env files set up in this session

    # Questions: without a terminal (only allowed with --dry-run) every
    # answer is the default.
    def ask(self, prompt, default=None):
        if not self.interactive:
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
    have = [m for m in ctx.machines if os.path.exists(
        os.path.join(bench.MACHINES, m + ".env"))]
    if not have:
        ui.info("Nothing to check yet%s." % (
            " (dry run: no files written)" if ctx.dry_run else ""))
        return
    bench.cmd_list(argparse.Namespace(machine=have, verbose=False))


# Princeton Research Computing clusters.
PRC_CLUSTERS = ("stellarai", "stellar", "della", "tiger", "adroit", "citadel")


def guess_account(ctx):
    return ""


def main(args):
    ctx = Context(args)
    if not ctx.interactive and not ctx.dry_run:
        sys.exit("setup asks questions, so it needs a terminal.  Without one,"
                 " follow the quick start in README.md, or try --dry-run.")
    step_submodules(ctx)
    cluster = ctx.cluster or ctx.ask("Cluster name")
    step_user_ini(ctx, cluster)
    step_check(ctx, cluster)
