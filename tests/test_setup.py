"""Checks for setup_wizard.py that need no cluster.

    python3 -m unittest discover tests
"""

import io
import os
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import bench            # noqa: E402
import setup_wizard as sw   # noqa: E402
import ui               # noqa: E402


def fake_which(*names):
    """A `which` that finds exactly these programs, in /usr/bin."""
    return lambda name: "/usr/bin/" + name if name in names else None


def quiet():
    """Silence stdout and stderr."""
    return mock.patch.multiple("sys", stdout=io.StringIO(),
                               stderr=io.StringIO())


class TestEditors(unittest.TestCase):

    def labels(self, env, *names):
        return [label for label, _ in sw.editor_choices(env,
                                                        fake_which(*names))]

    def test_order_and_fallbacks(self):
        self.assertEqual(
            self.labels({}, "vi", "nvim", "pico", "code", "emacs"),
            ["vi (no vim)", "neovim", "pico (no nano)", "VS Code", "emacs",
             sw.OTHER])
        self.assertEqual(self.labels({}, "vim", "vi", "nano"),
                         ["vim", "nano", sw.OTHER])

    def test_editor_variable_comes_first_once(self):
        self.assertEqual(self.labels({"EDITOR": "nano -w"}, "vim", "nano"),
                         ["nano -w ($EDITOR)", "vim", sw.OTHER])
        self.assertEqual(self.labels({"EDITOR": "nosuch"}, "vim"),
                         ["vim", sw.OTHER])

    def test_code_waits(self):
        choices = dict(sw.editor_choices({"EDITOR": "code"},
                                         fake_which("code")))
        self.assertEqual(choices["code --wait ($EDITOR)"], ["code", "--wait"])

    def test_emacs_users_are_offered_vim(self):
        ctx = sw.Context(types.SimpleNamespace(), env={},
                         which=fake_which("vim", "emacs"), interactive=True)
        with mock.patch.object(ui, "_input", side_effect=["2", "y"]), \
                quiet():
            self.assertEqual(ctx.pick_editor(), ["vim"])
        with mock.patch.object(ui, "_input", side_effect=["2", ""]), \
                quiet():
            self.assertEqual(ctx.pick_editor(), ["emacs"])

    def test_other_editor_must_exist(self):
        ctx = sw.Context(types.SimpleNamespace(), env={},
                         which=fake_which("ed"), interactive=True)
        with mock.patch.object(ui, "_input",
                               side_effect=["1", "nosuch", "1", "ed -p:"]), \
                quiet():
            self.assertEqual(ctx.pick_editor(), ["ed", "-p:"])


class TestUserIni(unittest.TestCase):

    def example(self):
        with open(os.path.join(REPO, "user.ini.example")) as f:
            return f.read()

    def test_fills_in_account_and_mail(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "user.ini")
            with open(path, "w") as f:
                f.write(sw.user_ini_text(self.example(), "tiger", "grp",
                                         "me@princeton.edu"))
            cfg = bench.read_ini(path)
            self.assertEqual(cfg["tiger slurm"]["account"], "grp")
            self.assertEqual(cfg["slurm"]["mail_user"], "me@princeton.edu")
            self.assertEqual(sw.user_ini_problems(path), [])

    def test_blank_answers_leave_settings_commented_out(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "user.ini")
            with open(path, "w") as f:
                f.write(sw.user_ini_text(self.example(), "tiger"))
            cfg = bench.read_ini(path)
            self.assertFalse(cfg.has_section("tiger slurm"))
            self.assertFalse(cfg.has_option("slurm", "mail_user"))
            self.assertEqual(sw.user_ini_problems(path), [])

    def test_problems(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "user.ini")
            with open(path, "w") as f:
                f.write("[slurm]\nmail_user = you@example.edu\n"
                        "[c slurm]\naccount = <slurm-account>\n")
            self.assertEqual(len(sw.user_ini_problems(path)), 2)
            with open(path, "w") as f:
                f.write("no section\n")
            self.assertIn("does not parse", sw.user_ini_problems(path)[0])


class SetupCase(unittest.TestCase):
    """A scratch copy of machines/ and user.ini paths in a tempdir, with
    bench patched to use them."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.machines = os.path.join(self.dir, "machines")
        shutil.copytree(os.path.join(REPO, "machines"), self.machines)
        self.configs = (os.path.join(self.dir, "repo", "user.ini"),
                        os.path.join(self.dir, "home", "user.ini"))
        for target, value in ((bench, {"MACHINES": self.machines,
                                       "USER_CONFIGS": self.configs}),):
            p = mock.patch.multiple(target, **value)
            p.start()
            self.addCleanup(p.stop)

    def context(self, answers, dry_run=False, cluster="tiger", env=None,
                which=None, run=None, hostname="tiger3", module_avail=None):
        args = types.SimpleNamespace(dry_run=dry_run, cluster=cluster,
                                     module_avail=module_avail)
        ctx = sw.Context(args, env={"USER": "me"} if env is None else env,
                         which=which or fake_which("vim"),
                         run=run or (lambda argv, timeout=60: (127, "")),
                         hostname=hostname, interactive=True)
        p = mock.patch.object(ui, "_input",
                              side_effect=list(answers) + [EOFError])
        p.start()
        self.addCleanup(p.stop)
        return ctx


class TestUserIniStep(SetupCase):

    def test_creates_user_ini_in_home_by_default(self):
        # location: default; account; mail: default; don't open an editor
        ctx = self.context(["", "grp", "", "n"])
        with quiet():
            sw.step_user_ini(ctx, "tiger")
        cfg = bench.read_ini(self.configs[1])
        self.assertEqual(cfg["tiger slurm"]["account"], "grp")
        self.assertEqual(cfg["slurm"]["mail_user"], "me@princeton.edu")
        self.assertFalse(os.path.exists(self.configs[0]))

    def test_existing_user_ini_is_kept(self):
        os.makedirs(os.path.dirname(self.configs[0]))
        with open(self.configs[0], "w") as f:
            f.write("[slurm]\naccount = mine\n")
        ctx = self.context([""])
        with quiet():
            sw.step_user_ini(ctx, "tiger")
        with open(self.configs[0]) as f:
            self.assertEqual(f.read(), "[slurm]\naccount = mine\n")

    def test_dry_run_writes_nothing(self):
        ctx = self.context(["", "grp", "", "y"], dry_run=True)
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            sw.step_user_ini(ctx, "tiger")
        self.assertIn("[dry-run] would write", out.getvalue())
        self.assertFalse(os.path.exists(os.path.dirname(self.configs[1])))

    def test_editor_reopens_while_there_are_problems(self):
        ctx = self.context(["", "", "", "y", "1", "y"])
        calls = []

        def editor(argv):
            calls.append(argv)
            if len(calls) == 2:     # second edit fixes the file
                with open(argv[-1]) as f:
                    text = f.read().replace("<todo>", "fixed")
                with open(argv[-1], "w") as f:
                    f.write(text)
            else:
                with open(argv[-1], "a") as f:
                    f.write("\n[x]\nk = <todo>\n")
            return 0

        with mock.patch.object(sw.subprocess, "call", side_effect=editor), \
                quiet():
            sw.step_user_ini(ctx, "tiger")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0], "vim")


if __name__ == "__main__":
    unittest.main()
