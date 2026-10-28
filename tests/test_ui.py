"""Checks for ui.py (plain output and prompts) and repo-wide code rules.

    python3 -m unittest discover tests
    GLAUX_PLAIN=1 python3 -m unittest discover tests
"""

import ast
import glob
import importlib.util
import io
import os
import re
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
# The tests capture output and expect it plain; FORCE_COLOR in the
# caller's environment would turn it pretty.
os.environ.pop("FORCE_COLOR", None)

import bench    # noqa: E402
import ui       # noqa: E402

PY_FILES = sorted(glob.glob(os.path.join(REPO, "*.py")) +
                  glob.glob(os.path.join(REPO, "scripts", "*.py")) +
                  glob.glob(os.path.join(REPO, "tests", "*.py")))


class TTYStringIO(io.StringIO):
    """Captured output that claims to be a terminal."""

    def isatty(self):
        return True


def scripted(*answers):
    """Patch ui's input() to return `answers` in turn, then raise EOFError."""
    return mock.patch.object(ui, "_input",
                             side_effect=list(answers) + [EOFError])


def run(func, *args, **kwargs):
    """(result, stdout) of a call."""
    out = io.StringIO()
    with mock.patch("sys.stdout", out):
        result = func(*args, **kwargs)
    return result, out.getvalue()


class TestPlainOutput(unittest.TestCase):

    def test_table(self):
        _, out = run(ui.table, ["a", "bb"], [[1, "x"], ["long", ""]],
                     title="T")
        self.assertEqual(out, "T\n  a             bb            \n"
                              "  1             x             \n"
                              "  long                        \n")

    def test_plain_when_asked_or_not_a_terminal(self):
        with mock.patch.dict(os.environ, {"GLAUX_PLAIN": "1"}):
            self.assertTrue(ui.plain())
        with mock.patch("sys.stdout", io.StringIO()):
            self.assertTrue(ui.plain())

    def test_collect_table_format(self):
        r = dict.fromkeys(["step", "nodes", "ranks", "threads", "gpus",
                           "cycles", "zcps", "zcps_per_rank", "efficiency",
                           "s_per_cycle", "wall_s", "node_rss_gb", "rc"], "")
        r.update(machine="m_t", job="b", bench="b", run="r1", jobid="7",
                 commit="abc", device="cpu", step="n001", rc=0)
        with mock.patch.object(ui, "plain", return_value=True):
            _, out = run(bench.print_table, [r, dict(r, step="n002")])
        lines = out.split("\n")
        self.assertEqual(lines[0], "")
        self.assertEqual(lines[1], "m_t  b  run r1  job 7  (abc, per-rank rates)")
        self.assertTrue(lines[2].startswith("  step          nodes         "))
        # The %-14s columns bench.py has always printed.
        self.assertEqual(lines[3], "  " + "".join(
            "%-14s" % v for v in ["n001"] + [""] * 11 + [0]))
        self.assertTrue(lines[4].startswith("  n002 "))


class TestPrompts(unittest.TestCase):

    def test_ask_default_and_answer(self):
        with scripted("", "x"):
            self.assertEqual(run(ui.ask, "Name", "d")[0], "d")
            self.assertEqual(run(ui.ask, "Name", "d")[0], "x")

    def test_ask_without_default_insists(self):
        with scripted("", "", "y"):
            self.assertEqual(run(ui.ask, "Name")[0], "y")

    def test_end_of_input_exits(self):
        with scripted():
            with self.assertRaises(SystemExit):
                run(ui.ask, "Name")

    def test_confirm(self):
        with scripted("", "maybe", "y", "no"):
            self.assertTrue(run(ui.confirm, "Go?", True)[0])
            self.assertTrue(run(ui.confirm, "Go?")[0])
            self.assertFalse(run(ui.confirm, "Go?", True)[0])

    def test_choose_by_number_label_or_default(self):
        opts = [("vim", ["vim"]), ("nano", ["nano"]), "other"]
        with scripted("2", "", "other", "9", "1"):
            self.assertEqual(run(ui.choose, "Editor", opts)[0], ["nano"])
            self.assertEqual(run(ui.choose, "Editor", opts, 2)[0], "other")
            self.assertEqual(run(ui.choose, "Editor", opts)[0], "other")
            value, out = run(ui.choose, "Editor", opts)
            self.assertEqual(value, ["vim"])
            self.assertIn("from 1 to 3", out)


class TestWithoutExtras(unittest.TestCase):
    """The fallback even on a terminal, as on a 3.6 login node."""

    def test_terminal_without_extras_is_plain(self):
        with mock.patch.object(ui, "_rich", None), \
                mock.patch.object(ui, "_questionary", None), \
                mock.patch.object(ui, "plain", return_value=False), \
                mock.patch.object(ui, "_input", side_effect=["2"]):
            self.assertFalse(ui.fancy())
            _, out = run(ui.table, ["a"], [["x"]], title="T")
            self.assertEqual(out, "T\n  a             \n  x             \n")
            self.assertEqual(ui.status("PASS    "), "PASS    ")
            self.assertEqual(run(ui.choose, "Pick", ["p", "q"])[0], "q")


@unittest.skipIf(ui._rich is None, "rich is not installed")
class TestRich(unittest.TestCase):

    def setUp(self):
        import rich.console
        self.out = io.StringIO()
        for p in (mock.patch.object(ui, "plain", return_value=False),
                  mock.patch.object(ui, "_console", lambda stderr=False:
                                    rich.console.Console(
                                        file=self.out, width=200,
                                        highlight=False, soft_wrap=True,
                                        color_system=None))):
            p.start()
            self.addCleanup(p.stop)

    def test_table_and_markup_survive(self):
        ui.table(["step", "zcps"], [["n001", "1e+07"], ["[della slurm]", ""]],
                 title="\nm  b  run r1")
        text = self.out.getvalue()
        for word in ("m  b  run r1", "step", "zcps", "n001", "1e+07",
                     "[della slurm]"):
            self.assertIn(word, text)

    def test_messages(self):
        ui.heading("Cluster [x]")
        ui.info("[dry-run] would write f")
        text = self.out.getvalue()
        self.assertIn("Cluster [x]", text)
        self.assertIn("[dry-run] would write f", text)

    def test_status_keeps_the_word(self):
        self.assertIn("PASS", ui.status("PASS    "))
        self.assertEqual(ui.status("weird"), "weird")


@unittest.skipIf(ui._questionary is None, "questionary is not installed")
class TestQuestionary(unittest.TestCase):

    def test_choose_returns_the_value_of_the_picked_label(self):
        select = mock.Mock()
        select.return_value.ask.return_value = 1
        with mock.patch.object(ui, "plain", return_value=False), \
                mock.patch.object(ui._questionary, "select", select), \
                mock.patch("sys.stdin") as stdin, \
                mock.patch("sys.stdout", TTYStringIO()):
            stdin.isatty.return_value = True
            value = ui.choose("Editor", [("vim", ["vim"]),
                                         ("nano", ["nano"])], default=1)
        self.assertEqual(value, ["nano"])
        self.assertEqual(select.call_args[1]["default"].value, 1)


class TestBrokenExtras(unittest.TestCase):

    def test_broken_installs_count_as_missing(self):
        # A rich that doesn't parse (e.g. built for a newer Python) and a
        # questionary that raises on import.
        names = [n for n in sys.modules
                 if n.split(".")[0] in ("rich", "questionary",
                                        "prompt_toolkit")]
        saved = {n: sys.modules.pop(n) for n in names}
        with tempfile.TemporaryDirectory() as d:
            os.mkdir(os.path.join(d, "rich"))
            with open(os.path.join(d, "rich", "__init__.py"), "w") as f:
                f.write("def (:\n")
            with open(os.path.join(d, "questionary.py"), "w") as f:
                f.write("raise RuntimeError('broken install')\n")
            sys.path.insert(0, d)
            try:
                spec = importlib.util.spec_from_file_location(
                    "ui_broken", os.path.join(REPO, "ui.py"))
                broken = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(broken)
            finally:
                sys.path.remove(d)
                for n in [n for n in sys.modules
                          if n.split(".")[0] in ("rich", "questionary")]:
                    del sys.modules[n]
                sys.modules.update(saved)
        self.assertIsNone(broken._rich)
        self.assertIsNone(broken._questionary)
        self.assertFalse(broken.fancy())

    def test_menu_falls_back_when_questionary_fails(self):
        def boom(*args, **kwargs):
            raise RuntimeError("no usable terminal")
        failing_ask = mock.Mock()
        failing_ask.return_value.ask.side_effect = RuntimeError("bad tty")
        for select in (boom, failing_ask):
            stub = types.SimpleNamespace(
                Choice=lambda label, value: types.SimpleNamespace(
                    title=label, value=value), select=select)
            err = io.StringIO()
            with mock.patch.object(ui, "_questionary", stub), \
                    mock.patch.object(ui, "_rich", None), \
                    mock.patch.object(ui, "plain", return_value=False), \
                    mock.patch("sys.stdin") as stdin, \
                    mock.patch("sys.stdout", TTYStringIO()), \
                    mock.patch("sys.stderr", err), \
                    mock.patch.object(ui, "_input", side_effect=["2"]):
                stdin.isatty.return_value = True
                self.assertEqual(ui.choose("Pick", ["p", "q"]), "q")
            self.assertIn("arrow-key menu failed", err.getvalue())


class TestNoColor(unittest.TestCase):

    def test_no_color_keeps_pretty_mode(self):
        with mock.patch.dict(os.environ, {"NO_COLOR": "1"}), \
                mock.patch("sys.stdout", TTYStringIO()):
            os.environ.pop("GLAUX_PLAIN", None)
            self.assertFalse(ui.plain())

    @unittest.skipIf(ui._rich is None, "rich is not installed")
    def test_rich_drops_colour_itself(self):
        with mock.patch.dict(os.environ, {"NO_COLOR": "1"}):
            console = ui._console()
            self.assertTrue(console.no_color)
            console.file = io.StringIO()
            console._force_terminal = True
            console.print("[red]x[/]")
            self.assertEqual(console.file.getvalue(), "x\n")


class TestMode(unittest.TestCase):
    """Precedence: flag > GLAUX_PLAIN > FORCE_COLOR > is stdout a terminal."""

    def setUp(self):
        self.addCleanup(ui.set_mode, None)
        p = mock.patch.dict(os.environ)
        p.start()
        self.addCleanup(p.stop)
        for var in ("GLAUX_PLAIN", "FORCE_COLOR", "NO_COLOR"):
            os.environ.pop(var, None)

    def plain(self, tty, mode=None, **env):
        os.environ.update(env)
        with mock.patch.object(ui, "_rich", ui._rich or object()), \
                mock.patch.object(ui, "_questionary",
                                  ui._questionary or object()), \
                mock.patch("sys.stdout", TTYStringIO() if tty
                           else io.StringIO()), \
                mock.patch("sys.stderr", io.StringIO()):
            ui.set_mode(mode)
            result = ui.plain()
        for k in env:
            del os.environ[k]
        return result

    def test_precedence(self):
        for tty, mode, env, plain in (
                (True, None, {}, False),
                (False, None, {}, True),
                (False, None, {"FORCE_COLOR": "1"}, False),
                (False, None, {"FORCE_COLOR": "0"}, True),
                (True, None, {"GLAUX_PLAIN": "1"}, True),
                (True, None, {"GLAUX_PLAIN": "0"}, False),
                (False, None, {"GLAUX_PLAIN": "1", "FORCE_COLOR": "1"}, True),
                (False, "pretty", {"GLAUX_PLAIN": "1"}, False),
                (True, "plain", {"FORCE_COLOR": "1"}, True),
                (True, None, {"NO_COLOR": "1"}, False)):
            with self.subTest(tty=tty, mode=mode, env=env):
                self.assertEqual(self.plain(tty, mode, **env), plain)

    def test_pretty_names_what_is_missing(self):
        for rich_, quest, words in ((None, None, ["rich and questionary",
                                                  "output stays plain"]),
                                    (object(), None, ["questionary"]),
                                    (None, object(), ["rich", "stays plain"])):
            err = io.StringIO()
            with mock.patch.object(ui, "_rich", rich_), \
                    mock.patch.object(ui, "_questionary", quest), \
                    mock.patch("sys.stderr", err):
                ui.set_mode("pretty")
            for w in words + ["uv run --extra pretty"]:
                self.assertIn(w, err.getvalue())
            if rich_:
                self.assertNotIn("stays plain", err.getvalue())
        with mock.patch.object(ui, "_rich", None), \
                mock.patch("sys.stdout", TTYStringIO()):
            ui.set_mode("pretty")
            self.assertFalse(ui.fancy())     # nothing to be pretty with
        with self.assertRaises(ValueError):
            ui.set_mode("loud")

    def test_pretty_does_not_force_arrow_keys_without_a_terminal(self):
        select = mock.Mock()
        with mock.patch.object(ui, "_questionary", types.SimpleNamespace(
                    Choice=mock.Mock(), select=select)), \
                mock.patch("sys.stderr", io.StringIO()), \
                mock.patch.object(ui, "_input", side_effect=["1"]):
            ui.set_mode("pretty")
            self.assertEqual(run(ui.choose, "Pick", ["p", "q"])[0], "p")
        select.assert_not_called()

    def test_bench_flags(self):
        for argv, mode in ((["--plain"], "plain"), (["--pretty"], "pretty"),
                           ([], None)):
            with mock.patch.object(sys, "argv", ["bench.py"] + argv + [
                        "list", "tiger_Intel-OneAPI_IntelMPI"]), \
                    mock.patch("sys.stdout", io.StringIO()), \
                    mock.patch("sys.stderr", io.StringIO()):
                bench.main()
            with self.subTest(argv=argv):
                self.assertEqual(ui._mode, mode)
        with mock.patch.object(sys, "argv", ["bench.py", "--plain",
                                             "--pretty", "list"]), \
                mock.patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                bench.main()

    @unittest.skipIf(ui._rich is None, "rich is not installed")
    def test_pretty_colours_a_pipe(self):
        ui.set_mode("pretty")
        self.assertTrue(ui._console().is_terminal)
        ui.set_mode(None)
        with mock.patch("sys.stdout", io.StringIO()):
            self.assertFalse(ui._console().is_terminal)


class TestCodeRules(unittest.TestCase):

    @unittest.skipIf(sys.version_info < (3, 8), "needs ast feature_version")
    def test_python_3_6_syntax(self):
        # Login nodes may only have Python 3.6 (RHEL 8's system python3).
        for path in PY_FILES:
            with self.subTest(file=os.path.relpath(path, REPO)):
                with open(path) as f:
                    ast.parse(f.read(), path, feature_version=(3, 6))

    def test_no_3_7_only_calls(self):
        pattern = re.compile(r"capture_output\s*=|\btext\s*=\s*True|"
                             r"removeprefix|removesuffix|dataclass")
        for path in PY_FILES:
            if os.path.basename(path) == "test_ui.py":
                continue
            with open(path) as f:
                text = f.read()
            with self.subTest(file=os.path.relpath(path, REPO)):
                self.assertIsNone(pattern.search(text))

    def test_only_ui_imports_optional_packages(self):
        pattern = re.compile(r"^\s*(import|from)\s+(rich|questionary)\b",
                             re.M)
        for path in PY_FILES:
            if os.path.basename(path) in ("ui.py", "test_ui.py"):
                continue
            with open(path) as f:
                with self.subTest(file=os.path.relpath(path, REPO)):
                    self.assertIsNone(pattern.search(f.read()))


if __name__ == "__main__":
    unittest.main()
