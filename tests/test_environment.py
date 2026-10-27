"""Checks for scripts/make_environment.py and the committed environment.yml.

    python3 -m unittest discover tests
"""

import importlib.util
import os
import unittest
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "make_environment", os.path.join(REPO, "scripts", "make_environment.py"))
make_environment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_environment)

try:
    import tomllib  # noqa: F401
    HAVE_TOML = True
except ImportError:
    try:
        import tomli  # noqa: F401
        HAVE_TOML = True
    except ImportError:
        HAVE_TOML = False

PYPROJECT = {"project": {
    "name": "glaux", "requires-python": ">=3.6", "dependencies": [],
    "optional-dependencies": {
        "pretty": ["rich>=12; python_version >= '3.8'", "questionary"],
        "plot": ["matplotlib >= 3.5", "odd-pkg==1"]}}}


class TestEnvironment(unittest.TestCase):

    def test_render(self):
        with mock.patch.object(make_environment, "CONDA_NAMES",
                               {"matplotlib": "matplotlib-base"}), \
                mock.patch.object(make_environment, "PIP_ONLY", {"odd-pkg"}):
            text = make_environment.render(PYPROJECT)
        self.assertIn("name: glaux\n", text)
        self.assertIn("  - conda-forge\n", text)
        self.assertIn("  - python>=3.8\n", text)
        self.assertIn("  - questionary\n", text)
        self.assertIn("  - rich>=12\n", text)
        self.assertIn("  - matplotlib-base>=3.5\n", text)
        self.assertTrue(text.endswith("  - pip:\n      - odd-pkg==1\n"))

    def test_python_floor(self):
        self.assertEqual(make_environment.python_floor(">=3.6", []), "3.6")
        self.assertEqual(make_environment.python_floor(
            ">=3.6", ["x; python_version >= '3.10'", "y"]), "3.10")

    @unittest.skipUnless(HAVE_TOML, "needs Python 3.11+ or tomli")
    def test_environment_yml_in_sync(self):
        expected = make_environment.render(make_environment.load_toml(
            os.path.join(REPO, "pyproject.toml")))
        with open(os.path.join(REPO, "environment.yml")) as f:
            self.assertEqual(f.read(), expected,
                             "run python3 scripts/make_environment.py")


if __name__ == "__main__":
    unittest.main()
