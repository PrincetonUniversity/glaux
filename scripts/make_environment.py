#!/usr/bin/env python3
"""Write environment.yml (a conda environment) from pyproject.toml.

    python3 scripts/make_environment.py           # rewrite environment.yml
    python3 scripts/make_environment.py --check   # exit 1 if it is stale

The environment holds Python and every optional package (all extras), from
conda-forge, so `conda env create -f environment.yml` gives the same
nicer output as `uv run --extra pretty`.  Reading pyproject.toml needs
Python 3.11+ (tomllib) or the tomli package.
"""

import argparse
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# PyPI name -> conda-forge name, where they differ.
CONDA_NAMES = {}
# Packages that are not on conda-forge: installed with pip inside the env.
PIP_ONLY = set()


def load_toml(path):
    try:
        import tomllib
    except ImportError:
        try:
            import tomli as tomllib
        except ImportError:
            sys.exit("Reading %s needs Python 3.11+ or the tomli package"
                     % path)
    with open(path, "rb") as f:
        return tomllib.load(f)


def python_floor(requires_python, requirements):
    """The lowest Python that every requirement installs on: the
    requires-python floor, raised by `python_version >= 'X'` markers."""
    versions = re.findall(r">=\s*([\d.]+)", requires_python or "")
    for req in requirements:
        versions += re.findall(r"python_version\s*>=\s*['\"]([\d.]+)", req)
    key = lambda v: [int(x) for x in v.split(".")]
    return max(versions, key=key) if versions else None


def conda_spec(req):
    """'rich>=12; python_version >= "3.8"' -> ('rich', 'rich>=12')."""
    req = req.split(";")[0].replace(" ", "")
    name = re.match(r"[A-Za-z0-9_.-]+", req).group(0)
    return name.lower(), CONDA_NAMES.get(name.lower(), name.lower()) + \
        req[len(name):]


def render(pyproject):
    """The text of environment.yml for a parsed pyproject.toml."""
    project = pyproject["project"]
    reqs = list(project.get("dependencies", []))
    for extra in sorted(project.get("optional-dependencies", {})):
        reqs += project["optional-dependencies"][extra]
    floor = python_floor(project.get("requires-python"), reqs)
    conda, pip = [], []
    for req in reqs:
        name, spec = conda_spec(req)
        if name in PIP_ONLY:
            pip.append(req.split(";")[0].strip())
        else:
            conda.append(spec)
    lines = ["# Generated from pyproject.toml by scripts/make_environment.py;",
             "# edit pyproject.toml and rerun it instead of editing this.",
             "#   conda env create -f environment.yml",
             "name: %s" % project["name"],
             "channels:",
             "  - conda-forge",
             "dependencies:",
             "  - python>=%s" % floor if floor else "  - python"]
    lines += ["  - %s" % spec for spec in sorted(set(conda))]
    if pip:
        lines += ["  - pip", "  - pip:"]
        lines += ["      - %s" % spec for spec in sorted(set(pip))]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--pyproject", default=os.path.join(REPO, "pyproject.toml"))
    p.add_argument("-o", "--output",
                   default=os.path.join(REPO, "environment.yml"))
    p.add_argument("--check", action="store_true",
                   help="only check that the output is up to date")
    args = p.parse_args()
    text = render(load_toml(args.pyproject))
    if args.check:
        try:
            with open(args.output) as f:
                current = f.read()
        except OSError:
            current = None
        if current != text:
            sys.exit("%s is out of date: run %s" % (args.output, sys.argv[0]))
        print("%s is up to date" % args.output)
        return
    with open(args.output, "w") as f:
        f.write(text)
    print("Wrote %s" % args.output)


if __name__ == "__main__":
    main()
