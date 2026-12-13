# Python and optional packages

[Back to the README](../README.md)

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
