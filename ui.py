"""Terminal output and prompts for glaux.py and the setup wizard.

Every message, table, question and menu goes through here, so the plain
standard-library versions below are complete on their own (Python 3.6+,
e.g. a login node's system python3).  If the optional packages are
installed (`uv run --extra pretty`, or environment.yml), rich draws
colors, rules and tables, and questionary gives arrow-key menus.  Only
this module may import them.

Plain or pretty, first rule that applies:

    1. glaux.py --plain / --pretty (set_mode)
    2. GLAUX_PLAIN set and not 0       plain
    3. FORCE_COLOR set and not 0       pretty, even into a pipe or log
    4. otherwise                       pretty only if stdout is a terminal

Pretty needs the packages: without rich, output stays plain (and --pretty
says so); arrow-key menus also need stdin and stdout to be terminals.
NO_COLOR only removes color (rich honors it); tables and menus stay.
"""

import os
import sys

# Any failure counts as "not installed": e.g. a 3.8+ install of rich on
# PYTHONPATH raises SyntaxError under 3.6.
try:
    import rich.console
    import rich.markup
    import rich.table
    _rich = rich
except Exception:       # noqa: BLE001  any import-time failure means no rich
    _rich = None
try:
    import questionary
    _questionary = questionary
except Exception:       # noqa: BLE001  any import-time failure means no questionary
    _questionary = None

# Replaced in tests to script the answers.
_input = input


# "pretty", "plain", or None to decide from the environment; set by
# glaux.py's --pretty and --plain.
_mode = None
FIX = "uv run ./glaux.py ...  or  pip install rich questionary"


def set_mode(mode):
    """Force "pretty" or "plain" output, or None for the default (see the
    module docstring).  --pretty warns about missing packages."""
    global _mode
    if mode not in (None, "pretty", "plain"):
        raise ValueError("mode must be 'pretty', 'plain' or None")
    _mode = mode
    if mode == "pretty":
        missing = [name for name, mod in (("rich", _rich),
                                          ("questionary", _questionary))
                   if mod is None]
        if missing:
            print("WARNING: --pretty needs %s (%s)%s" % (
                " and ".join(missing), FIX,
                "; output stays plain" if _rich is None else ""),
                file=sys.stderr)


def plain():
    """True if output should be plain text (see the module docstring)."""
    if _mode is not None:
        return _mode == "plain"
    if os.environ.get("GLAUX_PLAIN", "") not in ("", "0"):
        return True
    if os.environ.get("FORCE_COLOR") not in (None, "0"):
        return False
    return not sys.stdout.isatty()


def fancy():
    """True if rich should draw the output."""
    return _rich is not None and not plain()


def _console(stderr=False):
    # --pretty means color even into a pipe; FORCE_COLOR rich reads itself.
    return _rich.console.Console(
        stderr=stderr, highlight=False, soft_wrap=True,
        force_terminal=True if _mode == "pretty" else None)


def _escape(text):
    return _rich.markup.escape(str(text))


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def heading(text):
    if fancy():
        _console().print()
        _console().rule("[bold]%s" % _escape(text), align="left")
        return
    print("\n== %s ==" % text)


def info(text=""):
    if fancy():
        _console().print(_escape(text))
        return
    print(text)


def warn(text):
    if fancy():
        _console(True).print("[yellow bold]WARNING:[/] %s" % _escape(text))
        return
    print("WARNING: %s" % text, file=sys.stderr)


def error(text):
    if fancy():
        _console(True).print("[red bold]ERROR:[/] %s" % _escape(text))
        return
    print("ERROR: %s" % text, file=sys.stderr)


STATUS_STYLES = {"PASS": "green", "FAIL": "red bold", "NOT RUN": "yellow"}


def status(word):
    """A status word such as PASS or FAIL (padding kept), for use inside a
    line printed with print()."""
    style = STATUS_STYLES.get(word.strip())
    if not fancy() or not style:
        return word
    console = _console()
    with console.capture() as cap:
        console.print("[%s]%s[/]" % (style, _escape(word)), end="")
    return cap.get()


def table(cols, rows, title=None, width=14, indent="  "):
    """Print rows (lists of values) under the column names `cols`, each
    column `width` characters wide, after an optional title line."""
    if fancy():
        console = _console()
        if title is not None:
            console.print(_escape(title), style="bold")
        t = _rich.table.Table(box=None, padding=(0, 2, 0, len(indent)),
                              show_edge=False, header_style="bold")
        for c in cols:
            t.add_column(_escape(c), no_wrap=True)
        for r in rows:
            t.add_row(*[_escape(v) for v in r])
        console.print(t)
        return
    if title is not None:
        print(title)
    for r in [cols] + list(rows):
        print(indent + "".join("%-*s" % (width, v) for v in r))


# --------------------------------------------------------------------------
# Questions
# --------------------------------------------------------------------------
def ask(prompt, default=None):
    """A line of text; Enter gives `default` (if not None).  End of input
    (no terminal, Ctrl-D) exits."""
    suffix = " [%s]" % default if default not in (None, "") else ""
    while True:
        try:
            answer = _input("%s%s: " % (prompt, suffix)).strip()
        except EOFError:
            print()
            sys.exit("No input; stopping.")
        if answer:
            return answer
        if default is not None:
            return default


def confirm(prompt, default=False):
    """Yes or no; Enter gives `default`."""
    hint = "Y/n" if default else "y/N"
    while True:
        answer = ask("%s [%s]" % (prompt, hint), "").lower()
        if not answer:
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("Please answer y or n.")


def choose(prompt, options, default=0):
    """Pick one of `options`: labels, or (label, value) pairs.  Returns the
    value (the label itself for plain labels).  Enter picks `default`, an
    index into `options`."""
    pairs = [o if isinstance(o, tuple) else (o, o) for o in options]
    # Arrow keys need a real terminal both ways, whatever the mode.
    if _questionary is not None and not plain() and sys.stdin.isatty() \
            and sys.stdout.isatty():
        try:
            choices = [_questionary.Choice(label, value=i)
                       for i, (label, _) in enumerate(pairs)]
            i = _questionary.select(prompt, choices=choices,
                                    default=choices[default]).ask()
        except Exception as e:      # noqa: BLE001  e.g. a terminal prompt_toolkit can't use
            warn("arrow-key menu failed (%s); using a numbered one" % e)
        else:
            if i is None:               # Ctrl-C
                sys.exit("Stopped.")
            return pairs[i][1]
    print(prompt)
    for i, (label, _) in enumerate(pairs):
        print("  %s%2d) %s" % ("*" if i == default else " ", i + 1, label))
    while True:
        answer = ask("Choice", str(default + 1))
        if answer.isdigit() and 1 <= int(answer) <= len(pairs):
            return pairs[int(answer) - 1][1]
        for label, value in pairs:
            if answer == label:
                return value
        print("Please enter a number from 1 to %d." % len(pairs))
