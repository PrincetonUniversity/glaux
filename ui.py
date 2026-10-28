"""Terminal output and prompts for bench.py and the setup wizard.

Every message, table, question and menu goes through here, so the plain
standard-library versions below are complete on their own (Python 3.6+,
e.g. a login node's system python3).  If the optional packages are
installed (`uv run --extra pretty`, or environment.yml), rich draws
colours, rules and tables, and questionary gives arrow-key menus.  Only
this module may import them.

Output is plain when stdout is not a terminal (job logs, pipes) or when
GLAUX_PLAIN=1.  NO_COLOR only removes colour (rich honours it), so tables
and arrow-key menus stay.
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
except Exception:
    _rich = None
try:
    import questionary
    _questionary = questionary
except Exception:
    _questionary = None

# Replaced in tests to script the answers.
_input = input


def plain():
    """True if output should be plain text."""
    return (os.environ.get("GLAUX_PLAIN", "") not in ("", "0") or
            not sys.stdout.isatty())


def fancy():
    """True if rich should draw the output."""
    return _rich is not None and not plain()


def _console(stderr=False):
    return _rich.console.Console(stderr=stderr, highlight=False,
                                 soft_wrap=True)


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
        except Exception as e:      # e.g. a terminal prompt_toolkit can't use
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
