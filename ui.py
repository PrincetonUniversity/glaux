"""Terminal output and prompts for bench.py and the setup wizard.

Every message, table, question and menu goes through here, so the plain
standard-library versions below are complete on their own (Python 3.6+,
e.g. a login node's system python3).  Only this module may use optional
packages; the others must not import them.

Output is plain when stdout is not a terminal (job logs, pipes), when
NO_COLOR is set, or when GLAUX_PLAIN=1.
"""

import os
import sys

# Replaced in tests to script the answers.
_input = input


def plain():
    """True if output should be plain text."""
    return (os.environ.get("GLAUX_PLAIN", "") not in ("", "0") or
            "NO_COLOR" in os.environ or not sys.stdout.isatty())


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def heading(text):
    print("\n== %s ==" % text)


def info(text=""):
    print(text)


def warn(text):
    print("WARNING: %s" % text, file=sys.stderr)


def error(text):
    print("ERROR: %s" % text, file=sys.stderr)


def status(word):
    """A status word such as PASS or FAIL, for use inside a line."""
    return word


def table(cols, rows, title=None, width=14, indent="  "):
    """Print rows (lists of values) under the column names `cols`, each
    column `width` characters wide, after an optional title line."""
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
