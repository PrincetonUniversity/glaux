#!/usr/bin/env python3
"""Deprecated: bench.py was renamed glaux.py.

This stub keeps old commands and job scripts working.  It warns on stderr,
then runs glaux.py in its place with the same arguments.  It will be
removed in a future release; run ./glaux.py instead.
"""

import os
import sys

TARGET = os.path.join(os.path.dirname(os.path.realpath(__file__)), "glaux.py")


def main():
    sys.stderr.write("bench.py is deprecated and will be removed: it was "
                     "renamed glaux.py.\nRun ./glaux.py instead.\n")
    sys.stderr.flush()
    # Replace this process, so exit codes, signals and stdin pass straight
    # through.  The arguments go to glaux.py untouched: it does the parsing.
    python = sys.executable or "python3"
    os.execvp(python, [python, TARGET] + sys.argv[1:])


if __name__ == "__main__":
    main()
