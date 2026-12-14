"""Checks that the results viewer (site/index.html) stays in step with the CSVs.

    python3 -m unittest discover tests

No cluster and no browser needed: the page's expected columns are read out of
its source and compared with glaux.FIELDS and the committed results/*.csv.
"""

import csv
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import glaux

PAGE = os.path.join(REPO, "site", "index.html")
BUILD = os.path.join(REPO, "scripts", "build_site.sh")
CSVS = sorted(glob.glob(os.path.join(REPO, "results", "*.csv")))


def page_columns():
    with open(PAGE, encoding="utf-8") as f:
        text = f.read()
    m = re.search(r"// EXPECTED_COLUMNS begin\s*const EXPECTED_COLUMNS = (\[.*?\]);\s*// EXPECTED_COLUMNS end",
                  text, re.DOTALL)
    assert m, "EXPECTED_COLUMNS markers not found in site/index.html"
    return json.loads(m.group(1))


class TestSite(unittest.TestCase):

    def test_page_columns_match_fields(self):
        self.assertEqual(page_columns(), glaux.FIELDS)

    def test_csv_headers_match_fields(self):
        self.assertTrue(CSVS, "no results/*.csv found")
        for path in CSVS:
            with open(path, newline="") as f:
                header = next(csv.reader(f))
            self.assertEqual(header, glaux.FIELDS, os.path.basename(path))

    def test_build_site(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "_site")
            subprocess.run([BUILD, out], check=True, stdout=subprocess.DEVNULL)
            with open(os.path.join(out, "results", "index.json")) as f:
                listed = json.load(f)
            self.assertEqual(listed, [os.path.basename(p) for p in CSVS])
            for name in listed + ["../index.html"]:
                self.assertTrue(os.path.isfile(os.path.join(out, "results", name)), name)


if __name__ == "__main__":
    unittest.main()
