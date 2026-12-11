"""Checks for glaux.py and benchmarks.py that need no cluster.

    python3 -m unittest discover tests
"""

import csv
import glob
import io
import json
import os
import re
import subprocess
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

import benchmarks
import glaux

# (cores/node, max_nodes, GPUs/node, GPU max_nodes): a spread of node shapes.
CLUSTERS = [(64, 4, 4, 2), (96, 2, 4, 1), (128, 4, 8, 2), (48, 1, 4, 1),
            (192, 4, 8, 4), (56, 4, 4, 2), (64, 4, 0, 1)]


def fake_cluster(cores, max_nodes, gpus, gpu_max_nodes):
    return types.SimpleNamespace(
        cores_per_node=cores, max_nodes=max_nodes, gpus_per_node=gpus,
        gpu_cores_per_node=cores, gpu_max_nodes=gpu_max_nodes)


def read_input(path):
    """An input file as {"block/name": value}."""
    params, block = {}, None
    with open(path) as f:
        for line in f:
            line = line.split("#")[0].strip()
            m = re.match(r"<(\w+)>", line)
            if m:
                block = m.group(1)
            elif "=" in line and block:
                k, v = (x.strip() for x in line.split("=", 1))
                params["%s/%s" % (block, k)] = v
    return params


class TestBenchmarks(unittest.TestCase):

    def steps(self):
        """Every step of every benchmark and check on every cluster shape."""
        for shape in CLUSTERS:
            cl = fake_cluster(*shape)
            for b in benchmarks.define(cl) + benchmarks.checks(cl):
                for s in b["steps"]:
                    yield cl, b, s

    def overrides_by_run(self, defs):
        """{(code, build, input): set of parameters overridden} over `defs`."""
        out = {}
        for b in defs:
            for s in b["steps"]:
                key = (b["code"], b["build"], s["input"] or b["input"])
                out.setdefault(key, set()).update(s["overrides"])
        return out

    def test_checks_cover_every_build_and_input_with_their_overrides(self):
        for shape in CLUSTERS:
            cl = fake_cluster(*shape)
            used = self.overrides_by_run(benchmarks.define(cl))
            checked = self.overrides_by_run(benchmarks.checks(cl))
            for key, keys in used.items():
                with self.subTest(cores=cl.cores_per_node, run=key):
                    self.assertIn(key, checked)
                    self.assertLessEqual(keys, checked[key])

    def test_checks_are_small(self):
        for shape in CLUSTERS:
            for b in benchmarks.checks(fake_cluster(*shape)):
                s = b["steps"][0]
                p = read_input(os.path.join(REPO, b["input"]))
                p.update({k: str(v) for k, v in s["overrides"].items()})
                cells = 1
                for i in (1, 2, 3):
                    cells *= int(p["mesh/nx%d" % i])
                with self.subTest(check=b["name"]):
                    self.assertEqual((len(b["steps"]), s["nodes"]), (1, 1))
                    self.assertLessEqual(cells, 64**3)

    def test_mesh_divides_into_blocks_with_a_block_per_rank(self):
        for cl, b, s in self.steps():
            p = read_input(os.path.join(REPO, s["input"] or b["input"]))
            p.update({k: str(v) for k, v in s["overrides"].items()})
            nblocks = 1
            for i in (1, 2, 3):
                n = int(p["mesh/nx%d" % i])
                m = int(p["meshblock/nx%d" % i])
                with self.subTest(cores=cl.cores_per_node, bench=b["name"],
                                  step=s["label"], dim=i):
                    self.assertEqual(n % m, 0)
                nblocks *= n // m
            with self.subTest(cores=cl.cores_per_node, bench=b["name"],
                              step=s["label"]):
                self.assertGreaterEqual(nblocks,
                                        s["nodes"] * s["ranks_per_node"])

    def test_steps_respect_max_nodes(self):
        for cl, b, s in self.steps():
            limit = cl.gpu_max_nodes if b["device"] == "gpu" else cl.max_nodes
            with self.subTest(cores=cl.cores_per_node, bench=b["name"],
                              step=s["label"]):
                self.assertLessEqual(s["nodes"], limit)

    def test_gpu_runs_have_one_rank_per_gpu(self):
        # Per-rank rates are per-GPU rates only if this holds.
        for cl, b, s in self.steps():
            if b["device"] == "gpu":
                with self.subTest(bench=b["name"], step=s["label"]):
                    self.assertEqual(s["gpus_per_rank"], 1)

    def test_steps_fit_on_a_node(self):
        for cl, b, s in self.steps():
            with self.subTest(cores=cl.cores_per_node, bench=b["name"],
                              step=s["label"]):
                if b["device"] == "gpu":
                    self.assertLessEqual(s["ranks_per_node"] *
                                         s["gpus_per_rank"], cl.gpus_per_node)
                else:
                    self.assertLessEqual(s["ranks_per_node"] * s["threads"],
                                         cl.cores_per_node)

    def test_factor3(self):
        for n in range(1, 200):
            dims = benchmarks.factor3(n)
            self.assertEqual(dims[0] * dims[1] * dims[2], n)
        self.assertEqual(benchmarks.factor3(64), (4, 4, 4))
        self.assertEqual(benchmarks.factor3(512), (8, 8, 8))

    def test_squarefree_part(self):
        for n in range(1, 500):
            k = benchmarks.squarefree_part(n)
            root = round((n * k)**0.5)
            self.assertEqual(root * root, n * k)
            # k is the smallest such factor
            for j in range(1, k):
                r = round((n * j)**0.5)
                self.assertNotEqual(r * r, n * j)

    def test_nodes_upto(self):
        self.assertEqual(benchmarks.nodes_upto((1, 2, 4), 4), [1, 2, 4])
        self.assertEqual(benchmarks.nodes_upto((1, 2, 4), 3), [1, 2])
        self.assertEqual(benchmarks.nodes_upto((1, 2, 4), 1), [1])
        self.assertEqual(benchmarks.nodes_upto((2, 4), 1), [1])


# Tails of real logs, in the formats printed by Athena++ (src/main.cpp) and
# AthenaK (src/driver/driver.cpp).
ATHENA_LOG = """\
cycle=49 time=1.2000000000000000e-01 dt=2.4000000000000000e-03
Terminating on cycle limit
time=1.2240000000000000e-01 cycle=50
tlim=1e+10 nlim=50

zone-cycles = 13107200
cpu time used  = 2.0000000000000000e+00
zone-cycles/cpu_second = 6.5536000000000000e+06

omp wtime used = 1.0000000000000000e+00
zone-cycles/omp_wsecond = 1.3107200000000000e+07
"""

ATHENAK_LOG = """\
cycle=49 time=1.20e-01 dt=2.40e-03
Terminating on cycle limit
time=1.224e-01 cycle=50
tlim=1e+10 nlim=50

zone-cycles = 13107200
cpu time used  = 5.0e-01
zone-cycles/cpu_second = 2.62144e+07
"""


class TestParse(unittest.TestCase):

    def parse(self, log):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "n001.log"), "w") as f:
                f.write(log)
            with open(os.path.join(d, "n001.time"), "w") as f:
                f.write("rc=0 start=100.0 end=103.5\n")
            return glaux.parse_step(d, {"label": "n001"})

    def test_athena(self):
        r = self.parse(ATHENA_LOG)
        self.assertEqual(r["cycle"], 50)
        self.assertEqual(r["zc_omp"], 1.31072e7)
        self.assertEqual(r["omp_time"], 1.0)
        self.assertEqual(r["rc"], 0)
        self.assertAlmostEqual(r["wall"], 3.5)

    def test_athenak(self):
        r = self.parse(ATHENAK_LOG)
        self.assertEqual(r["cycle"], 50)
        self.assertEqual(r["zc_cpu"], 2.62144e7)
        self.assertEqual(r["cpu_time"], 0.5)
        self.assertNotIn("zc_omp", r)


SACCT = """\
12345||
12345.batch|5120K|1
12345.extern|0|2
12345.0|1572864K|64
12345.1|3.25G|128
"""


class TestMemory(unittest.TestCase):

    def test_rss_bytes(self):
        self.assertEqual(glaux.rss_bytes("2048K"), 2 * 1024**2)
        self.assertEqual(glaux.rss_bytes("1.5G"), 1.5 * 1024**3)
        self.assertEqual(glaux.rss_bytes("0"), 0)
        self.assertIsNone(glaux.rss_bytes(""))

    def test_parse_sacct_keeps_numbered_steps(self):
        self.assertEqual(glaux.parse_sacct(SACCT),
                         {0: 1.5 * 1024**3, 1: 3.25 * 1024**3})

    def test_parse_sacct_reads_array_task_steps(self):
        text = SACCT.replace("12345", "12340_5")
        self.assertEqual(glaux.parse_sacct(text),
                         {0: 1.5 * 1024**3, 1: 3.25 * 1024**3})

    def test_latest_jobid_is_numeric(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(glaux.latest_jobid(d), "")
            for name in ("slurm-999.out", "slurm-1000.out", "slurm-x.out"):
                open(os.path.join(d, name), "w").close()
            self.assertEqual(glaux.latest_jobid(d), "1000")

    def test_collect_reports_rss_per_step(self):
        steps = [fake_step("amr", 1, 64), fake_step("uniform", 2, 64)]
        rows = collect_fake_run(steps)
        self.assertEqual([(r["rss_gb"], r["node_rss_gb"]) for r in rows],
                         [("1.50", "96.0"), ("3.25", "208.0")])


def fake_step(label, nodes, ranks_per_node, threads=1):
    return {"label": label, "nodes": nodes, "ranks_per_node": ranks_per_node,
            "threads": threads, "gpus_per_rank": 0, "cells_per_rank": None}


def collect_fake_run(steps, zcps=None):
    """collect_rows() on a finished CPU run with these steps; `zcps` maps a
    step label to the zone-cycles/s its log reports."""
    meta = {"machine": "m_t", "cluster": "m", "mode": "bench", "bench": "b",
            "code": "athenak", "build": "cpu", "device": "cpu",
            "created": "20260101-000000", "steps": steps}
    with tempfile.TemporaryDirectory() as root:
        run = os.path.join(root, "m_t", "b", meta["created"])
        os.makedirs(run)
        with open(os.path.join(run, "bench.json"), "w") as f:
            json.dump(meta, f)
        with open(os.path.join(run, "sacct.txt"), "w") as f:
            f.write(SACCT)
        open(os.path.join(run, "slurm-12345.out"), "w").close()
        for i, s in enumerate(steps):
            with open(os.path.join(run, s["label"] + ".time"), "w") as f:
                f.write("rc=0 start=0 end=1 slurm_step=%d\n" % i)
            if zcps:
                with open(os.path.join(run, s["label"] + ".log"), "w") as f:
                    f.write("time=1.0 cycle=10\n"
                            "zone-cycles/cpu_second = %g\n" % zcps[s["label"]])
        return glaux.collect_rows(root)


class TestRates(unittest.TestCase):

    def test_rates_are_per_rank(self):
        rows = collect_fake_run([fake_step("n001", 1, 1),
                                 fake_step("n002", 1, 2)],
                                zcps={"n001": 1e7, "n002": 1.8e7})
        self.assertEqual([(r["zcps_per_rank"], r["efficiency"]) for r in rows],
                         [("1e+07", "1.000"), ("9e+06", "0.900")])

    def test_hybrid_efficiency_allows_for_threads(self):
        # Same total rate with 64x1 and 32x2: twice the rate per rank, but
        # the same efficiency.
        rows = collect_fake_run([fake_step("t01", 1, 64),
                                 fake_step("t02", 1, 32, threads=2)],
                                zcps={"t01": 6.4e8, "t02": 6.4e8})
        self.assertEqual([(r["zcps_per_rank"], r["efficiency"]) for r in rows],
                         [("1e+07", "1.000"), ("2e+07", "1.000")])


CLUSTER_FILE = """\
[slurm]
cpu_partition = cpu
mail_user     =
[cpu]
cores_per_node = 112
"""


class TestUserConfig(unittest.TestCase):

    def cluster(self, user_files, name="c"):
        """Cluster `name` read with these {path: text} user files (paths
        relative to a temporary directory, in USER_CONFIGS order)."""
        with tempfile.TemporaryDirectory() as d:
            os.mkdir(os.path.join(d, "machines"))
            with open(os.path.join(d, "machines", name + ".cluster"), "w") as f:
                f.write(CLUSTER_FILE)
            for rel, text in user_files.items():
                with open(os.path.join(d, rel), "w") as f:
                    f.write(text)
            configs = tuple(os.path.join(d, p) for p in ("repo.ini", "home.ini"))
            with mock.patch.object(glaux, "MACHINES", os.path.join(d, "machines")), \
                    mock.patch.object(glaux, "USER_CONFIGS", configs):
                return glaux.Cluster(name)

    def test_cluster_specific_sections_override_shared_ones(self):
        cl = self.cluster({"repo.ini": "[slurm]\naccount = a\nmail_user = m\n"
                                       "[c slurm]\naccount = b\n"
                                       "[other slurm]\naccount = x\n"
                                       "[paths]\nrun_root = /r\n"})
        self.assertEqual((cl.get("account"), cl.get("mail_user"),
                          cl.get("cpu_partition"), cl.run_root),
                         ("b", "m", "cpu", "/r"))
        self.assertTrue(cl.source["account"].endswith("repo.ini"))
        self.assertTrue(cl.source["cpu_partition"].endswith("c.cluster"))

    def test_first_user_file_wins_with_a_warning(self):
        stderr = io.StringIO()
        with mock.patch("sys.stderr", stderr):
            cl = self.cluster({"repo.ini": "[slurm]\naccount = repo\n",
                               "home.ini": "[slurm]\naccount = home\n"})
        self.assertEqual(cl.get("account"), "repo")
        self.assertIn("WARNING", stderr.getvalue())

    def test_home_file_is_used_alone(self):
        cl = self.cluster({"home.ini": "[slurm]\naccount = home\n"})
        self.assertEqual(cl.get("account"), "home")

    def test_example_user_file_sets_no_placeholders(self):
        cfg = glaux.read_ini(os.path.join(REPO, "user.ini.example"))
        for sec in cfg.sections():
            for key, value in cfg[sec].items():
                with self.subTest(section=sec, key=key):
                    self.assertNotIn("<", value)

    def test_committed_cluster_files_hold_no_personal_settings(self):
        for path in glob.glob(os.path.join(REPO, "machines", "*.cluster")):
            cfg = glaux.read_ini(path)
            for key in ("account", "mail_user"):
                with self.subTest(file=os.path.basename(path), key=key):
                    self.assertFalse(cfg.has_option("slurm", key))


class TestNames(unittest.TestCase):

    def test_known_clusters_and_machines_skip_templates(self):
        self.assertNotIn("TEMPLATE", glaux.known_clusters())
        self.assertIn("tiger", glaux.known_clusters())
        self.assertIn("tiger_spr_Intel-OneAPI-IntelMPI", glaux.known_machines())
        self.assertFalse([m for m in glaux.known_machines()
                          if m.startswith("TEMPLATE")])

    def test_unknown_machine_lists_the_available_ones(self):
        with self.assertRaises(SystemExit) as e:
            glaux.Machine("nosuch_x")
        self.assertIn("tiger_spr_Intel-OneAPI-IntelMPI", str(e.exception.code))

    def test_cluster_names_cannot_contain_underscores(self):
        with self.assertRaises(SystemExit) as e:
            glaux.Cluster("della_gpu")
        self.assertIn("'_'", str(e.exception.code))


SECTIONED = """\
[slurm]
cpu_bind = ldoms
srun_gpu_flags = --gpus-per-task=1
[node:cpun]
partition = cpu
extra = --exclusive;--constraint=cpun
cores_per_node = 96
max_nodes = 3
[node:gpun]
partition = gpu
extra = --exclusive
cores_per_node = 48
gpus_per_node = 2
cpu_node = cpun
srun_gpu_flags = --gpus-per-task=2
[toolchain:GCC-OMPI]
nodes = cpun
modules = gcc openmpi
env = OMP_PLACES=cores
      HDF5DIR={build_dir}/hdf5
athena = --cxx=g++
athenak_cpu = -DX
[toolchain:CUDA]
nodes = gpun
modules = nvhpc
modules_cpu = ompi-cpu
modules_gpu = ompi-gpu
athenak_cpu = -DCPU
athenak_gpu = -DGPU @ATHENAK@
athenak_gpu_cxx = -Xf a
"""


class TestSectionedCluster(unittest.TestCase):
    """machines/<cluster>.cluster with [node:*] and [toolchain:*]."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.mkdir(os.path.join(self.tmp.name, "machines"))
        with open(os.path.join(self.tmp.name, "machines", "c.cluster"),
                  "w") as f:
            f.write(SECTIONED)
        self.user = os.path.join(self.tmp.name, "user.ini")
        for patch in (mock.patch.object(glaux, "MACHINES", os.path.join(
                          self.tmp.name, "machines")),
                      mock.patch.object(glaux, "USER_CONFIGS", (self.user,))):
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self.tmp.cleanup)

    def test_machines_are_cluster_node_toolchain(self):
        self.assertEqual(glaux.cluster_machines("c"),
                         ["c_cpun_GCC-OMPI", "c_gpun_CUDA"])
        self.assertIn("c_gpun_CUDA", glaux.known_machines())

    def test_node_sections_override_slurm_and_set_sizes(self):
        cpu = glaux.Machine("c_cpun_GCC-OMPI").cluster
        self.assertEqual((cpu.cores_per_node, cpu.max_nodes,
                          cpu.gpus_per_node, cpu.get("cpu_partition"),
                          cpu.get("cpu_extra"), cpu.get("cpu_bind")),
                         (96, 3, 0, "cpu", "--exclusive;--constraint=cpun",
                          "ldoms"))
        gpu = glaux.Machine("c_gpun_CUDA").cluster
        self.assertEqual((gpu.gpus_per_node, gpu.gpu_cores_per_node,
                          gpu.get("gpu_partition"), gpu.get("srun_gpu_flags")),
                         (2, 48, "gpu", "--gpus-per-task=2"))
        # CPU jobs of a GPU machine run on its cpu_node.
        self.assertEqual((gpu.cores_per_node, gpu.max_nodes,
                          gpu.get("cpu_partition"), gpu.get("cpu_extra"),
                          gpu.get("cpu_node")),
                         (96, 3, "cpu", "--exclusive;--constraint=cpun", ""))

    def test_unknown_cpu_node_is_reported(self):
        with open(os.path.join(self.tmp.name, "machines", "c.cluster"),
                  "a") as f:
            f.write("[node:bad]\ngpus_per_node = 1\ncpu_node = nope\n"
                    "cores_per_node = 4\n[toolchain:T]\nnodes = bad\n")
        with self.assertRaises(SystemExit) as e:
            glaux.Machine("c_bad_T")
        self.assertIn("nope", str(e.exception.code))


class TestBuildHdf5(unittest.TestCase):
    """build_hdf5: glaux builds its own HDF5 when the toolchain has none."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.mkdir(os.path.join(self.tmp.name, "machines"))
        self.cluster_file = os.path.join(self.tmp.name, "machines", "c.cluster")
        with open(self.cluster_file, "w") as f:
            f.write(SECTIONED)
        self.user = os.path.join(self.tmp.name, "user.ini")
        for patch in (mock.patch.object(glaux, "MACHINES", os.path.join(
                          self.tmp.name, "machines")),
                      mock.patch.object(glaux, "USER_CONFIGS", (self.user,))):
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self.tmp.cleanup)
        self.m = glaux.Machine("c_cpun_GCC-OMPI")
        self.m.cluster.build_root = self.tmp.name
        self.args = types.SimpleNamespace(
            bench=None, device=None, dry_run=False, build_mode=None,
            rebuild=False, keep_going=False)

    def set_mode(self, mode):
        with open(self.user, "w") as f:
            f.write("[slurm]\nbuild_hdf5 = %s\n" % mode)
        self.m = glaux.Machine("c_cpun_GCC-OMPI")
        self.m.cluster.build_root = self.tmp.name

    def prepare(self, found=None, tty=False, answer=True):
        """prepare_hdf5 with detect_hdf5 and the terminal faked; returns
        the prompts shown."""
        asked = []
        with mock.patch.object(self.m, "detect_hdf5", return_value=found), \
                mock.patch("sys.stdin.isatty", return_value=tty), \
                mock.patch("sys.stdout", io.StringIO()), \
                mock.patch.object(glaux.ui, "confirm",
                                  side_effect=lambda q, default: asked.append(q)
                                  or answer):
            glaux.prepare_hdf5(self.m, self.args)
        return asked

    def test_mode_comes_from_the_cluster_file_or_user_file(self):
        self.assertEqual(glaux.hdf5_mode(self.m.cluster), "ask")
        with open(self.cluster_file) as f:
            text = f.read()
        with open(self.cluster_file, "w") as f:
            f.write(text.replace("[slurm]\n", "[slurm]\nbuild_hdf5 = yes\n"))
        self.assertEqual(
            glaux.hdf5_mode(glaux.Machine("c_cpun_GCC-OMPI").cluster), "yes")
        self.set_mode("no")
        self.assertEqual(glaux.hdf5_mode(self.m.cluster), "no")
        self.set_mode("maybe")
        with self.assertRaises(SystemExit):
            glaux.hdf5_mode(self.m.cluster)

    def test_local_hdf5_goes_in_the_setup_script(self):
        before = self.m.setup_script("cpu")
        self.assertNotIn("LD_LIBRARY_PATH", before)
        self.assertNotIn("ATHENA_HDF5_FLAGS", before)
        self.m.use_local_hdf5()
        script = self.m.setup_script("cpu")
        self.assertIn("export LD_LIBRARY_PATH=$HDF5DIR/lib64", script)
        self.assertIn('export ATHENA_HDF5_FLAGS="%s"' % glaux.LOCAL_HDF5_FLAGS,
                      script)
        self.assertNotIn("LD_LIBRARY_PATH", self.m.setup_script("gpu"))
        self.assertTrue(self.m.can_build("athena", "linwave-hdf5"))

    def test_nothing_found_asks_in_a_terminal(self):
        asked = self.prepare(tty=True)
        self.assertEqual(len(asked), 1)
        self.assertIn(self.m.hdf5_dir(), asked[0])
        self.assertTrue(self.m.local_hdf5)

    def test_declining_leaves_the_hdf5_benchmark_out(self):
        self.prepare(tty=True, answer=False)
        self.assertFalse(self.m.local_hdf5)
        self.assertFalse(self.m.can_build("athena", "linwave-hdf5"))

    def test_no_terminal_or_dry_run_never_asks(self):
        self.assertEqual(self.prepare(tty=False), [])
        self.assertFalse(self.m.local_hdf5)
        self.args.dry_run = True
        self.assertEqual(self.prepare(tty=True), [])
        self.assertFalse(self.m.local_hdf5)

    def test_yes_builds_without_asking_and_no_never_does(self):
        self.set_mode("yes")
        self.assertEqual(self.prepare(tty=True), [])
        self.assertTrue(self.m.local_hdf5)
        self.set_mode("no")
        self.assertEqual(self.prepare(tty=True), [])
        self.assertFalse(self.m.local_hdf5)

    def test_an_hdf5_that_is_found_is_used(self):
        self.assertEqual(self.prepare(("module hdf5/1.14", ""), tty=True), [])
        self.assertEqual(self.prepare(("HDF5_ROOT=/x", ""), tty=True), [])
        self.assertFalse(self.m.local_hdf5)

    def test_hdf5dir_set_to_our_directory_means_build_it(self):
        self.assertEqual(
            self.prepare((self.m.hdf5_dir(), self.m.hdf5_dir()), tty=True), [])
        self.assertTrue(self.m.local_hdf5)

    def test_a_finished_build_is_used_without_asking(self):
        os.makedirs(self.m.hdf5_dir())
        open(os.path.join(self.m.hdf5_dir(), "BUILD_OK"), "w").close()
        self.assertEqual(self.prepare(tty=True), [])
        self.assertTrue(self.m.local_hdf5)

    def test_unrelated_selections_do_not_ask(self):
        self.args.bench = ["blast"]
        self.assertEqual(self.prepare(tty=True), [])
        self.assertFalse(self.m.local_hdf5)

    def test_flags_that_name_their_own_hdf5_are_left_alone(self):
        self.m.vars["ATHENA_HDF5_FLAGS"] = "-hdf5 --hdf5_path=/opt/hdf5"
        self.assertEqual(self.prepare(tty=True), [])
        self.assertFalse(self.m.local_hdf5)

    def test_detect_reads_this_shells_variables(self):
        clean = {k: v for k, v in os.environ.items()
                 if k not in glaux.HDF5_VARS + ("LOADEDMODULES",)}
        m = glaux.Machine("c_gpun_CUDA")      # its env does not set HDF5DIR
        with mock.patch.dict(os.environ, clean, clear=True):
            self.assertIsNone(m.detect_hdf5())
            os.environ["HDF5_ROOT"] = "/x"
            self.assertEqual(m.detect_hdf5(), ("HDF5_ROOT=/x", ""))

    def test_hdf5_is_built_before_the_athena_build_that_needs_it(self):
        self.m.use_local_hdf5()
        self.args.dry_run = True
        calls = []
        with mock.patch.object(
                glaux, "build_here",
                side_effect=lambda label, *a: calls.append(label)), \
                mock.patch("sys.stdout", io.StringIO()):
            submitted = {}
            glaux.ensure_build(self.m, "athena", "linwave-hdf5", self.args,
                               submitted)
            glaux.ensure_build(self.m, "athena", "linwave-hdf5", self.args,
                               submitted)
            glaux.ensure_build(self.m, "athena", "blast", self.args, submitted)
        self.assertEqual(calls, ["hdf5", "athena-linwave-hdf5",
                                 "athena-blast"])

    def test_a_failed_hdf5_build_skips_the_athena_build(self):
        self.m.use_local_hdf5()
        self.args.keep_going = True
        calls = []
        with mock.patch.object(
                glaux, "build_here",
                side_effect=lambda label, *a: calls.append(label)
                or glaux.BUILD_FAILED), \
                mock.patch("sys.stdout", io.StringIO()):
            got = glaux.ensure_build(self.m, "athena", "linwave-hdf5",
                                     self.args, {})
        self.assertEqual(got, glaux.BUILD_FAILED)
        self.assertEqual(calls, ["hdf5"])

    def test_job_builds_wait_for_the_hdf5_job(self):
        self.m.use_local_hdf5()
        self.args.build_mode = "job"
        sent = []
        with mock.patch.object(
                glaux, "sbatch",
                side_effect=lambda script, dependency=None, dry_run=False:
                sent.append((os.path.basename(os.path.dirname(script)),
                             dependency)) or "J%d" % len(sent)), \
                mock.patch("sys.stdout", io.StringIO()):
            glaux.ensure_build(self.m, "athena", "linwave-hdf5", self.args, {})
        self.assertEqual(sent, [("hdf5", None),
                                ("athena-linwave-hdf5", ["J1"])])

    def test_user_file_overrides_node_sections(self):
        with open(self.user, "w") as f:
            f.write("[c slurm]\ncpu_partition = mine\n")
        cl = glaux.Machine("c_cpun_GCC-OMPI").cluster
        self.assertEqual(cl.get("cpu_partition"), "mine")

    def test_cpu_setup_script(self):
        m = glaux.Machine("c_gpun_CUDA")
        self.assertEqual(m.setup_script("cpu").splitlines(), [
            "export GLAUX_GPU_ENABLED=0", "module purge",
            "module load nvhpc", "module load ompi-cpu",
            'export ATHENAK_CPU_CMAKE_FLAGS="-DCPU"'])

    def test_gpu_setup_script_has_gpu_modules_and_flags_only(self):
        m = glaux.Machine("c_gpun_CUDA")
        self.assertEqual(m.setup_script("gpu").splitlines(), [
            "export GLAUX_GPU_ENABLED=1", "module purge",
            "module load nvhpc", "module load ompi-gpu",
            'export ATHENAK_GPU_CMAKE_FLAGS="-DGPU @ATHENAK@"',
            'export ATHENAK_GPU_CXX_FLAGS="-Xf a"'])

    def test_env_lines_and_build_dir(self):
        m = glaux.Machine("c_cpun_GCC-OMPI")
        script = m.setup_script("cpu")
        self.assertIn("export OMP_PLACES=cores", script)
        self.assertIn("export HDF5DIR=%s/c_cpun_GCC-OMPI/hdf5"
                      % m.cluster.build_root, script)

    def test_flags_decide_what_can_be_built(self):
        cpu, gpu = glaux.Machine("c_cpun_GCC-OMPI"), glaux.Machine("c_gpun_CUDA")
        self.assertTrue(cpu.can_build("athena", "linwave"))
        self.assertFalse(cpu.can_build("athenak", "gpu"))
        self.assertTrue(gpu.can_build("athenak", "gpu"))

    def test_setup_file_is_written_once_and_sourceable(self):
        m = glaux.Machine("c_cpun_GCC-OMPI")
        m.cluster.build_root = self.tmp.name
        path = m.setup_file("cpu")
        self.assertEqual(path, m.setup_file("cpu"))
        with open(path) as f:
            self.assertEqual(f.read(), m.setup_script("cpu") + "\n")

    def test_gpu_flags_need_gpus(self):
        with open(os.path.join(self.tmp.name, "machines", "c.cluster"),
                  "a") as f:
            f.write("[toolchain:Bad]\nnodes = cpun\nathenak_gpu = -x\n")
        with self.assertRaises(SystemExit):
            glaux.Machine("c_cpun_Bad")

    def test_unknown_node_in_toolchain_is_reported(self):
        with open(os.path.join(self.tmp.name, "machines", "c.cluster"),
                  "a") as f:
            f.write("[toolchain:Bad]\nnodes = nope\n")
        with self.assertRaises(SystemExit) as e:
            glaux.cluster_machines("c")
        self.assertIn("nope", str(e.exception.code))


SINFO = """\
tiger-c001|2:56:1|(null)
tiger-c002|2:56:1|(null)
tiger-c002|2:56:1|(null)
tiger-g001|2:48:1|gpu:h100:4(S:0-1)
tiger-g002|2:48:2|gpu:4
"""


class TestProbe(unittest.TestCase):

    def test_node_shapes_counts_physical_cores_and_gpus_once_per_node(self):
        self.assertEqual(glaux.node_shapes(SINFO), {(112, 0): 2, (96, 4): 2})


class TestArrays(unittest.TestCase):

    def test_slurm_seconds(self):
        for text, secs in (("30", 1800), ("30:15", 1815), ("01:30:00", 5400),
                           ("36:00:00", 129600), ("1-12", 129600),
                           ("1-12:30", 131400), ("2-00:00:01", 172801)):
            with self.subTest(time=text):
                self.assertEqual(glaux.slurm_seconds(text), secs)

    def test_groups_by_resources_and_time_within_the_stretch(self):
        jobs = [("a", "00:30:00", 1), ("a", "00:45:00", 2),
                ("b", "00:30:00", 3), ("a", "00:20:00", 4),
                ("a", "00:22:30", 5), ("a", "00:10:00", 6)]
        # a: 45 min takes 30 and 22:30 (exactly half) but not 20, which
        # opens the next array with 10 (half of 20).
        self.assertEqual(glaux.array_groups(jobs), [
            ("a", "00:45:00", [1, 2, 5]),
            ("b", "00:30:00", [3]),
            ("a", "00:20:00", [4, 6])])

    def test_every_suite_job_lands_in_one_array_of_its_shape(self):
        m = types.SimpleNamespace()
        for shape in CLUSTERS:
            m.cluster = fake_cluster(*shape)
            jobs = []
            for b in benchmarks.define(m.cluster):
                entries = [(b, s, s["label"]) for s in b["steps"]]
                key = (b["device"],) + glaux.job_shape(m, entries, b["device"])
                jobs.append((key, b["time"], b["name"]))
            groups = glaux.array_groups(jobs)
            self.assertEqual(sorted(n for _, _, g in groups for n in g),
                             sorted(n for _, _, n in jobs))
            for key, time, names in groups:
                for k, t, n in jobs:
                    if n in names:
                        with self.subTest(cores=shape[0], bench=n):
                            self.assertEqual(k, key)
                            self.assertLessEqual(
                                glaux.slurm_seconds(time),
                                glaux.ARRAY_TIME_STRETCH * glaux.slurm_seconds(t))
                            self.assertGreaterEqual(glaux.slurm_seconds(time),
                                                    glaux.slurm_seconds(t))


class TestJobScripts(unittest.TestCase):
    """Job scripts from the committed tiger files, written into a tempdir."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        ini = os.path.join(d, "user.ini")
        with open(ini, "w") as f:
            f.write("[slurm]\naccount = acct\nmail_user = me@x.edu\n"
                    "[paths]\nrun_root = %s/runs\nbuild_root = %s/builds\n"
                    % (d, d))
        patch = mock.patch.object(glaux, "USER_CONFIGS", (ini,))
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(self.tmp.cleanup)
        self.machine = glaux.Machine("tiger_spr_Intel-OneAPI-IntelMPI")

    def test_sbatch_header(self):
        h = glaux.sbatch_header(self.machine.cluster, "j", 2, 112, 1,
                                "01:00:00", "cpu", "out-%j", exclusive=False)
        self.assertIn("#SBATCH --nodes=2\n", h)
        self.assertIn("#SBATCH --account=acct\n", h)
        self.assertIn("#SBATCH --mail-user=me@x.edu\n", h)
        self.assertNotIn("--exclusive", h)
        self.assertNotIn("--gpus-per-node", h)
        h = glaux.sbatch_header(self.machine.cluster, "j", 1, 4, 16,
                                "01:00:00", "gpu", "o", gpus_per_node=4)
        self.assertIn("#SBATCH --gpus-per-node=4\n", h)
        self.assertIn("#SBATCH --gres=gpu:4\n", h)
        self.assertNotIn("--gres", glaux.sbatch_header(
            self.machine.cluster, "j", 1, 4, 1, "01:00:00", "cpu", "o",
            exclusive=False))
        self.assertIn("#SBATCH --exclusive\n", glaux.sbatch_header(
            self.machine.cluster, "j", 1, 112, 1, "01:00:00", "cpu", "o"))

    def test_sbatch_section_adds_directives_last(self):
        with open(os.path.join(self.tmp.name, "user.ini"), "a") as f:
            f.write("[sbatch]\nmem = 0\nreservation =\n"
                    "[tiger sbatch]\nqos = test\nmem = 10G\n"
                    "[della sbatch]\nqos = wrong\n")
        h = glaux.sbatch_header(glaux.Machine(
            "tiger_spr_Intel-OneAPI-IntelMPI").cluster, "j", 1, 4, 1,
            "01:00:00", "cpu", "o")
        self.assertIn("#SBATCH --mem=10G\n", h)     # cluster beats shared
        self.assertNotIn("--mem=0", h)
        self.assertIn("#SBATCH --qos=test\n", h)
        self.assertIn("#SBATCH --reservation\n", h)  # empty value: bare flag
        self.assertNotIn("wrong", h)
        self.assertTrue(h.index("--exclusive") < h.index("--qos=test"))

    def test_step_command_leaves_out_what_the_job_already_asks_for(self):
        b = next(b for b in self.machine.benchmarks()
                 if b["name"] == "athena-mhd-node")
        full, one = b["steps"][-1], b["steps"][0]
        cmd = glaux.step_command(self.machine, b, full, "none", "x",
                                 job=(1, 112))
        self.assertEqual(cmd[:2], ["srun", glaux.os.path.join(
            self.machine.build_dir(b["code"], b["build"]), "athena")])
        self.assertNotIn("env", cmd)
        cmd = glaux.step_command(self.machine, b, one, "none", "x",
                                 job=(1, 112))
        self.assertEqual(cmd[:3], ["srun", "--ntasks=1",
                                   "--ntasks-per-node=1"])
        # Without a job shape (`list -v`) every flag is spelled out.
        cmd = glaux.step_command(self.machine, b, full, "none", "x")
        self.assertIn("--nodes=1", cmd)
        self.assertIn("--ntasks=112", cmd)

    def test_submit_dry_run_writes_scripts_and_submits_nothing(self):
        args = types.SimpleNamespace(
            machine=["tiger_spr_Intel-OneAPI-IntelMPI"], bench=None, device=None,
            dry_run=True, build_mode=None, profiler="none",
            profile_steps="last", time=None, rebuild=False, no_build=False,
            verify=False)
        out = io.StringIO()
        with mock.patch("sys.stdout", out), \
                mock.patch.object(glaux.subprocess, "call") as call, \
                mock.patch.object(glaux.subprocess, "check_output") as chk:
            glaux.cmd_submit(args)
        call.assert_not_called()
        chk.assert_not_called()
        self.assertIn("[dry-run] sbatch", out.getvalue())
        runs = os.path.join(self.tmp.name, "runs", self.machine.name)
        jobs = glob.glob(os.path.join(runs, "*", "*", "job.sh"))
        self.assertTrue(jobs)
        arrays = glob.glob(os.path.join(runs, "arrays", "*", "*.sh"))
        self.assertTrue(arrays)
        with open(arrays[0]) as f:
            self.assertIn("#SBATCH --array=0-", f.read())

    def failing_submit(self, keep_going):
        """cmd_submit with every build failing; returns (exit code, sbatch
        calls, number of builds tried)."""
        args = types.SimpleNamespace(
            machine=["tiger_spr_Intel-OneAPI-IntelMPI"], bench=None, device=None,
            dry_run=False, build_mode="login", profiler="none",
            profile_steps="last", time=None, rebuild=True, no_build=False,
            verify=False, keep_going=keep_going)
        code = 0
        with mock.patch("sys.stdout", io.StringIO()), \
                mock.patch.object(glaux, "build_here",
                                  return_value=glaux.BUILD_FAILED) as bh, \
                mock.patch.object(glaux, "sbatch") as sb:
            try:
                glaux.cmd_submit(args)
            except SystemExit as e:
                code = e.code
        return code, sb.call_count, bh.call_count

    def test_failed_build_stops_submit(self):
        code, nsbatch, nbuilds = self.failing_submit(keep_going=False)
        self.assertIn("--keep-going", str(code))
        self.assertEqual(nsbatch, 0)
        self.assertEqual(nbuilds, 1)

    def test_keep_going_tries_every_build_then_exits_1(self):
        code, nsbatch, nbuilds = self.failing_submit(keep_going=True)
        self.assertEqual(code, 1)
        self.assertEqual(nsbatch, 0)
        self.assertGreater(nbuilds, 1)

    def test_verify_dry_run_writes_one_job_per_device(self):
        args = types.SimpleNamespace(
            machine=["tiger_spr_Intel-OneAPI-IntelMPI"], bench=None,
            device="cpu", dry_run=True, build_mode=None, time=None,
            rebuild=False, no_build=True, verify=True)
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            glaux.cmd_submit(args)
        runs = os.path.join(self.tmp.name, "runs", self.machine.name)
        self.assertEqual(
            sorted(os.path.basename(p)
                   for p in glob.glob(os.path.join(runs, "*"))),
            ["verify-cpu", "verify-report"])
        self.assertIn("--dependency=afterany:DRYRUN", out.getvalue())
        report = glob.glob(os.path.join(runs, "verify-report", "*",
                                        "report.sh"))[0]
        with open(report) as f:
            self.assertIn("glaux.py collect --verify " + self.machine.name,
                          f.read())

    def test_verify_no_report_queues_only_the_checks(self):
        args = types.SimpleNamespace(
            machine=["tiger_spr_Intel-OneAPI-IntelMPI"], bench=None,
            device="cpu", dry_run=True, build_mode=None, time=None,
            rebuild=False, no_build=True, verify=True, no_report=True)
        with mock.patch("sys.stdout", io.StringIO()):
            glaux.cmd_submit(args)
        runs = os.path.join(self.tmp.name, "runs", self.machine.name)
        self.assertEqual(
            [os.path.basename(p) for p in glob.glob(os.path.join(runs, "*"))],
            ["verify-cpu"])

    def test_debug_builds_go_to_their_own_directories(self):
        m = self.machine
        release = m.build_dir("athena", "blast")
        cmd = glaux.build_command(m, "athena", "blast")
        self.assertNotIn("-debug", cmd)
        m.debug = True
        self.assertEqual(m.build_dir("athena", "blast"), release + "-debug")
        cmd = glaux.build_command(m, "athena", "blast")
        self.assertIn("-debug", cmd)
        self.assertEqual(cmd[2], release + "-debug")
        cmd = glaux.build_command(m, "athenak", "cpu")
        self.assertEqual(cmd[-1], "-DCMAKE_BUILD_TYPE=Debug")
        self.assertTrue(cmd[2].endswith("athenak-cpu-debug"))

    def test_debug_flag_reaches_the_machines_and_the_job(self):
        args = types.SimpleNamespace(
            machine=["tiger_spr_Intel-OneAPI-IntelMPI"], bench=["athena-mhd-node"],
            device=None, dry_run=True, build_mode=None, profiler="none",
            profile_steps="last", time=None, rebuild=False, no_build=True,
            verify=False, debug=True)
        self.assertTrue(all(m.debug for m in glaux.selected_machines(args)))
        with mock.patch("sys.stdout", io.StringIO()):
            glaux.cmd_submit(args)
        runs = os.path.join(self.tmp.name, "runs", self.machine.name)
        jobs = glob.glob(os.path.join(runs, "athena-mhd-node", "*-debug",
                                      "job.sh"))
        self.assertEqual(len(jobs), 1)
        with open(jobs[0]) as f:
            self.assertIn("athena-linwave-debug/athena", f.read())

    def test_the_build_and_submit_commands_have_a_debug_option(self):
        for cmd in ("build", "submit", "setup"):
            with mock.patch.object(glaux, "cmd_" + cmd) as fn, \
                    mock.patch.object(sys, "argv", ["glaux.py", cmd,
                                                    "--debug"]):
                glaux.main()
            self.assertTrue(fn.call_args[0][0].debug, cmd)


def row(machine, run, step, zcps):
    r = dict.fromkeys(glaux.FIELDS, "")
    r.update(cluster="c", machine=machine, bench="b", run=run, step=step,
             zcps=zcps)
    return r


class TestOneEnvFileForCpuAndGpu(unittest.TestCase):
    """stellar's one toolchain for CPU and GPU: modules_cpu and modules_gpu."""

    MACHINE = "stellar_a100_NVHPC-OpenMPI"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ini = os.path.join(self.tmp.name, "user.ini")
        patch = mock.patch.object(glaux, "USER_CONFIGS", (self.ini,))
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(self.tmp.cleanup)
        self.use_ini()

    def use_ini(self, extra=""):
        """Write user.ini (with `extra` lines, e.g. a stellar override) and
        make the machine from it."""
        d = self.tmp.name
        with open(self.ini, "w") as f:
            f.write("[paths]\nrun_root = %s/runs\nbuild_root = %s/builds\n"
                    "%s" % (d, d, extra))
        self.machine = glaux.Machine(self.MACHINE)

    GPU_BUILDS_AS_JOBS = "[stellar slurm]\nbuild_mode_gpu = job\n"

    def test_the_old_cuda_machine_is_gone(self):
        self.assertNotIn("stellar_NVHPC-CUDA_OpenMPI-4.1.8",
                         glaux.known_machines())

    def test_each_device_reads_its_own_flags(self):
        m = self.machine
        self.assertTrue(m.vars["ATHENA_CONFIGURE_FLAGS"])
        self.assertTrue(m.vars["ATHENAK_CPU_CMAKE_FLAGS"])
        self.assertEqual(m.vars["ATHENAK_GPU_CMAKE_FLAGS"], "")
        self.assertTrue(m.gpu_vars["ATHENAK_GPU_CMAKE_FLAGS"])

    def test_can_build_per_device(self):
        m = self.machine
        self.assertTrue(m.can_build("athena", "blast"))
        self.assertTrue(m.can_build("athenak", "cpu"))
        self.assertTrue(m.can_build("athenak", "gpu"))
        self.assertTrue({b["device"] for b in glaux.select(
            m, types.SimpleNamespace(bench=None, device=None))} >= {"cpu", "gpu"})

    def test_athena_is_never_selected_for_gpu(self):
        gpu = glaux.select(self.machine, types.SimpleNamespace(
            bench=None, device="gpu"))
        self.assertTrue(gpu)
        self.assertEqual({b["code"] for b in gpu}, {"athenak"})

    def test_stellar_builds_everything_on_the_login_node(self):
        m = self.machine
        args = types.SimpleNamespace(build_mode=None)
        for device in ("cpu", "gpu", None):
            self.assertEqual(glaux.build_mode(m, args, device), "login")

    def test_build_mode_per_device(self):
        self.use_ini(self.GPU_BUILDS_AS_JOBS)
        m = self.machine
        args = types.SimpleNamespace(build_mode=None)
        self.assertEqual(glaux.build_mode(m, args, "cpu"), "login")
        self.assertEqual(glaux.build_mode(m, args, "gpu"), "job")
        self.assertEqual(glaux.build_mode(m, args), "login")
        args = types.SimpleNamespace(build_mode="job")
        self.assertEqual(glaux.build_mode(m, args, "cpu"), "job")
        args = types.SimpleNamespace(build_mode="login")
        self.assertEqual(glaux.build_mode(m, args, "gpu"), "login")

    def test_build_mode_falls_back_to_the_cluster_setting(self):
        m = glaux.Machine("tiger_spr_Intel-OneAPI-IntelMPI")
        args = types.SimpleNamespace(build_mode=None)
        self.assertEqual(glaux.build_mode(m, args, "gpu"), "login")

    def dry_run(self):
        args = types.SimpleNamespace(
            machine=[self.MACHINE], bench=None, device=None, dry_run=True,
            build_mode=None, profiler="none", profile_steps="last", time=None,
            rebuild=False, no_build=False, verify=False)
        out = io.StringIO()
        with mock.patch("sys.stdout", out), \
                mock.patch.object(glaux.subprocess, "call") as call, \
                mock.patch.object(glaux.subprocess, "check_output") as chk:
            glaux.cmd_submit(args)
        call.assert_not_called()
        chk.assert_not_called()
        return out.getvalue()

    def text(self, pattern):
        paths = glob.glob(os.path.join(self.tmp.name, pattern), recursive=True)
        self.assertTrue(paths, pattern)
        with open(paths[0]) as f:
            return f.read()

    def test_one_dry_run_submit_builds_everything_on_the_login_node(self):
        out = self.dry_run()
        self.assertIn("build athena-blast here", out)
        self.assertIn("build athenak-cpu here", out)
        self.assertIn("build athenak-gpu here", out)
        self.assertIn("build athenak-gpu-blast here", out)
        self.assertNotIn("submitted job", out)
        self.assertNotIn("--dependency", out)

    def test_one_dry_run_submit_covers_cpu_and_gpu(self):
        self.dry_run()
        cpu = self.text("runs/%s/athena-mhd-node/*/job.sh" % self.MACHINE)
        gpu = self.text("runs/%s/athenak-gpu-node/*/job.sh" % self.MACHINE)
        self.assertIn("export GLAUX_GPU_ENABLED=0\nmodule purge\n"
                      "module load nvhpc/22.5\n", cpu)
        self.assertIn("export GLAUX_GPU_ENABLED=1\nmodule purge\n"
                      "module load nvhpc/24.5\n", gpu)
        self.assertNotIn("nvhpc/24.5", cpu)
        self.assertNotIn("nvhpc/22.5", gpu)
        for h in ("#SBATCH --gres=gpu:2\n", "#SBATCH --gpus-per-node=2\n"):
            self.assertIn(h, gpu)
            self.assertNotIn(h, cpu)

    def test_gpu_builds_as_jobs_when_a_user_asks_for_it(self):
        self.use_ini(self.GPU_BUILDS_AS_JOBS)
        out = self.dry_run()
        # CPU builds run here, GPU builds are Slurm jobs the GPU runs wait on.
        self.assertIn("build athenak-cpu here", out)
        self.assertIn("build athenak-gpu: submitted job", out)
        self.assertIn("--dependency=afterok:DRYRUN", out)
        build = self.text("builds/%s/athenak-gpu/build.sh" % self.MACHINE)
        self.assertIn("#SBATCH --gres=gpu:1\n", build)
        self.assertIn("build_athenak.sh", build)

    def test_verify_jobs_set_the_toggle_per_device(self):
        args = types.SimpleNamespace(
            machine=[self.MACHINE], bench=None, device=None, dry_run=True,
            build_mode=None, time=None, rebuild=False, no_build=True,
            verify=True, no_report=True)
        with mock.patch("sys.stdout", io.StringIO()):
            glaux.cmd_submit(args)
        self.assertIn("export GLAUX_GPU_ENABLED=0\n", self.text(
            "runs/%s/verify-cpu/*/job.sh" % self.MACHINE))
        self.assertIn("export GLAUX_GPU_ENABLED=1\n", self.text(
            "runs/%s/verify-gpu/*/job.sh" % self.MACHINE))


class TestBuildScripts(unittest.TestCase):
    """The build scripts set the toggle before sourcing the setup file."""

    def run_script(self, script, *args):
        """Run a build script up to its failure on a fake setup file that
        records the toggle; returns that record."""
        with tempfile.TemporaryDirectory() as d:
            env_file = os.path.join(d, "setup.sh")
            record = os.path.join(d, "record")
            with open(env_file, "w") as f:
                f.write('echo "$GLAUX_GPU_ENABLED" > %s\n'
                        'export ATHENAK_CPU_CMAKE_FLAGS=\n'
                        'export ATHENAK_GPU_CMAKE_FLAGS=\n' % record)
            env = dict(os.environ, GLAUX_GPU_ENABLED="stale")
            subprocess.call(
                [os.path.join(REPO, "scripts", script), env_file,
                 os.path.join(d, "dest")] + list(args), env=env,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with open(record) as f:
                return f.read().strip()

    def test_athenak_script_sets_it_from_the_device(self):
        self.assertEqual(self.run_script("build_athenak.sh", "cpu"), "0")
        self.assertEqual(self.run_script("build_athenak.sh", "gpu"), "1")

    def test_athena_script_forces_cpu(self):
        # It stops at `make`, which is fine: only the toggle is checked.
        self.assertEqual(self.run_script("build_athena.sh", "--prob=x"), "0")


class TestClean(unittest.TestCase):
    """`clean` against a fake build_root in a tempdir."""

    MACHINE = "stellar_a100_NVHPC-OpenMPI"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        self.builds = os.path.join(d, "builds")
        ini = os.path.join(d, "user.ini")
        with open(ini, "w") as f:
            f.write("[paths]\nrun_root = %s/runs\nbuild_root = %s\n"
                    % (d, self.builds))
        patch = mock.patch.object(glaux, "USER_CONFIGS", (ini,))
        patch.start()
        self.addCleanup(patch.stop)
        self.addCleanup(self.tmp.cleanup)
        for machine, variants in ((self.MACHINE, ("athena-blast", "athenak-cpu",
                                                  "athenak-gpu", "athenak-old")),
                                  ("stellar_NVHPC-CUDA_OpenMPI-4.1.8",
                                   ("athenak-gpu",)),
                                  ("stellarai_GCC-CUDA_OpenMPI",
                                   ("athenak-gpu",)),
                                  ("tiger_spr_Intel-OneAPI-IntelMPI",
                                   ("athenak-cpu",))):
            for v in variants:
                os.makedirs(os.path.join(self.builds, machine, v))
                with open(os.path.join(self.builds, machine, v, "x"), "w") as f:
                    f.write("data")

    def left(self):
        return sorted("%s/%s" % (m, v)
                      for m in os.listdir(self.builds)
                      for v in os.listdir(os.path.join(self.builds, m)))

    def clean(self, machine=None, **kw):
        args = types.SimpleNamespace(
            machine=[machine or self.MACHINE], bench=None, device=None,
            dry_run=False, orphans=False, yes=True)
        vars(args).update(kw)
        out = io.StringIO()
        with mock.patch("sys.stdout", out), \
                mock.patch.object(glaux, "job_active", return_value=False):
            glaux.cmd_clean(args)
        return out.getvalue()

    def test_dry_run_lists_and_removes_nothing(self):
        before = self.left()
        out = self.clean(dry_run=True)
        self.assertIn("athenak-gpu", out)
        self.assertIn("[dry-run]", out)
        self.assertEqual(self.left(), before)

    def test_removes_every_build_of_the_machine_and_only_that_machine(self):
        self.clean()
        self.assertEqual(self.left(), [
            "stellar_NVHPC-CUDA_OpenMPI-4.1.8/athenak-gpu",
            "stellarai_GCC-CUDA_OpenMPI/athenak-gpu",
            "tiger_spr_Intel-OneAPI-IntelMPI/athenak-cpu"])

    def test_device_keeps_the_other_device_and_unknown_variants(self):
        self.clean(device="gpu")
        left = [x for x in self.left() if x.startswith(self.MACHINE)]
        self.assertEqual(left, [self.MACHINE + "/athena-blast",
                                self.MACHINE + "/athenak-cpu",
                                self.MACHINE + "/athenak-old"])

    def test_bench_removes_only_the_builds_those_benchmarks_use(self):
        self.clean(bench=["athenak-gpu-node"])
        left = [x.split("/")[1] for x in self.left()
                if x.startswith(self.MACHINE)]
        self.assertEqual(left, ["athena-blast", "athenak-cpu", "athenak-old"])

    def test_orphans_are_the_clusters_dirs_without_a_machine(self):
        out = self.clean(orphans=True)
        self.assertIn("stellar_NVHPC-CUDA_OpenMPI-4.1.8", out)
        # stellarai and tiger are other clusters' (their machines exist).
        self.assertEqual(self.left(), [
            "stellarai_GCC-CUDA_OpenMPI/athenak-gpu",
            "tiger_spr_Intel-OneAPI-IntelMPI/athenak-cpu"])

    def test_orphans_cannot_be_combined_with_a_filter(self):
        with self.assertRaises(SystemExit):
            self.clean(orphans=True, device="gpu")

    def test_a_build_with_an_active_job_is_skipped(self):
        job = os.path.join(self.builds, self.MACHINE, "athenak-gpu",
                           "build_jobid")
        with open(job, "w") as f:
            f.write("123\n")
        args = types.SimpleNamespace(
            machine=[self.MACHINE], bench=None, device=None, dry_run=False,
            orphans=False, yes=True)
        with mock.patch("sys.stdout", io.StringIO()) as out, \
                mock.patch.object(glaux, "job_active", return_value=True):
            glaux.cmd_clean(args)
        self.assertIn("build job 123 is still active", out.getvalue())
        self.assertIn(self.MACHINE + "/athenak-gpu", self.left())
        self.assertNotIn(self.MACHINE + "/athenak-cpu", self.left())

    def test_without_a_terminal_it_refuses_unless_told(self):
        before = self.left()
        with mock.patch("sys.stdin.isatty", return_value=False), self.assertRaises(SystemExit) as e:
            self.clean(yes=False)
        self.assertIn("--yes", str(e.exception.code))
        self.assertEqual(self.left(), before)

    def test_nothing_to_remove(self):
        out = self.clean(machine="tiger_spr_Intel-OneAPI-IntelMPI", device="gpu")
        self.assertIn("No builds to remove", out)

    def test_sizes_are_human_readable(self):
        self.assertEqual(glaux.human_size(512), "512 B")
        self.assertEqual(glaux.human_size(1500), "1.5 kB")
        self.assertEqual(glaux.human_size(3 * 10 ** 9), "3.0 GB")


class TestWriteCsv(unittest.TestCase):

    def read(self, path):
        with open(path, newline="") as f:
            return [(r["machine"], r["run"], r["step"], r["zcps"])
                    for r in csv.DictReader(f)]

    def test_merge_keeps_other_rows_and_replaces_matching_ones(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "c.csv")
            glaux.write_csv(path, [row("intel", "r1", "n001", "1"),
                                   row("intel", "r1", "n002", "2"),
                                   row("gcc", "r1", "n001", "3")])
            kept = glaux.write_csv(path, [row("intel", "r1", "n002", "20"),
                                          row("intel", "r2", "n001", "4")],
                                   merge=True)
            self.assertEqual(kept, 2)
            self.assertEqual(self.read(path), [
                ("gcc", "r1", "n001", "3"),
                ("intel", "r1", "n001", "1"),
                ("intel", "r1", "n002", "20"),
                ("intel", "r2", "n001", "4")])

    def test_without_merge_the_file_is_replaced(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "c.csv")
            glaux.write_csv(path, [row("gcc", "r1", "n001", "3")])
            glaux.write_csv(path, [row("intel", "r1", "n001", "1")])
            self.assertEqual(self.read(path), [("intel", "r1", "n001", "1")])


class TestFailureExcerpt(unittest.TestCase):
    WARN = (('"src/mesh/meshblock.cpp", line 608: warning: statement is '
             'unreachable [code_is_unreachable]\n'), "      return;\n")

    def test_error_found_above_trailing_warnings(self):
        lines = (["g++ -c a.cpp\n",
                  '"src/a.cpp", line 3: error: identifier "x" is undefined\n',
                  "make: *** [obj/a.o] Error 2\n",
                  "make: *** Waiting for unfinished jobs....\n"]
                 + list(self.WARN) * 20)
        out = glaux.failure_excerpt(lines)
        self.assertIn('line 3: error: identifier "x" is undefined', out)
        self.assertIn("[obj/a.o] Error 2", out)
        self.assertNotIn("Waiting for unfinished", out)
        # The tail is short, so the warnings do not bury the error.
        self.assertEqual(out.count("warning:"), 2)

    def test_error_count_is_capped(self):
        lines = ["x.c:%d: error: bad\n" % i for i in range(25)]
        out = glaux.failure_excerpt(lines)
        self.assertIn("... (15 more)", out)

    def test_no_error_lines_falls_back_to_tail(self):
        lines = ["line %d\n" % i for i in range(40)]
        out = glaux.failure_excerpt(lines)
        self.assertIn("line 39", out)
        self.assertIn("line 25", out)
        self.assertNotIn("line 24", out)


class TestDeprecatedStub(unittest.TestCase):
    """bench.py, the old name, warns and then runs glaux.py."""

    def run_stub(self, *args):
        # The older spelling of these arguments is deliberate: this runs on 3.6.
        return subprocess.run(  # noqa: UP022
            [sys.executable, os.path.join(REPO, "bench.py")] + list(args),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
            universal_newlines=True,  # noqa: UP021
            cwd=tempfile.gettempdir(),
            env=dict(os.environ, GLAUX_PLAIN="1"))

    def test_warns_and_runs_glaux(self):
        r = self.run_stub("--help")
        self.assertEqual(r.returncode, 0)
        self.assertIn("deprecated", r.stderr)
        self.assertIn("glaux.py", r.stderr)
        self.assertIn("usage: glaux.py", r.stdout)
        self.assertNotIn("deprecated", r.stdout)

    def test_passes_the_exit_status_on(self):
        r = self.run_stub("no-such-command")
        self.assertEqual(r.returncode, 2)
        self.assertIn("deprecated", r.stderr)


if __name__ == "__main__":
    unittest.main()
