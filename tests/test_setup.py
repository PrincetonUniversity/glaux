"""Checks for setup_wizard.py that need no cluster.

    python3 -m unittest discover tests
"""

import glob
import io
import os
import shutil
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

import glaux
import setup_wizard as sw
import ui


def fake_which(*names):
    """A `which` that finds exactly these programs, in /usr/bin."""
    return lambda name: "/usr/bin/" + name if name in names else None


def no_call(argv):
    """The default terminal command runner in tests: fail at once rather
    than open a real editor or run git (e.g. when the answers get out of
    step with the questions)."""
    raise AssertionError("unexpected command: %s" % " ".join(argv))


SUBMODULE_FILES = ("codes/athena/configure.py",
                   "codes/athenak/CMakeLists.txt",
                   "codes/athenak/kokkos/CMakeLists.txt")


def quiet():
    """Silence stdout and stderr."""
    return mock.patch.multiple("sys", stdout=io.StringIO(),
                               stderr=io.StringIO())


class TestEditors(unittest.TestCase):

    def labels(self, env, *names):
        return [label for label, _ in sw.editor_choices(env,
                                                        fake_which(*names))]

    def test_order_and_fallbacks(self):
        self.assertEqual(
            self.labels({}, "vi", "nvim", "pico", "code", "emacs"),
            ["vi (no vim)", "neovim", "pico (no nano)", "VS Code", "emacs",
             sw.OTHER])
        self.assertEqual(self.labels({}, "vim", "vi", "nano"),
                         ["vim", "nano", sw.OTHER])

    def test_editor_variable_comes_first_once(self):
        self.assertEqual(self.labels({"EDITOR": "nano -w"}, "vim", "nano"),
                         ["nano -w ($EDITOR)", "vim", sw.OTHER])
        self.assertEqual(self.labels({"EDITOR": "nosuch"}, "vim"),
                         ["vim", sw.OTHER])

    def test_code_waits(self):
        choices = dict(sw.editor_choices({"EDITOR": "code"},
                                         fake_which("code")))
        self.assertEqual(choices["code --wait ($EDITOR)"], ["code", "--wait"])

    def test_emacs_users_are_offered_vim(self):
        ctx = sw.Context(types.SimpleNamespace(), env={},
                         which=fake_which("vim", "emacs"), interactive=True)
        with mock.patch.object(ui, "_input", side_effect=["2", "y"]), \
                quiet():
            self.assertEqual(ctx.pick_editor(), ["vim"])
        with mock.patch.object(ui, "_input", side_effect=["2", ""]), \
                quiet():
            self.assertEqual(ctx.pick_editor(), ["emacs"])

    def test_other_editor_must_exist(self):
        ctx = sw.Context(types.SimpleNamespace(), env={},
                         which=fake_which("ed"), interactive=True)
        with mock.patch.object(ui, "_input",
                               side_effect=["1", "nosuch", "1", "ed -p:"]), \
                quiet():
            self.assertEqual(ctx.pick_editor(), ["ed", "-p:"])


class TestUserIni(unittest.TestCase):

    def example(self):
        with open(os.path.join(REPO, "user.ini.example")) as f:
            return f.read()

    def test_fills_in_account_and_mail(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "user.ini")
            with open(path, "w") as f:
                f.write(sw.user_ini_text(self.example(), "tiger", "grp",
                                         "me@princeton.edu"))
            cfg = glaux.read_ini(path)
            self.assertEqual(cfg["tiger slurm"]["account"], "grp")
            self.assertEqual(cfg["slurm"]["mail_user"], "me@princeton.edu")
            self.assertEqual(sw.user_ini_problems(path), [])

    def test_blank_answers_leave_settings_commented_out(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "user.ini")
            with open(path, "w") as f:
                f.write(sw.user_ini_text(self.example(), "tiger"))
            cfg = glaux.read_ini(path)
            self.assertFalse(cfg.has_section("tiger slurm"))
            self.assertFalse(cfg.has_option("slurm", "mail_user"))
            self.assertEqual(sw.user_ini_problems(path), [])

    def test_problems(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "user.ini")
            with open(path, "w") as f:
                f.write("[slurm]\nmail_user = you@example.edu\n"
                        "[c slurm]\naccount = <slurm-account>\n")
            self.assertEqual(len(sw.user_ini_problems(path)), 2)
            with open(path, "w") as f:
                f.write("no section\n")
            self.assertIn("does not parse", sw.user_ini_problems(path)[0])


class TestInferCluster(unittest.TestCase):

    def test_hostnames(self):
        for host, name in (("stellar-ai-login1", "stellarai"),
                           ("stellarai.princeton.edu", "stellarai"),
                           ("sai-vis1", "stellarai"),
                           ("login1.sai.princeton.edu", "stellarai"),
                           ("stellar-intel.princeton.edu", "stellar"),
                           ("stellar-amd", "stellar"),
                           ("della-gpu.princeton.edu", "della"),
                           ("della8", "della"), ("della9", "della"),
                           ("tiger3", "tiger"),
                           ("tiger-secure", "tiger-secure"),
                           ("della-secure.princeton.edu", "della-secure"),
                           ("stellar-secure-login1", "stellar-secure"),
                           ("adroit5", "adroit"), ("citadel-login1", "citadel"),
                           ("mymac.local", None), ("saint", None),
                           ("mosaic", None), ("", None)):
            with self.subTest(host=host):
                self.assertEqual(sw.infer_cluster({}, host)[0], name)

    def test_slurm_names_win_over_the_hostname(self):
        conf = [("/etc/slurm/slurm.conf", "# x\nClusterName=tiger3\n")]
        self.assertEqual(sw.infer_cluster({}, "della8", conf)[0], "tiger")
        self.assertEqual(sw.infer_cluster({"SLURM_CLUSTER_NAME": "adroit"},
                                          "della8", conf)[0], "adroit")
        scontrol = [("scontrol", "ClusterName             = My_Cluster\n")]
        self.assertEqual(sw.infer_cluster({}, "x", scontrol)[0], "my-cluster")

    def test_secure_hostname_beats_the_base_slurm_name(self):
        conf = [("/etc/slurm/slurm.conf", "ClusterName=della\n")]
        self.assertEqual(sw.infer_cluster({}, "della-secure", conf)[0],
                         "della-secure")
        self.assertEqual(sw.infer_cluster({}, "della9", conf)[0], "della")

    def test_canonical_names(self):
        self.assertEqual(sw.canonical("Stellar-AI"), "stellarai")
        self.assertEqual(sw.canonical("sai"), "stellarai")
        self.assertEqual(sw.canonical(" della "), "della")


SINFO = """\
della-r1c1|2:56:1|(null)|cpu*
della-r1c2|2:56:1|(null)|cpu*
della-r1c2|2:56:1|(null)|all
della-old|2:16:1|(null)|cpu*
della-g1|2:48:1|gpu:h100:4(S:0-1)|gpu
della-g2|2:48:1|gpu:h100:4(S:0-1)|gpu
della-g3|2:32:1|gpu:a100:2|gpu
"""


class TestClusterFile(unittest.TestCase):

    def test_sinfo_nodes(self):
        nodes = glaux.sinfo_nodes(SINFO)
        self.assertEqual(nodes["della-r1c2"], (112, 0, "", {"cpu*", "all"}))
        self.assertEqual(nodes["della-g3"], (64, 2, "a100", {"gpu"}))

    def test_values_from_the_most_common_shapes(self):
        values = sw.cluster_values(glaux.sinfo_nodes(SINFO))
        self.assertEqual(values, {
            ("node:cpu", "cores_per_node"): 112,
            ("node:gpu", "gpus_per_node"): 4,
            ("node:gpu", "cores_per_node"): 96, ("gpu", "type"): "h100",
            ("node:gpu", "partition"): "gpu"})

    def test_gpus_in_the_default_partition_need_none(self):
        text = "n1|2:32:1|(null)|all*\ng1|2:32:1|gpu:4|all*\n"
        values = sw.cluster_values(glaux.sinfo_nodes(text))
        self.assertEqual(values[("node:gpu", "partition")], "")
        self.assertEqual(values[("gpu", "type")], "")

    def test_no_gpus(self):
        values = sw.cluster_values(glaux.sinfo_nodes("n|1:8:2|(null)|a*\n"))
        self.assertEqual(values, {("node:cpu", "cores_per_node"): 8,
                                  ("node:gpu", "gpus_per_node"): 0})

    def test_set_ini_values_keeps_comments(self):
        text = ("[a]\nk = 1        # note\nempty =\n[b]\nk = 1\n")
        out = sw.set_ini_values(text, {("a", "k"): 112, ("a", "empty"): "x",
                                       ("b", "nosuch"): 3})
        self.assertEqual(out, "[a]\nk = 112      # note\nempty = x\n"
                              "[b]\nk = 1\n")

    def test_generated_file_reads_back(self):
        with open(os.path.join(REPO, "machines", "TEMPLATE.cluster")) as f:
            template = f.read()
        values = sw.cluster_values(glaux.sinfo_nodes(SINFO))
        values.pop(("gpu", "type"))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "testcluster.cluster")
            with open(path, "w") as f:
                f.write(sw.cluster_file_text(template, "testcluster", values))
            cfg = glaux.read_ini(path)
            self.assertEqual(cfg.getint("node:cpu", "cores_per_node"), 112)
            self.assertEqual(cfg.getint("node:gpu", "cores_per_node"), 96)
            self.assertEqual(cfg.getint("node:gpu", "gpus_per_node"), 4)
            self.assertEqual(cfg.get("node:gpu", "partition"), "gpu")
            self.assertEqual(cfg.get("node:gpu", "cpu_node"), "cpu")
            self.assertFalse(glaux.node_sections(cfg, "toolchain"))
            self.assertEqual(sw.cluster_problems(path), [])

    def test_a_cluster_without_gpus_gets_no_gpu_node_type(self):
        with open(os.path.join(REPO, "machines", "TEMPLATE.cluster")) as f:
            template = f.read()
        values = sw.cluster_values(glaux.sinfo_nodes("n|1:8:2|(null)|a*\n"))
        text = sw.cluster_file_text(template, "testcluster", values)
        self.assertNotIn("[node:gpu]", text)
        self.assertIn("cores_per_node = 8", text)
        self.assertNotIn("[paths]\n[paths]", text)
        self.assertIn("[paths]", text)

    def test_the_template_parses_and_its_example_toolchain_is_removable(self):
        with open(os.path.join(REPO, "machines", "TEMPLATE.cluster")) as f:
            template = f.read()
        cfg = glaux.read_ini(os.path.join(REPO, "machines",
                                          "TEMPLATE.cluster"))
        self.assertEqual(list(glaux.node_sections(cfg, "toolchain")),
                         ["GCC-OpenMPI"])
        example = sw.example_toolchain(template, "x")
        self.assertTrue(example.startswith("[toolchain:GCC-OpenMPI]"))
        self.assertNotIn(">>>", example)
        self.assertNotIn("[toolchain:GCC-OpenMPI]",
                         sw.cluster_file_text(template, "x", {}))

    def test_add_toolchain_goes_before_paths(self):
        out = sw.add_toolchain("[node:a]\n\n[paths]\n# x\n",
                               "[toolchain:T]\nnodes = a\n")
        self.assertEqual(out, "[node:a]\n\n[toolchain:T]\nnodes = a\n\n"
                              "[paths]\n# x\n")

    def test_problems_name_unknown_nodes_and_empty_toolchains(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.cluster")
            with open(path, "w") as f:
                f.write("[node:a]\ncores_per_node = 4\n"
                        "[toolchain:T]\nnodes = b\n")
            out = sw.cluster_problems(path)
        self.assertEqual(len(out), 2)
        self.assertIn("unknown node b", out[0])
        self.assertIn("no build flags", out[1])

    def test_parse_accounts(self):
        self.assertEqual(sw.parse_accounts("b|\na|\nb|\n\n"), ["b", "a"])


# Real `module avail` output (Tcl Environment Modules) from della9,
# trimmed to a few sections: `module -t avail` and plain `module avail`.
FIXTURES = os.path.join(REPO, "tests", "fixtures")
DELLA_TERSE = os.path.join(FIXTURES, "della", "avail-terse.txt")
DELLA_COLUMNS = os.path.join(FIXTURES, "della", "avail-columns.txt")


def della_modules(path=DELLA_TERSE):
    with open(path) as f:
        return sw.parse_module_avail(f.read())


# SYNTHETIC Lmod output, written by hand in Lmod's column format (with
# (D)/(L,D) markers and its footer); no PRC cluster runs Lmod.  No
# CUDA-aware MPI here, so GPU builds add cudatoolkit separately.
LMOD_COLUMNS = """
----------------------------- /usr/licensed/modulefiles -----------------------------
   anaconda3/2024.6         intel-mpi/oneapi/2021.15 (D)    openmpi/gcc/4.1.6 (L,D)
   cudatoolkit/12.6         intel-mpi/oneapi/2021.13        hdf5/oneapi-2024.2/intel-mpi/1.14.4
   intel-oneapi/2024.2      intel/2024.2                    gcc-toolset/14
   hdf5/gcc/openmpi-4.1.6/1.14.4    openmpi/gcc/4.1.8       intel/2025.0

  Where:
   L:  Module is loaded
   D:  Default Module

If the avail list is too long consider trying:
"module --default avail" or "ml -d av" to just list the default modules.
"""

ONEAPI = ["intel-oneapi/2024.2", "intel/2024.2"]

# Every MPI module on della: (name, modules, cxx, mpicxx, HDF5, CUDA), or
# None where setup skips it.
# Every MPI module on della: (name, modules, cxx, mpicxx, HDF5, CUDA).
# Names end in the MPI version.
DELLA_TOOLCHAINS = {
    "openmpi/gcc/4.1.6": (
        "GCC_OpenMPI-4.1.6", ["openmpi/gcc/4.1.6",
                              "hdf5/gcc/openmpi-4.1.6/1.14.4"],
        "g++", "mpicxx", True, None),
    "openmpi/gcc/4.1.8": (
        "GCC_OpenMPI-4.1.8", ["openmpi/gcc/4.1.8"], "g++", "mpicxx", False,
        None),
    "openmpi/oneapi-2024.2/4.1.6": (
        "Intel-OneAPI_OpenMPI-4.1.6", ONEAPI + [
            "openmpi/oneapi-2024.2/4.1.6",
            "hdf5/oneapi-2024.2/openmpi-4.1.6/1.14.4"],
        "icpx", "mpicxx", True, None),
    "openmpi/aocc-5.0.0/4.1.6": (
        "AOCC_OpenMPI-4.1.6", ["aocc/5.0.0", "openmpi/aocc-5.0.0/4.1.6",
                               "hdf5/aocc-5.0.0/openmpi-4.1.6/1.14.4"],
        "aocc", "mpicxx", True, None),
    "openmpi/intel-classic-2023.2.3/4.1.6": (
        "Intel-Classic_OpenMPI-4.1.6", ["intel-classic/2023.2.3",
                                        "openmpi/intel-classic-2023.2.3/4.1.6"],
        "icpc", "mpicxx", False, None),
    "openmpi/nvhpc-24.11/4.1.6": (
        "NVHPC_OpenMPI-4.1.6", ["nvhpc/24.11", "openmpi/nvhpc-24.11/4.1.6"],
        "nvc++", "mpicxx", False, None),
    "openmpi/nvhpc-25.5/4.1.8": (
        "NVHPC_OpenMPI-4.1.8", ["nvhpc/25.5", "openmpi/nvhpc-25.5/4.1.8"],
        "nvc++", "mpicxx", False, None),
    "openmpi/cuda-12.6/gcc/4.1.6": (
        "GCC-CUDA_OpenMPI-4.1.6", ["cudatoolkit/12.6",
                                   "openmpi/cuda-12.6/gcc/4.1.6"],
        "g++", "mpicxx", False, "cudatoolkit/12.6"),
    "openmpi/cuda-13.0/gcc/4.1.8": (
        "GCC-CUDA_OpenMPI-4.1.8", ["cudatoolkit/13.0",
                                   "openmpi/cuda-13.0/gcc/4.1.8"],
        "g++", "mpicxx", False, "cudatoolkit/13.0"),
    "openmpi/cuda-12.6/nvhpc-24.11/4.1.6": (
        "NVHPC-CUDA_OpenMPI-4.1.6", ["nvhpc/24.11", "cudatoolkit/12.6",
                                     "openmpi/cuda-12.6/nvhpc-24.11/4.1.6"],
        "nvc++", "mpicxx", False, "cudatoolkit/12.6"),
    "openmpi/cuda-12.9/nvhpc-25.5/4.1.8": (
        "NVHPC-CUDA_OpenMPI-4.1.8", ["nvhpc/25.5", "cudatoolkit/12.9",
                                     "openmpi/cuda-12.9/nvhpc-25.5/4.1.8"],
        "nvc++", "mpicxx", False, "cudatoolkit/12.9"),
    "intel-mpi/gcc/2021.13": (
        "GCC_IntelMPI-2021.13", ["intel-mpi/gcc/2021.13",
                                 "hdf5/gcc/intel-mpi/1.14.4"],
        "g++", "mpicxx", True, None),
    "intel-mpi/oneapi/2021.13": (
        "Intel-OneAPI_IntelMPI-2021.13", ONEAPI + [
            "intel-mpi/oneapi/2021.13", "hdf5/oneapi-2024.2/intel-mpi/1.14.4"],
        "icpx", "mpiicpx", True, None),
    "intel-mpi/intel-classic/2021.13": (
        "Intel-Classic_IntelMPI-2021.13", ["intel-classic/2023.2.3",
                                           "intel-mpi/intel-classic/2021.13"],
        "icpc", "mpiicpc", False, None),
}


class TestModules(unittest.TestCase):

    def test_della_terse_and_columns_agree(self):
        terse = {m.full: m for m in della_modules()}
        columns = {m.full: m for m in della_modules(DELLA_COLUMNS)}
        self.assertEqual(len(terse), 118)
        self.assertEqual(sorted(m for m in terse if terse[m].default),
                         ["gurobi/8.0.1", "matlab/R2017b", "stata/16.1"])
        # The captures were trimmed differently outside these families.
        families = ("openmpi", "intel-mpi", "hdf5", "cudatoolkit", "gcc",
                    "intel", "intel-oneapi", "intel-classic", "nvhpc",
                    "aocc", "aocl", "nvhpc-hpcx", "nvhpc-nocompiler")
        self.assertEqual(
            sorted(m for m in terse if terse[m].family in families),
            sorted(m for m in columns if columns[m].family in families))
        self.assertNotIn("Key:", columns)
        self.assertNotIn("default-version", columns)
        m = terse["hdf5/oneapi-2024.2/intel-mpi/1.14.4"]
        self.assertEqual((m.family, m.middle, m.version),
                         ("hdf5", ("oneapi-2024.2", "intel-mpi"), "1.14.4"))

    def test_synthetic_lmod_markers_and_footer(self):
        mods = {m.full: m for m in sw.parse_module_avail(LMOD_COLUMNS)}
        self.assertEqual(len(mods), 12)
        self.assertEqual(sorted(m for m in mods if mods[m].default),
                         ["intel-mpi/oneapi/2021.15", "openmpi/gcc/4.1.6"])
        mods = sw.parse_module_avail("a/1   (D)  b/2 (L)  c/3 <aliases>")
        self.assertEqual([(m.full, m.default) for m in mods],
                         [("a/1", True), ("b/2", False), ("c/3", False)])

    def test_every_della_mpi_module(self):
        mods = della_modules()
        mpis = [m for m in mods if m.family in sw.MPI_FAMILIES]
        self.assertEqual(sorted(m.full for m in mpis),
                         sorted(DELLA_TOOLCHAINS))
        usable = {m.full for m in sw.mpi_modules(mods)}
        for mpi in mpis:
            with self.subTest(mpi=mpi.full):
                self.assertIn(mpi.full, usable)
                tc = sw.toolchain(mpi, mods)
                self.assertEqual((tc.name, tc.modules, tc.cxx, tc.mpicxx,
                                  tc.hdf5, tc.cuda), DELLA_TOOLCHAINS[mpi.full])
                self.assertNotIn("_", tc.name.split("_", 1)[1])

    def test_cuda_only_with_a_host_compiler_nvcc_wrapper_can_use(self):
        mpi = sw.parse_module_avail("openmpi/cuda-12.6/aocc-5.0.0/4.1.6")[0]
        self.assertIn("aocc", sw.unsupported(mpi))
        self.assertEqual(sw.mpi_modules([mpi]), [])

    def test_noise_is_neither_compiler_nor_mpi(self):
        mods = della_modules()
        noise = ("aocl", "nvhpc-hpcx", "nvhpc-hpcx-cuda12",
                 "nvhpc-hpcx-2.20-cuda12", "nvhpc-nocompiler", "fftw",
                 "netcdf", "nco", "scotch")
        for m in sw.mpi_modules(mods):
            tc = sw.toolchain(m, mods)
            for loaded in tc.modules:
                with self.subTest(mpi=m.full, module=loaded):
                    self.assertNotIn(loaded.split("/")[0], noise)

    def test_order_hdf5_first_and_cuda_first_with_gpus(self):
        mods = della_modules()
        cpu = [m.full for m in sw.mpi_modules(mods)]
        self.assertEqual(cpu[:5], [
            "openmpi/gcc/4.1.6", "openmpi/oneapi-2024.2/4.1.6",
            "openmpi/aocc-5.0.0/4.1.6", "intel-mpi/gcc/2021.13",
            "intel-mpi/oneapi/2021.13"])
        self.assertEqual(sorted(cpu[-4:]), [
            "openmpi/cuda-12.6/gcc/4.1.6", "openmpi/cuda-12.6/nvhpc-24.11/4.1.6",
            "openmpi/cuda-12.9/nvhpc-25.5/4.1.8",
            "openmpi/cuda-13.0/gcc/4.1.8"])
        # GPUs: nvhpc CUDA-aware MPIs, newest CUDA first, then GCC ones.
        gpu = [m.full for m in sw.mpi_modules(mods, gpus=4)]
        self.assertEqual(gpu[:5], ["openmpi/cuda-12.9/nvhpc-25.5/4.1.8",
                                   "openmpi/cuda-12.6/nvhpc-24.11/4.1.6",
                                   "openmpi/cuda-13.0/gcc/4.1.8",
                                   "openmpi/cuda-12.6/gcc/4.1.6",
                                   "openmpi/gcc/4.1.6"])

    def test_defaults_come_first(self):
        mpis = sw.mpi_modules(sw.parse_module_avail(LMOD_COLUMNS))
        self.assertEqual([m.full for m in mpis[:2]],
                         ["openmpi/gcc/4.1.6", "intel-mpi/oneapi/2021.15"])

    def test_split_version(self):
        for token, parts in (("gcc", ("gcc", None)),
                             ("oneapi-2024.2", ("oneapi", "2024.2")),
                             ("nvhpc-24.11", ("nvhpc", "24.11")),
                             ("aocc-5.0.0", ("aocc", "5.0.0")),
                             ("intel-classic-2023.2.3",
                              ("intel-classic", "2023.2.3")),
                             ("intel-classic", ("intel-classic", None)),
                             ("cuda-12.6", ("cuda", "12.6")),
                             ("intel-mpi", ("intel-mpi", None))):
            with self.subTest(token=token):
                self.assertEqual(sw.split_version(token), parts)

    def test_mpi_parts(self):
        mods = {m.full: m for m in della_modules()}
        self.assertEqual(
            sw.mpi_parts(mods["openmpi/cuda-12.6/nvhpc-24.11/4.1.6"]),
            ("nvhpc", "24.11", "12.6"))
        self.assertEqual(sw.mpi_parts(mods["intel-mpi/oneapi/2021.13"]),
                         ("oneapi", None, None))
        self.assertIsNone(sw.compiler_of(sw.parse_module_avail(
            "openmpi/4.1.6")[0]))

    def test_kokkos_arch(self):
        self.assertEqual(sw.kokkos_arch("H100"), "HOPPER90")
        self.assertEqual(sw.kokkos_arch("a100"), "AMPERE80")
        self.assertIsNone(sw.kokkos_arch("zz9"))
        self.assertIsNone(sw.kokkos_arch(""))

    def test_version_key(self):
        self.assertEqual(sorted(["4.1.10", "4.1.6", "12.6", "2021.15"],
                                key=sw.version_key),
                         ["4.1.6", "4.1.10", "12.6", "2021.15"])


DELLA_SHOW = os.path.join(FIXTURES, "della")

# SYNTHETIC Lmod `module show` output.
LMOD_SHOW = """\
----------------------------------------------------------------------------
   /apps/modulefiles/Core/intel-oneapi/2024.2.lua:
----------------------------------------------------------------------------
whatis("Name: Intel oneAPI")
load("intel-tbb/2021.13")
depends_on("intel-rt/2024.2", "intel-tbb/2021.13")
always_load("x/1")
prereq("y/1", "y/2")
setenv("CMPLR_ROOT","/opt/intel/oneapi/compiler/2024.2")
"""


def della_deps(name):
    """`module show` from the della fixtures, as setup reads them."""
    path = os.path.join(DELLA_SHOW, "show-%s.txt" % name.replace("/", "-"))
    if not os.path.exists(path):
        return "no saved module show"
    with open(path) as f:
        return sw.parse_module_show(f.read())


def della_toolchain(mpi_name, deps=della_deps):
    mods = della_modules()
    mpi = next(m for m in mods if m.full == mpi_name)
    return sw.toolchain(mpi, mods, deps=deps)


# Load lists from della's real `module show` output.
DELLA_LOADS = {
    "openmpi/cuda-12.9/nvhpc-25.5/4.1.8": [
        "nvhpc/25.5", "cudatoolkit/12.9",
        "openmpi/cuda-12.9/nvhpc-25.5/4.1.8"],
    "openmpi/nvhpc-25.5/4.1.8": ["nvhpc/25.5", "openmpi/nvhpc-25.5/4.1.8"],
    "openmpi/aocc-5.0.0/4.1.6": [
        "gcc-toolset/14", "aocc/5.0.0", "openmpi/aocc-5.0.0/4.1.6",
        "hdf5/aocc-5.0.0/openmpi-4.1.6/1.14.4"],
    "intel-mpi/oneapi/2021.13": [
        "intel-tbb/2021.13", "intel-rt/2024.2", "intel-oneapi/2024.2",
        "intel/2024.2", "intel-mpi/oneapi/2021.13",
        "hdf5/oneapi-2024.2/intel-mpi/1.14.4"],
    "openmpi/oneapi-2024.2/4.1.6": [
        "intel-tbb/2021.13", "intel-rt/2024.2", "intel-oneapi/2024.2",
        "intel/2024.2", "openmpi/oneapi-2024.2/4.1.6",
        "hdf5/oneapi-2024.2/openmpi-4.1.6/1.14.4"],
    # intel-classic/2023.2.3 loads intel-mkl/2023.2.0 itself.
    "intel-mpi/intel-classic/2021.13": [
        "intel-mkl/2023.2.0", "intel-classic/2023.2.3",
        "intel-mpi/intel-classic/2021.13"],
    "openmpi/intel-classic-2023.2.3/4.1.6": [
        "intel-mkl/2023.2.0", "intel-classic/2023.2.3",
        "openmpi/intel-classic-2023.2.3/4.1.6"],
    "openmpi/cuda-12.6/gcc/4.1.6": [
        "cudatoolkit/12.6", "openmpi/cuda-12.6/gcc/4.1.6"],
    "intel-mpi/gcc/2021.13": [
        "intel-mpi/gcc/2021.13", "hdf5/gcc/intel-mpi/1.14.4"],
}


class TestModuleShow(unittest.TestCase):

    def test_della_tcl(self):
        self.assertEqual(della_deps("intel-oneapi/2024.2"), (
            ["intel-tbb/2021.13", "intel-rt/2024.2"], [], []))
        self.assertEqual(della_deps("openmpi/cuda-12.9/nvhpc-25.5/4.1.8"), (
            [], ["nvhpc"],
            ["intel-mpi", "mvapich", "mpich", "openmpi", "openmpi-cuda"]))
        self.assertEqual(della_deps("aocc/5.0.0").prereqs, ["gcc-toolset"])
        self.assertEqual(della_deps("gcc/11").conflicts,
                         ["gcc", "gcc-toolset"])
        self.assertEqual(della_deps("intel-classic/2023.2.3"), (
            ["intel-mkl/2023.2.0"], [],
            ["intel-classic32", "intel-classic"]))

    def test_tcl_prereq_and_several_names(self):
        self.assertEqual(sw.parse_module_show(
            "module load a/1 b/2\nprereq c/1 c/2\nmodule add a/1\n"
            "module-whatis {module load z}\n"),
            (["a/1", "b/2"], ["c/1"], []))

    def test_synthetic_lmod(self):
        self.assertEqual(sw.parse_module_show(LMOD_SHOW), (
            ["intel-tbb/2021.13", "intel-rt/2024.2", "x/1"], ["y/1"], []))
        self.assertEqual(sw.parse_module_show('conflict("a","b")\n'),
                         ([], [], ["a", "b"]))

    def test_della_load_lists(self):
        for mpi, want in DELLA_LOADS.items():
            with self.subTest(mpi=mpi):
                self.assertEqual(della_toolchain(mpi).modules, want)

    def test_bare_prereq_takes_the_version_in_the_mpi_name(self):
        # Not the best nvhpc (25.5): the one openmpi/nvhpc-24.11 names.
        shown = {"openmpi/nvhpc-24.11/4.1.6": sw.Shown([], ["nvhpc"], [])}
        tc = della_toolchain("openmpi/nvhpc-24.11/4.1.6",
                             lambda n: shown.get(n, sw.Shown([], [], [])))
        self.assertEqual(tc.modules, ["nvhpc/24.11",
                                      "openmpi/nvhpc-24.11/4.1.6"])
        # Without a version anywhere, the best of the family.
        mods = della_modules()
        self.assertEqual(sw.resolve_prereq("gcc-toolset", mods, []),
                         "gcc-toolset/14")
        self.assertEqual(sw.resolve_prereq("nvhpc", mods, ["nvhpc/24.11"]),
                         "nvhpc/24.11")
        self.assertIsNone(sw.resolve_prereq("nosuch", mods, []))

    def test_prereqs_and_loads_come_first_once(self):
        mpis = sw.mpi_modules(della_modules(), gpus=4)
        for mpi in mpis:
            tc = della_toolchain(mpi.full)
            with self.subTest(mpi=mpi.full):
                self.assertEqual(len(tc.modules), len(set(tc.modules)))
                for i, name in enumerate(tc.modules):
                    info = della_deps(name)
                    if not isinstance(info, sw.Shown):
                        continue
                    for p in info.prereqs + info.loads:
                        before = [sw.family(m) if "/" not in p else m
                                  for m in tc.modules[:i]]
                        self.assertIn(p, before)

    def test_no_conflicts_in_any_load_list(self):
        for mpi in sw.mpi_modules(della_modules(), gpus=4):
            tc = della_toolchain(mpi.full)
            with self.subTest(mpi=mpi.full):
                self.assertEqual(sw.load_conflicts(tc.modules, della_deps),
                                 [])
                families = [sw.family(m) for m in tc.modules]
                self.assertEqual(len(families), len(set(families)))
        # The check itself: gcc/11 conflicts with gcc-toolset/14, and two
        # MPIs with each other.
        self.assertEqual(sw.load_conflicts(
            ["gcc-toolset/14", "gcc/11"], della_deps),
            [("gcc/11", "gcc-toolset/14")])
        self.assertIn(("openmpi/gcc/4.1.6", "intel-mpi/gcc/2021.13"),
                      sw.load_conflicts(["openmpi/gcc/4.1.6",
                                         "intel-mpi/gcc/2021.13"],
                                        della_deps))

    def test_cudatoolkit_comes_after_the_compiler(self):
        # nvhpc puts its own CUDA's bin on PATH; the cudatoolkit loaded
        # after it must win.
        with open(os.path.join(DELLA_SHOW, "show-nvhpc-25.5.txt")) as f:
            self.assertIn("prepend-path\tPATH /opt/nvidia/hpc_sdk/"
                          "Linux_x86_64/25.5/cuda/bin", f.read())
        for mpi in sw.mpi_modules(della_modules(), gpus=4):
            tc = della_toolchain(mpi.full)
            if not tc.cuda:
                continue
            with self.subTest(mpi=mpi.full):
                i = tc.modules.index(tc.cuda)
                self.assertFalse([m for m in tc.modules[i:]
                                  if sw.family(m) in sw.COMPILERS
                                  or sw.family(m) == "gcc-toolset"])
                self.assertEqual(tc.modules[i + 1], mpi.full)

    def test_unchecked_modules_are_noted_with_why(self):
        tc = della_toolchain("intel-mpi/oneapi/2021.13", deps=None)
        self.assertEqual(tc.unchecked[0],
                         ("intel-oneapi/2024.2", "module show unavailable"))
        text = sw.toolchain_section(tc, ["cpu"])
        self.assertIn("# Dependencies of intel-oneapi/2024.2 not checked "
                      "(module show unavailable)\n", text)
        tc = della_toolchain("openmpi/aocc-5.0.0/4.1.6",
                             lambda n: "module show reported an error")
        text = sw.toolchain_section(tc, ["cpu"])
        self.assertIn("# Dependencies of aocc/5.0.0 not checked (module "
                      "show reported an error)\n", text)


# The cluster the setup tests set up, in a scratch copy of machines/.  It is
# made up and will never exist, so the committed machines/ files of real
# clusters (della, tiger, ...) can't change what the tests see.  Its module
# and sinfo data are real della output (tests/fixtures/della).
FAKE_CLUSTER = "testcluster"


class SetupCase(unittest.TestCase):
    """A scratch copy of machines/ and user.ini paths in a tempdir, with
    glaux patched to use them, and FAKE_CLUSTER known to the hostname
    inference (a hostname like testcluster-gpu1 points to it)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.machines = os.path.join(self.dir, "machines")
        shutil.copytree(os.path.join(REPO, "machines"), self.machines)
        self.configs = (os.path.join(self.dir, "repo", "user.ini"),
                        os.path.join(self.dir, "home", "user.ini"))
        for target, value in ((glaux, {"MACHINES": self.machines,
                                       "USER_CONFIGS": self.configs}),):
            p = mock.patch.multiple(target, **value)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(
            sw, "CLUSTER_PATTERNS",
            [(FAKE_CLUSTER, r"^" + FAKE_CLUSTER)] + sw.CLUSTER_PATTERNS)
        p.start()
        self.addCleanup(p.stop)

    def write_cluster(self, name="testcluster", gpus=0):
        """machines/<name>.cluster from the template: a CPU node type, and
        a GPU one when `gpus`; no toolchains."""
        with open(os.path.join(REPO, "machines", "TEMPLATE.cluster")) as f:
            template = f.read()
        values = {("node:cpu", "cores_per_node"): 112,
                  ("node:gpu", "gpus_per_node"): gpus,
                  ("node:gpu", "cores_per_node"): 96}
        with open(os.path.join(self.machines, name + ".cluster"), "w") as f:
            f.write(sw.cluster_file_text(template, name, values))

    def write_toolchain(self, name):
        """A toolchain on the GPU node type, so Cluster(name, "gpu") works."""
        with open(os.path.join(self.machines, name + ".cluster"), "a") as f:
            f.write("[toolchain:T]\nnodes = gpu\nathena = --cxx=g++\n")

    def cluster_text(self, name="testcluster"):
        with open(os.path.join(self.machines, name + ".cluster")) as f:
            return f.read()

    def context(self, answers, dry_run=False, cluster="tiger", env=None,
                which=None, run=None, hostname="tiger3", module_avail=None,
                call=no_call, submodules=True):
        """A Context answering `answers` in turn, whose repository is a
        scratch directory with the submodules checked out (unless
        `submodules` is False), whatever the real checkout holds."""
        args = types.SimpleNamespace(dry_run=dry_run, cluster=cluster,
                                     module_avail=module_avail)
        repo = os.path.join(self.dir, "checkout")
        for p in SUBMODULE_FILES if submodules else ():
            os.makedirs(os.path.dirname(os.path.join(repo, p)),
                        exist_ok=True)
            open(os.path.join(repo, p), "w").close()
        ctx = sw.Context(args, env={"USER": "me"} if env is None else env,
                         which=which or fake_which("vim"),
                         run=run or (lambda argv, timeout=60: (127, "")),
                         hostname=hostname, interactive=True, call=call,
                         repo=repo)
        p = mock.patch.object(ui, "_input",
                              side_effect=list(answers) + [EOFError])
        p.start()
        self.addCleanup(p.stop)
        return ctx


class TestSubmodulesStep(SetupCase):

    def test_checked_out_asks_nothing(self):
        ctx = self.context([])
        with quiet():
            sw.step_submodules(ctx)

    def test_missing_runs_git_submodule_update_in_the_repo(self):
        calls = []
        ctx = self.context([""], submodules=False,
                           call=lambda argv: calls.append(argv) or 0)
        with quiet():
            sw.step_submodules(ctx)
        self.assertEqual(calls, [["git", "-C", ctx.repo, "submodule",
                                  "update", "--init", "--recursive"]])

    def test_missing_but_declined_or_dry_run_runs_nothing(self):
        for answer, dry_run in (("n", False), ("", True)):
            ctx = self.context([answer], submodules=False, dry_run=dry_run)
            with quiet():
                sw.step_submodules(ctx)


class TestUserIniStep(SetupCase):

    def test_creates_user_ini_in_home_by_default(self):
        # location: default; account; mail: default; don't open an editor
        ctx = self.context(["", "grp", "", "n"])
        with quiet():
            sw.step_user_ini(ctx, "tiger")
        cfg = glaux.read_ini(self.configs[1])
        self.assertEqual(cfg["tiger slurm"]["account"], "grp")
        self.assertEqual(cfg["slurm"]["mail_user"], "me@princeton.edu")
        self.assertFalse(os.path.exists(self.configs[0]))

    def test_existing_user_ini_is_kept(self):
        os.makedirs(os.path.dirname(self.configs[0]))
        with open(self.configs[0], "w") as f:
            f.write("[slurm]\naccount = mine\n")
        ctx = self.context([""])
        with quiet():
            sw.step_user_ini(ctx, "tiger")
        with open(self.configs[0]) as f:
            self.assertEqual(f.read(), "[slurm]\naccount = mine\n")

    def test_dry_run_writes_nothing(self):
        ctx = self.context(["", "grp", "", "y"], dry_run=True)
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            sw.step_user_ini(ctx, "tiger")
        self.assertIn("[dry-run] would write", out.getvalue())
        self.assertFalse(os.path.exists(os.path.dirname(self.configs[1])))

    def test_editor_reopens_while_there_are_problems(self):
        calls = []

        def editor(argv):
            calls.append(argv)
            if len(calls) == 2:     # second edit fixes the file
                with open(argv[-1]) as f:
                    text = f.read().replace("<todo>", "fixed")
                with open(argv[-1], "w") as f:
                    f.write(text)
            else:
                with open(argv[-1], "a") as f:
                    f.write("\n[x]\nk = <todo>\n")
            return 0

        ctx = self.context(["", "", "", "y", "1", "y"], call=editor)
        with quiet():
            sw.step_user_ini(ctx, "tiger")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0], "vim")


def fake_run(outputs):
    """A command runner answering {program: (rc, output)}."""
    calls = []

    def run(argv, timeout=60):
        calls.append(argv)
        return outputs.get(argv[0], (127, "not found"))
    run.calls = calls
    return run


class TestClusterSteps(SetupCase):

    def test_the_fake_cluster_is_not_a_real_one(self):
        # The setup tests write FAKE_CLUSTER's files into a scratch copy of
        # machines/; a committed one would be read instead of written.
        real = glob.glob(os.path.join(REPO, "machines", FAKE_CLUSTER + "*"))
        self.assertEqual(real, [])
        self.assertNotIn(FAKE_CLUSTER, sw.PRC_CLUSTERS)

    def test_choose_cluster_from_slurm_conf(self):
        ctx = self.context([""], cluster=None, hostname="x")
        conf = os.path.join(self.dir, "slurm.conf")
        with open(conf, "w") as f:
            f.write("ClusterName=della\n")
        ctx.slurm_confs = [conf]
        with quiet():
            self.assertEqual(sw.choose_cluster(ctx), "della")

    def test_choose_cluster_insists_on_a_valid_name(self):
        ctx = self.context(["", "my_cluster!", "Sai"], cluster=None,
                           hostname="mymac")
        ctx.slurm_confs = []
        with quiet():
            self.assertEqual(sw.choose_cluster(ctx), "stellarai")

    def test_machines_are_the_clusters_own_only(self):
        for name in ("c", "cx"):
            with open(os.path.join(self.machines, name + ".cluster"),
                      "w") as f:
                f.write("[node:n]\ncores_per_node = 4\n"
                        "[toolchain:A]\nnodes = n\nathena = --cxx=g++\n"
                        "[toolchain:B]\nnodes = n\nathena = --cxx=g++\n")
        ctx = self.context(["1"], cluster="c")
        with quiet():
            self.assertEqual(sw.choose_machines(None, ctx),
                             ["c_n_A", "c_n_B"])

    def test_account_guess(self):
        run = fake_run({"sacctmgr": (0, "astro|\nphys|\nastro|\n")})
        ctx = self.context([], which=fake_which("sacctmgr"), run=run)
        with quiet():
            self.assertEqual(sw.guess_account(ctx), "astro")
        self.assertIn("user=me", run.calls[0])

    def test_writes_cluster_file_from_sinfo(self):
        run = fake_run({"sinfo": (0, SINFO)})
        ctx = self.context(["n"], which=fake_which("sinfo"), run=run)
        with quiet():
            gpu = sw.step_cluster_file(ctx, "testcluster")
        self.assertEqual(gpu, {"gpus": 4, "type": "h100"})
        self.write_toolchain("testcluster")
        cl = glaux.Cluster("testcluster", "gpu")
        self.assertEqual((cl.cores_per_node, cl.gpus_per_node,
                          cl.gpu_cores_per_node, cl.get("gpu_partition")),
                         (112, 4, 96, "gpu"))

    def test_existing_cluster_file_is_kept(self):
        path = os.path.join(self.machines, "tiger.cluster")
        with open(path) as f:
            before = f.read()
        ctx = self.context([], which=fake_which("sinfo"),
                           run=fake_run({"sinfo": (0, SINFO)}))
        with quiet():
            gpu = sw.step_cluster_file(ctx, "tiger")
        self.assertEqual(gpu["gpus"], 0)       # tiger has no GPU node type
        with open(path) as f:
            self.assertEqual(f.read(), before)

    def test_without_sinfo_the_template_is_written_for_editing(self):
        ctx = self.context(["n"])
        with quiet():
            gpu = sw.step_cluster_file(ctx, "adroit")
        self.assertEqual(gpu, {"gpus": 4, "type": ""})
        self.assertTrue(os.path.exists(os.path.join(self.machines,
                                                    "adroit.cluster")))


class TestToolchainStep(SetupCase):

    def test_adds_an_intel_toolchain_that_can_build(self):
        # MPI: 5th (intel-mpi/oneapi); name: default; no editor; no more
        self.write_cluster()
        ctx = self.context(["5", "", "n", ""], module_avail=DELLA_TERSE,
                           which=fake_which("vim", "g++"))
        with quiet():
            sw.step_toolchains(ctx, "testcluster", {"gpus": 0, "type": ""})
        name = "testcluster_cpu_Intel-OneAPI-IntelMPI-2021.13"
        self.assertEqual(ctx.machines, [name])
        self.assertEqual(sw.cluster_problems(os.path.join(
            self.machines, "testcluster.cluster")), [])
        m = glaux.Machine(name)
        self.assertEqual(m.vars["ATHENA_CONFIGURE_FLAGS"],
                         "--cxx=icpx --mpiccmd=mpiicpx")
        self.assertIn("--hdf5_path=", m.vars["ATHENA_HDF5_FLAGS"])
        self.assertTrue(m.can_build("athena", "linwave-hdf5"))
        self.assertTrue(m.can_build("athenak", "cpu"))
        self.assertIn("module load intel-mpi/oneapi/2021.13\n",
                      m.setup_script("cpu") + "\n")
        text = self.cluster_text()
        self.assertIn("--verify", text)
        # Before [paths], and the file still has its node types.
        self.assertLess(text.index("[toolchain:"), text.index("[paths]"))
        self.assertEqual(glaux.cluster_machines("testcluster"), [name])

    def test_intel_classic(self):
        # MPI: intel-mpi/intel-classic is 10th on a CPU cluster
        self.write_cluster()
        mpis = sw.mpi_modules(della_modules())
        i = [m.full for m in mpis].index("intel-mpi/intel-classic/2021.13")
        ctx = self.context([str(i + 1), "", "n", ""],
                           module_avail=DELLA_TERSE)
        with quiet():
            sw.step_toolchains(ctx, "testcluster", {"gpus": 0, "type": ""})
        m = glaux.Machine("testcluster_cpu_Intel-Classic-IntelMPI-2021.13")
        self.assertEqual(m.vars["ATHENA_CONFIGURE_FLAGS"],
                         "--cxx=icpc --mpiccmd=mpiicpc")
        self.assertIn("-DCMAKE_CXX_COMPILER=mpiicpc ",
                      m.vars["ATHENAK_CPU_CMAKE_FLAGS"])

    def test_gpu_default_is_nvhpc_with_the_newest_cuda(self):
        # MPI: 1st (openmpi/cuda-12.9/nvhpc-25.5); name; no editor; no more
        self.write_cluster(gpus=4)
        ctx = self.context(["1", "", "n", ""], module_avail=DELLA_TERSE,
                           which=fake_which("vim", "g++"))
        with quiet():
            sw.step_toolchains(ctx, "testcluster", {"gpus": 4, "type": "h100"})
        # A CUDA toolchain belongs to the GPU node type.
        name = "testcluster_gpu_NVHPC-CUDA-OpenMPI-4.1.8"
        self.assertEqual(ctx.machines, [name])
        m = glaux.Machine(name)
        self.assertTrue(m.can_build("athenak", "gpu"))
        self.assertEqual(m.vars["ATHENA_CONFIGURE_FLAGS"], "--cxx=nvc++")
        self.assertEqual(
            m.gpu_vars["ATHENAK_GPU_CMAKE_FLAGS"],
            "-DCMAKE_CXX_COMPILER=%s/kokkos/bin/nvcc_wrapper "
            "-DAthena_ENABLE_MPI=ON -DKokkos_ENABLE_CUDA=ON "
            "-DKokkos_ARCH_HOPPER90=ON" % "@ATHENAK@")
        gpu = m.setup_script("gpu")
        # nvcc_wrapper hosts nvcc on nvhpc's mpicxx, i.e. nvc++.
        self.assertIn("module load nvhpc/25.5\nmodule load cudatoolkit/12.9\n"
                      "module load openmpi/cuda-12.9/nvhpc-25.5/4.1.8\n", gpu)
        self.assertIn("export NVCC_WRAPPER_DEFAULT_COMPILER=mpicxx", gpu)
        self.assertNotIn("NVCC_WRAPPER", m.setup_script("cpu"))

    def test_gcc_cuda_aware_mpi_is_still_offered(self):
        # MPI: 3rd on a GPU cluster (openmpi/cuda-13.0/gcc)
        self.write_cluster(gpus=4)
        ctx = self.context(["3", "", "n", ""], module_avail=DELLA_TERSE,
                           which=fake_which("vim", "g++"))
        with quiet():
            sw.step_toolchains(ctx, "testcluster", {"gpus": 4, "type": "h100"})
        name = "testcluster_gpu_GCC-CUDA-OpenMPI-4.1.8"
        self.assertEqual(ctx.machines, [name])
        gpu = glaux.Machine(name).setup_script("gpu")
        self.assertIn("module load cudatoolkit/13.0\n"
                      "module load openmpi/cuda-13.0/gcc/4.1.8\n", gpu)
        self.assertIn("-DKokkos_ARCH_HOPPER90=ON", gpu)

    def test_a_toolchain_without_cuda_goes_to_the_cpu_node_type(self):
        self.write_cluster(gpus=4)
        ctx = self.context(["5", "", "n", ""], module_avail=DELLA_TERSE,
                           which=fake_which("vim", "g++"))
        with quiet():
            sw.step_toolchains(ctx, "testcluster", {"gpus": 4, "type": "h100"})
        self.assertTrue(all("_cpu_" in m or "_gpu_" in m
                            for m in ctx.machines))
        self.assertEqual(len(ctx.machines), 1)

    def test_separate_cudatoolkit_without_a_cuda_aware_mpi(self):
        # Synthetic Lmod: MPI 1st (openmpi/gcc default); GPU: yes; arch
        # asked for (unknown GPU type): 1st; name; no editor; no more
        self.write_cluster(gpus=4)
        avail = os.path.join(self.dir, "avail.txt")
        with open(avail, "w") as f:
            f.write(LMOD_COLUMNS)
        ctx = self.context(["1", "", "1", "", "n", ""], module_avail=avail,
                           which=fake_which("vim", "g++"))
        with quiet():
            sw.step_toolchains(ctx, "testcluster", {"gpus": 4, "type": "zz9"})
        text = glaux.Machine(
            "testcluster_gpu_GCC-CUDA-OpenMPI-4.1.6").setup_script("gpu")
        self.assertIn("module load cudatoolkit/12.6\n", text)
        self.assertIn("-DKokkos_ARCH_ADA89=ON", text)

    def test_an_existing_toolchain_is_never_overwritten(self):
        self.write_cluster()
        first = ctx = self.context(["5", "", "n", ""],
                                   module_avail=DELLA_TERSE,
                                   cluster="testcluster")
        with quiet():
            sw.step_toolchains(ctx, "testcluster", {"gpus": 0, "type": ""})
        before = self.cluster_text()
        # another: yes; MPI 5 (intel-mpi/oneapi); name: default (exists) ->
        # pick another name; new name; no editor; no more
        ctx = self.context(["y", "5", "", "3", "Intel-New", "n", ""],
                           module_avail=DELLA_TERSE, cluster="testcluster")
        with quiet():
            sw.step_toolchains(ctx, "testcluster", {"gpus": 0, "type": ""})
        after = self.cluster_text()
        self.assertTrue(after.startswith(before.split("[paths]")[0]))
        self.assertEqual(ctx.machines, [
            "testcluster_cpu_Intel-OneAPI-IntelMPI-2021.13",
            "testcluster_cpu_Intel-New"])
        self.assertEqual(after.count("[toolchain:Intel-OneAPI-IntelMPI-"
                                     "2021.13]"), 1)
        self.assertEqual(first.machines, [("testcluster_cpu_Intel-OneAPI-"
                                           "IntelMPI-2021.13")])

    def test_names_cannot_contain_underscores(self):
        self.write_cluster()
        ctx = self.context(["5", "my_tc", "mytc", "n", ""],
                           module_avail=DELLA_TERSE, cluster="testcluster")
        with quiet():
            sw.step_toolchains(ctx, "testcluster", {"gpus": 0, "type": ""})
        self.assertEqual(ctx.machines, ["testcluster_cpu_mytc"])

    def test_no_modules_adds_the_example_toolchain(self):
        self.write_cluster("adroit")
        ctx = self.context(["", "n", ""], cluster="adroit")
        with quiet():
            sw.step_toolchains(ctx, "adroit", {"gpus": 0, "type": ""})
        self.assertEqual(ctx.machines, ["adroit_cpu_GCC-OpenMPI"])
        self.assertIn("[toolchain:GCC-OpenMPI]",
                      self.cluster_text("adroit"))

    def test_without_a_cluster_file_nothing_is_written(self):
        # --dry-run: the cluster file wasn't written either.
        ctx = self.context(["5", "", "n", ""], module_avail=DELLA_TERSE,
                           dry_run=True, cluster="testcluster")
        with quiet():
            sw.step_toolchains(ctx, "testcluster", {"gpus": 0, "type": ""})
        self.assertFalse(os.path.exists(os.path.join(
            self.machines, "testcluster.cluster")))
        self.assertEqual(ctx.machines,
                         ["testcluster_cpu_Intel-OneAPI-IntelMPI-2021.13"])


class TestSetupRebuild(SetupCase):

    def verify(self, rebuild):
        ctx = self.context([""], cluster="tiger")      # confirm: default yes
        ctx.rebuild = rebuild
        ctx.machines = ["tiger_spr_Intel-OneAPI-IntelMPI"]
        ctx.which = fake_which("sbatch")
        with mock.patch.object(glaux, "cmd_submit") as submit, quiet():
            sw.step_verify(ctx)
        return submit

    def test_setup_passes_rebuild_to_the_verify_submit(self):
        self.assertTrue(self.verify(True).call_args[0][0].rebuild)
        self.assertFalse(self.verify(False).call_args[0][0].rebuild)

    def test_the_context_reads_the_flag_and_defaults_to_off(self):
        self.assertFalse(sw.Context(types.SimpleNamespace()).rebuild)
        self.assertTrue(sw.Context(
            types.SimpleNamespace(rebuild=True)).rebuild)

    def test_setup_has_a_rebuild_option(self):
        with mock.patch.object(glaux, "cmd_setup") as setup, \
                mock.patch.object(sys, "argv", ["glaux.py", "setup",
                                                "--rebuild"]):
            glaux.main()
        self.assertTrue(setup.call_args[0][0].rebuild)

    def test_the_next_steps_name_the_flag(self):
        ctx = self.context([], cluster="tiger")
        ctx.rebuild = True
        ctx.machines = ["tiger_spr_Intel-OneAPI-IntelMPI"]
        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            sw.step_verify(ctx)       # no sbatch: only prints what to run
        self.assertIn("--verify --rebuild", out.getvalue())


class TestSuggestedCommands(SetupCase):

    def test_command_follows_how_glaux_was_started(self):
        self.assertEqual(glaux.command({}), "./glaux.py")
        self.assertEqual(glaux.command({"UV_RUN_RECURSION_DEPTH": "1"}),
                         "uv run ./glaux.py")

    def test_next_steps_say_uv_run_under_uv(self):
        ctx = self.context([], cluster="tiger")
        ctx.machines = ["tiger_spr_Intel-OneAPI-IntelMPI"]
        for env, prefix in (({}, "  ./glaux.py submit"),
                            ({"UV_RUN_RECURSION_DEPTH": "1"},
                             "  uv run ./glaux.py submit")):
            out = io.StringIO()
            with mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch("sys.stdout", out):
                sw.step_verify(ctx)
            self.assertIn(prefix, out.getvalue())


class TestSetupDebug(SetupCase):

    def test_setup_passes_debug_to_the_verify_submit(self):
        for debug in (True, False):
            ctx = self.context([""], cluster="tiger")
            ctx.debug = debug
            ctx.machines = ["tiger_spr_Intel-OneAPI-IntelMPI"]
            ctx.which = fake_which("sbatch")
            with mock.patch.object(glaux, "cmd_submit") as submit, quiet():
                sw.step_verify(ctx)
            self.assertEqual(submit.call_args[0][0].debug, debug)
        self.assertFalse(sw.Context(types.SimpleNamespace()).debug)


class TestWholeSetup(SetupCase):

    def test_new_cluster_from_start_to_verify(self):
        run = fake_run({"sinfo": (0, SINFO),
                        "sacctmgr": (0, "astro|\n")})
        which = fake_which("vim", "g++", "sinfo", "sacctmgr", "sbatch")
        answers = [
            "",         # cluster: testcluster, from the hostname
            "",         # user.ini in ~/.config/glaux (here: home/)
            "",         # account: astro
            "",         # mail: me@princeton.edu
            "n",        # don't edit user.ini
            "n",        # don't edit testcluster.cluster
            "1",        # openmpi/cuda-12.9/nvhpc-25.5/4.1.8 (GPUs in sinfo)
            "",         # machine name
            "n",        # don't edit the cluster file again
            "",         # no more toolchains
            "y",        # run --verify
        ]
        ctx = self.context(answers, cluster=None, hostname="testcluster-gpu",
                           which=which, run=run, module_avail=DELLA_TERSE)
        ctx.slurm_confs = []
        out = io.StringIO()
        with mock.patch.object(glaux, "cmd_submit") as submit, \
                mock.patch.object(glaux, "cmd_probe") as probe, \
                mock.patch("sys.stdout", out), \
                mock.patch("sys.stderr", io.StringIO()):
            sw.main(types.SimpleNamespace(), ctx)
        args = submit.call_args[0][0]
        self.assertEqual((args.machine, args.verify, args.dry_run),
                         (["testcluster_gpu_NVHPC-CUDA-OpenMPI-4.1.8"], True, False))
        probe.assert_called_once()
        cfg = glaux.read_ini(self.configs[1])
        self.assertEqual(cfg["testcluster slurm"]["account"], "astro")
        cl = glaux.Cluster("testcluster", "gpu")
        self.assertEqual((cl.get("account"), cl.cores_per_node,
                          cl.gpus_per_node), ("astro", 112, 4))
        self.assertIn("testcluster_gpu_NVHPC-CUDA-OpenMPI-4.1.8", out.getvalue())
        self.assertIn("collect --verify", out.getvalue())

    def test_dry_run_without_a_terminal_writes_nothing(self):
        before = sorted(os.listdir(self.machines))
        ctx = self.context([], dry_run=True, cluster="testcluster")
        ctx.interactive = False
        out = io.StringIO()
        with mock.patch("sys.stdout", out), \
                mock.patch("sys.stderr", io.StringIO()):
            sw.main(types.SimpleNamespace(), ctx)
        self.assertEqual(sorted(os.listdir(self.machines)), before)
        self.assertFalse(any(os.path.exists(p) for p in self.configs))
        self.assertIn("submit testcluster_cpu_GCC-OpenMPI --verify", out.getvalue())

    def test_needs_a_terminal_unless_dry_run(self):
        ctx = self.context([])
        ctx.interactive = False
        with self.assertRaises(SystemExit):
            sw.main(types.SimpleNamespace(), ctx)


class TestModuleShowStep(SetupCase):

    def test_module_show_dir(self):
        # MPI 3 (openmpi/aocc); name; no editor; no more
        self.write_cluster()
        ctx = self.context(["3", "", "n", ""], module_avail=DELLA_TERSE)
        ctx.module_show = DELLA_SHOW
        with quiet():
            sw.step_toolchains(ctx, "testcluster", {"gpus": 0, "type": ""})
        text = self.cluster_text()
        self.assertIn("modules     = gcc-toolset/14 aocc/5.0.0 "
                      "openmpi/aocc-5.0.0/4.1.6 ", text)
        self.assertIn("# Dependencies of hdf5/aocc-5.0.0/openmpi-4.1.6/"
                      "1.14.4 not checked (no saved module show)", text)
        self.assertNotIn("# Dependencies of aocc", text)

    def test_runs_module_show_on_the_cluster(self):
        with open(DELLA_TERSE) as f:
            avail = f.read()
        calls = []

        def run(argv, timeout=60):
            cmd = argv[-1]
            calls.append(cmd)
            if cmd == "module -t avail 2>&1":
                return 0, avail
            name = cmd[len("module show "):-len(" 2>&1")]
            info = della_deps(name)
            if isinstance(info, sw.Shown):
                with open(os.path.join(DELLA_SHOW, "show-%s.txt" %
                                       name.replace("/", "-"))) as f:
                    return 0, f.read()
            return 1, "ERROR: Unable to locate a modulefile for '%s'\n" % name
        # MPI 5 (intel-mpi/oneapi); name; no editor; no more
        self.write_cluster()
        ctx = self.context(["5", "", "n", ""], run=run)
        with quiet():
            sw.step_toolchains(ctx, "testcluster", {"gpus": 0, "type": ""})
        self.assertIn("module show intel-mpi/oneapi/2021.13 2>&1", calls)
        text = self.cluster_text()
        self.assertIn("modules     = intel-tbb/2021.13 intel-rt/2024.2 "
                      "intel-oneapi/2024.2 intel/2024.2 ", text)
        self.assertIn("# Dependencies of hdf5/oneapi-2024.2/intel-mpi/1.14.4"
                      " not checked (module show reported an error)", text)


if __name__ == "__main__":
    unittest.main()
