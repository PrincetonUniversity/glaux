"""Checks for setup_wizard.py that need no cluster.

    python3 -m unittest discover tests
"""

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

import bench            # noqa: E402
import setup_wizard as sw   # noqa: E402
import ui               # noqa: E402


def fake_which(*names):
    """A `which` that finds exactly these programs, in /usr/bin."""
    return lambda name: "/usr/bin/" + name if name in names else None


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
            cfg = bench.read_ini(path)
            self.assertEqual(cfg["tiger slurm"]["account"], "grp")
            self.assertEqual(cfg["slurm"]["mail_user"], "me@princeton.edu")
            self.assertEqual(sw.user_ini_problems(path), [])

    def test_blank_answers_leave_settings_commented_out(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "user.ini")
            with open(path, "w") as f:
                f.write(sw.user_ini_text(self.example(), "tiger"))
            cfg = bench.read_ini(path)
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
                           ("della8", "della"), ("tiger3", "tiger"),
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
        nodes = bench.sinfo_nodes(SINFO)
        self.assertEqual(nodes["della-r1c2"], (112, 0, "", {"cpu*", "all"}))
        self.assertEqual(nodes["della-g3"], (64, 2, "a100", {"gpu"}))

    def test_values_from_the_most_common_shapes(self):
        values = sw.cluster_values(bench.sinfo_nodes(SINFO))
        self.assertEqual(values, {
            ("cpu", "cores_per_node"): 112, ("gpu", "gpus_per_node"): 4,
            ("gpu", "cores_per_node"): 96, ("gpu", "type"): "h100",
            ("slurm", "gpu_partition"): "gpu"})

    def test_gpus_in_the_default_partition_need_none(self):
        text = "n1|2:32:1|(null)|all*\ng1|2:32:1|gpu:4|all*\n"
        values = sw.cluster_values(bench.sinfo_nodes(text))
        self.assertEqual(values[("slurm", "gpu_partition")], "")
        self.assertEqual(values[("gpu", "type")], "")

    def test_no_gpus(self):
        values = sw.cluster_values(bench.sinfo_nodes("n|1:8:2|(null)|a*\n"))
        self.assertEqual(values, {("cpu", "cores_per_node"): 8,
                                  ("gpu", "gpus_per_node"): 0})

    def test_set_ini_values_keeps_comments(self):
        text = ("[a]\nk = 1        # note\nempty =\n[b]\nk = 1\n")
        out = sw.set_ini_values(text, {("a", "k"): 112, ("a", "empty"): "x",
                                       ("b", "nosuch"): 3})
        self.assertEqual(out, "[a]\nk = 112      # note\nempty = x\n"
                              "[b]\nk = 1\n")

    def test_generated_file_reads_back(self):
        with open(os.path.join(REPO, "machines", "TEMPLATE.cluster")) as f:
            template = f.read()
        values = sw.cluster_values(bench.sinfo_nodes(SINFO))
        values.pop(("gpu", "type"))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "della.cluster")
            with open(path, "w") as f:
                f.write(sw.cluster_file_text(template, "della", values))
            cfg = bench.read_ini(path)
            self.assertEqual(cfg.getint("cpu", "cores_per_node"), 112)
            self.assertEqual(cfg.getint("gpu", "cores_per_node"), 96)
            self.assertEqual(cfg.get("slurm", "gpu_partition"), "gpu")
            self.assertEqual(sw.cluster_problems(path), [])

    def test_parse_accounts(self):
        self.assertEqual(sw.parse_accounts("b|\na|\nb|\n\n"), ["b", "a"])


# `module avail` in the three formats setup may see (names as on PRC).
LMOD_COLUMNS = """
----------------------------- /usr/licensed/modulefiles -----------------------------
   anaconda3/2024.6         intel-mpi/oneapi/2021.15 (D)    openmpi/gcc/4.1.6 (L,D)
   cudatoolkit/12.6         intel-mpi/oneapi/2021.13        hdf5/oneapi-2024.2/intel-mpi/1.14.4
   intel-oneapi/2024.2      intel/2024.2                    gcc-toolset/14
   hdf5/gcc/openmpi-4.1.6/1.14.4    openmpi/gcc/4.1.8       intel/2025.0
   hdf5/gcc/openmpi-4.1.8/1.14.4    intel-mpi/gcc/2021.15

  Where:
   L:  Module is loaded
   D:  Default Module

If the avail list is too long consider trying:
"module --default avail" or "ml -d av" to just list the default modules.
"module overview" or "ml ov" to display the number of modules for each name.
"""

LMOD_TERSE = """\
/usr/licensed/modulefiles:
anaconda3/2024.6
cudatoolkit/12.6
gcc-toolset/14
hdf5/gcc/openmpi-4.1.6/1.14.4
hdf5/gcc/openmpi-4.1.8/1.14.4
hdf5/oneapi-2024.2/intel-mpi/1.14.4
intel-mpi/gcc/2021.15
intel-mpi/oneapi/2021.13
intel-mpi/oneapi/2021.15(default)
intel-oneapi/2024.2
intel/2024.2
intel/2025.0
openmpi/gcc/4.1.6(default)
openmpi/gcc/4.1.8
"""

TCL_COLUMNS = """\
------------------------ /usr/share/Modules/modulefiles ------------------------
dot  module-git  module-info  modules  null  use.own
------------------------- /usr/licensed/modulefiles --------------------------
anaconda3/2024.6                     intel-mpi/oneapi/2021.15(default)
cudatoolkit/12.6                     intel-oneapi/2024.2
gcc-toolset/14                       intel/2024.2
hdf5/gcc/openmpi-4.1.6/1.14.4        intel/2025.0
hdf5/gcc/openmpi-4.1.8/1.14.4        openmpi/gcc/4.1.6(default)
hdf5/oneapi-2024.2/intel-mpi/1.14.4  openmpi/gcc/4.1.8
intel-mpi/gcc/2021.15                intel-mpi/oneapi/2021.13
"""

FIXTURES = {"lmod columns": LMOD_COLUMNS, "lmod terse": LMOD_TERSE,
            "tcl columns": TCL_COLUMNS}


class TestModules(unittest.TestCase):

    def test_formats_agree(self):
        for fmt, text in FIXTURES.items():
            with self.subTest(format=fmt):
                mods = {m.full: m for m in sw.parse_module_avail(text)}
                self.assertEqual(len(mods), 14)
                self.assertEqual(sorted(m for m in mods if mods[m].default),
                                 ["intel-mpi/oneapi/2021.15",
                                  "openmpi/gcc/4.1.6"])
                m = mods["hdf5/oneapi-2024.2/intel-mpi/1.14.4"]
                self.assertEqual((m.family, m.middle, m.version),
                                 ("hdf5", ("oneapi-2024.2", "intel-mpi"),
                                  "1.14.4"))

    def test_marker_on_its_own_marks_the_name_before_it(self):
        mods = sw.parse_module_avail("a/1   (D)  b/2 (L)  c/3 <aliases>")
        self.assertEqual([(m.full, m.default) for m in mods],
                         [("a/1", True), ("b/2", False), ("c/3", False)])

    def test_mpi_modules_defaults_first(self):
        mpis = sw.mpi_modules(sw.parse_module_avail(LMOD_TERSE))
        self.assertEqual([m.full for m in mpis], [
            "openmpi/gcc/4.1.6", "intel-mpi/oneapi/2021.15",
            "openmpi/gcc/4.1.8", "intel-mpi/gcc/2021.15",
            "intel-mpi/oneapi/2021.13"])

    def mpi(self, name):
        mods = sw.parse_module_avail(LMOD_TERSE)
        return [m for m in mods if m.full == name][0], mods

    def test_intel_toolchain(self):
        tc = sw.toolchain(*self.mpi("intel-mpi/oneapi/2021.15"))
        self.assertEqual(tc.name, "Intel-OneAPI_IntelMPI")
        self.assertEqual(tc.modules, [
            "intel-oneapi/2024.2", "intel/2024.2", "intel-mpi/oneapi/2021.15",
            "hdf5/oneapi-2024.2/intel-mpi/1.14.4"])
        self.assertEqual((tc.cxx, tc.mpicxx, tc.hdf5), ("icpx", "mpiicpx",
                                                        True))

    def test_gcc_toolchain_uses_the_system_compiler_and_matching_hdf5(self):
        tc = sw.toolchain(*self.mpi("openmpi/gcc/4.1.8"))
        self.assertEqual(tc.name, "GCC_OpenMPI")
        self.assertEqual(tc.modules, ["openmpi/gcc/4.1.8",
                                      "hdf5/gcc/openmpi-4.1.8/1.14.4"])
        self.assertEqual((tc.cxx, tc.mpicxx), ("g++", "mpicxx"))

    def test_intel_mpi_with_gcc_uses_mpicxx_and_no_hdf5(self):
        tc = sw.toolchain(*self.mpi("intel-mpi/gcc/2021.15"))
        self.assertEqual((tc.name, tc.mpicxx, tc.hdf5),
                         ("GCC_IntelMPI", "mpicxx", False))

    def test_compiler_of(self):
        mpi, _ = self.mpi("intel-mpi/oneapi/2021.15")
        self.assertEqual(sw.compiler_of(mpi), "oneapi")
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


class SetupCase(unittest.TestCase):
    """A scratch copy of machines/ and user.ini paths in a tempdir, with
    bench patched to use them."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.machines = os.path.join(self.dir, "machines")
        shutil.copytree(os.path.join(REPO, "machines"), self.machines)
        self.configs = (os.path.join(self.dir, "repo", "user.ini"),
                        os.path.join(self.dir, "home", "user.ini"))
        for target, value in ((bench, {"MACHINES": self.machines,
                                       "USER_CONFIGS": self.configs}),):
            p = mock.patch.multiple(target, **value)
            p.start()
            self.addCleanup(p.stop)

    def context(self, answers, dry_run=False, cluster="tiger", env=None,
                which=None, run=None, hostname="tiger3", module_avail=None):
        args = types.SimpleNamespace(dry_run=dry_run, cluster=cluster,
                                     module_avail=module_avail)
        ctx = sw.Context(args, env={"USER": "me"} if env is None else env,
                         which=which or fake_which("vim"),
                         run=run or (lambda argv, timeout=60: (127, "")),
                         hostname=hostname, interactive=True)
        p = mock.patch.object(ui, "_input",
                              side_effect=list(answers) + [EOFError])
        p.start()
        self.addCleanup(p.stop)
        return ctx


class TestUserIniStep(SetupCase):

    def test_creates_user_ini_in_home_by_default(self):
        # location: default; account; mail: default; don't open an editor
        ctx = self.context(["", "grp", "", "n"])
        with quiet():
            sw.step_user_ini(ctx, "tiger")
        cfg = bench.read_ini(self.configs[1])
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
        ctx = self.context(["", "", "", "y", "1", "y"])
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

        with mock.patch.object(sw.subprocess, "call", side_effect=editor), \
                quiet():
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
            gpu = sw.step_cluster_file(ctx, "della")
        self.assertEqual(gpu, {"gpus": 4, "type": "h100"})
        cl = bench.Cluster("della")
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
        self.assertEqual(gpu["gpus"], 4)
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

    def env_flags(self, name):
        m = bench.Machine(name)
        return m, m.vars

    def test_writes_an_intel_env_file_that_can_build(self):
        avail = os.path.join(self.dir, "avail.txt")
        with open(avail, "w") as f:
            f.write(LMOD_TERSE)
        # MPI: 2nd (intel default); name: default; no editor; no more
        ctx = self.context(["2", "", "n", ""], module_avail=avail,
                           which=fake_which("vim", "g++"))
        with quiet():
            sw.step_toolchains(ctx, "della", {"gpus": 0, "type": ""})
        name = "della_Intel-OneAPI_IntelMPI"
        self.assertEqual(ctx.machines, [name])
        with open(os.path.join(self.machines, "della.cluster"), "w") as f:
            f.write("[cpu]\ncores_per_node = 112\n")
        with quiet():
            self.assertEqual(sw.env_problems(
                os.path.join(self.machines, name + ".env")), [])
        m, flags = self.env_flags(name)
        self.assertEqual(flags["ATHENA_CONFIGURE_FLAGS"],
                         "--cxx=icpx --mpiccmd=mpiicpx")
        self.assertIn("--hdf5_path=", flags["ATHENA_HDF5_FLAGS"])
        self.assertTrue(m.can_build("athena", "linwave-hdf5"))
        self.assertTrue(m.can_build("athenak", "cpu"))
        with open(os.path.join(self.machines, name + ".env")) as f:
            text = f.read()
        self.assertIn("module load intel-mpi/oneapi/2021.15\n", text)
        self.assertIn("--verify", text.splitlines()[2])

    def test_gpu_toolchain_from_the_gres_type(self):
        avail = os.path.join(self.dir, "avail.txt")
        with open(avail, "w") as f:
            f.write(LMOD_TERSE)
        # MPI: 1st (openmpi default); GPU: yes; name; no editor; no more
        ctx = self.context(["1", "", "", "n", ""], module_avail=avail,
                           which=fake_which("vim", "g++"))
        with quiet():
            sw.step_toolchains(ctx, "della", {"gpus": 4, "type": "h100"})
        self.assertEqual(ctx.machines, ["della_GCC-CUDA_OpenMPI"])
        with open(os.path.join(self.machines, "della.cluster"), "w") as f:
            f.write("[cpu]\ncores_per_node = 64\n[gpu]\ngpus_per_node = 4\n")
        m, flags = self.env_flags("della_GCC-CUDA_OpenMPI")
        self.assertIn("-DKokkos_ARCH_HOPPER90=ON",
                      flags["ATHENAK_GPU_CMAKE_FLAGS"])
        self.assertTrue(m.can_build("athenak", "gpu"))
        with open(os.path.join(self.machines,
                               "della_GCC-CUDA_OpenMPI.env")) as f:
            text = f.read()
        self.assertIn("module load cudatoolkit/12.6\n", text)
        self.assertIn("export NVCC_WRAPPER_DEFAULT_COMPILER=mpicxx\n", text)

    def test_existing_env_file_is_never_overwritten(self):
        avail = os.path.join(self.dir, "avail.txt")
        with open(avail, "w") as f:
            f.write(LMOD_TERSE)
        path = os.path.join(self.machines, "tiger_Intel-OneAPI_IntelMPI.env")
        with open(path) as f:
            before = f.read()
        # another: yes; MPI 2; name: default (exists) -> pick another name;
        # new name; no editor; no more
        ctx = self.context(["y", "2", "", "3", "tiger_Intel-New_IntelMPI",
                            "n", ""], module_avail=avail)
        with quiet():
            sw.step_toolchains(ctx, "tiger", {"gpus": 0, "type": ""})
        with open(path) as f:
            self.assertEqual(f.read(), before)
        self.assertEqual(ctx.machines, ["tiger_Intel-OneAPI_IntelMPI",
                                        "tiger_Intel-New_IntelMPI"])

    def test_no_modules_writes_the_template(self):
        ctx = self.context(["", "n", ""], cluster="adroit")
        with quiet():
            sw.step_toolchains(ctx, "adroit", {"gpus": 0, "type": ""})
        with open(os.path.join(self.machines, "adroit_GCC_OpenMPI.env")) as f:
            with open(os.path.join(REPO, "machines", "TEMPLATE.env")) as t:
                self.assertEqual(f.read(), t.read())

    def test_committed_env_files_match_what_setup_writes(self):
        # The generated Intel file sets the same flags as tiger's, which
        # was set up and verified by hand.
        with open(os.path.join(REPO, "machines", "TEMPLATE.env")) as f:
            template = f.read()
        mpi, mods = TestModules.mpi(self, "intel-mpi/oneapi/2021.15")
        path = os.path.join(self.dir, "x.env")
        with open(path, "w") as f:
            f.write(sw.env_file_text(template, "x_y",
                                     sw.toolchain(mpi, mods)))
        names = ("ATHENA_CONFIGURE_FLAGS", "ATHENAK_CPU_CMAKE_FLAGS")
        self.assertEqual(
            bench.read_env_vars(path, names),
            bench.read_env_vars(os.path.join(
                REPO, "machines", "tiger_Intel-OneAPI_IntelMPI.env"), names))


class TestWholeSetup(SetupCase):

    def test_new_cluster_from_start_to_verify(self):
        avail = os.path.join(self.dir, "avail.txt")
        with open(avail, "w") as f:
            f.write(TCL_COLUMNS)
        run = fake_run({"sinfo": (0, SINFO),
                        "sacctmgr": (0, "astro|\n")})
        which = fake_which("vim", "g++", "sinfo", "sacctmgr", "sbatch")
        answers = [
            "",         # cluster: della, from the hostname
            "",         # user.ini in ~/.config/glaux (here: home/)
            "",         # account: astro
            "",         # mail: me@princeton.edu
            "n",        # don't edit user.ini
            "n",        # don't edit della.cluster
            "1",        # openmpi/gcc/4.1.6 (default)
            "",         # GPU builds: yes
            "",         # machine name
            "n",        # don't edit the env file
            "",         # no more toolchains
            "y",        # run --verify
        ]
        ctx = self.context(answers, cluster=None, hostname="della-gpu",
                           which=which, run=run, module_avail=avail)
        ctx.slurm_confs = []
        out = io.StringIO()
        with mock.patch.object(bench, "cmd_submit") as submit, \
                mock.patch.object(bench, "cmd_probe") as probe, \
                mock.patch("sys.stdout", out), \
                mock.patch("sys.stderr", io.StringIO()):
            sw.main(types.SimpleNamespace(), ctx)
        args = submit.call_args[0][0]
        self.assertEqual((args.machine, args.verify, args.dry_run),
                         (["della_GCC-CUDA_OpenMPI"], True, False))
        probe.assert_called_once()
        cfg = bench.read_ini(self.configs[1])
        self.assertEqual(cfg["della slurm"]["account"], "astro")
        cl = bench.Cluster("della")
        self.assertEqual((cl.get("account"), cl.cores_per_node,
                          cl.gpus_per_node), ("astro", 112, 4))
        self.assertIn("della_GCC-CUDA_OpenMPI", out.getvalue())
        self.assertIn("collect --verify", out.getvalue())

    def test_dry_run_without_a_terminal_writes_nothing(self):
        before = sorted(os.listdir(self.machines))
        ctx = self.context([], dry_run=True, cluster="della")
        ctx.interactive = False
        out = io.StringIO()
        with mock.patch("sys.stdout", out), \
                mock.patch("sys.stderr", io.StringIO()):
            sw.main(types.SimpleNamespace(), ctx)
        self.assertEqual(sorted(os.listdir(self.machines)), before)
        self.assertFalse(any(os.path.exists(p) for p in self.configs))
        self.assertIn("submit della_GCC_OpenMPI --verify", out.getvalue())

    def test_needs_a_terminal_unless_dry_run(self):
        ctx = self.context([])
        ctx.interactive = False
        with self.assertRaises(SystemExit):
            sw.main(types.SimpleNamespace(), ctx)


if __name__ == "__main__":
    unittest.main()
