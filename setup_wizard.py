"""Guided setup: `./glaux.py setup`.

Walks through the README's quick start: your user.ini, the cluster file
and a toolchain file, then a check of what will run.  Each step is skipped
when its file exists, so running it again shows where you are.

The functions at the top are pure (tested in tests/test_setup.py); the
interactive steps below take a Context, which holds everything that
touches the outside world (environment, `which`, subprocesses, answers).
"""

import argparse
import collections
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys

import glaux
import ui

# --------------------------------------------------------------------------
# Editors
# --------------------------------------------------------------------------
# (label, candidates): the first candidate found on PATH is offered.
EDITORS = [("vim", ["vim", "vi"]), ("neovim", ["nvim"]),
           ("nano", ["nano", "pico"]), ("VS Code", ["code"]),
           ("emacs", ["emacs"])]
OTHER = "other (type a command)"


def editor_argv(command, which):
    """The argv for an editor command line, or None if its program isn't
    found.  VS Code returns at once unless told to --wait."""
    argv = shlex.split(command)
    if not argv or not which(argv[0]):
        return None
    if os.path.basename(argv[0]) == "code" and "--wait" not in argv \
            and "-w" not in argv:
        argv.append("--wait")
    return argv


def editor_choices(env, which):
    """[(label, argv)] of the editors found, $VISUAL and $EDITOR first, then
    vim (or vi), neovim, nano (or pico), VS Code and emacs; the same
    program is offered once.  Ends with (OTHER, None)."""
    out, seen = [], set()

    def add(label, argv):
        path = os.path.realpath(which(argv[0]))
        if path not in seen:
            seen.add(path)
            out.append((label, argv))

    for var in ("VISUAL", "EDITOR"):
        argv = editor_argv(env.get(var, ""), which)
        if argv:
            add("%s ($%s)" % (" ".join(argv), var), argv)
    for label, names in EDITORS:
        for name in names:
            argv = editor_argv(name, which)
            if argv:
                add(label if name == names[0] else "%s (no %s)"
                    % (name, names[0]), argv)
                break
    out.append((OTHER, None))
    return out


def is_emacs(argv):
    return "emacs" in os.path.basename(argv[0])


# --------------------------------------------------------------------------
# user.ini
# --------------------------------------------------------------------------
PLACEHOLDERS = ("<", "you@example.edu")


def user_ini_text(example, cluster, account="", mail_user=""):
    """user.ini.example with the [della ...] sections renamed to `cluster`,
    and account and mail_user filled in (or commented out if empty)."""
    text = example.replace("[della ", "[%s " % cluster)
    if account:
        text = text.replace("# [%s slurm]" % cluster, "[%s slurm]" % cluster)
        text = re.sub(r"(?m)^# account( *)= .*$",
                      lambda m: "account%s= %s" % (m.group(1), account), text)
    text = re.sub(r"(?m)^mail_user = .*$",
                  "mail_user = %s" % mail_user if mail_user
                  else "# mail_user = you@example.edu", text)
    return text


def user_ini_problems(path):
    """What is wrong with a user.ini: parse errors and placeholders."""
    try:
        cfg = glaux.read_ini(path)
    except Exception as e:         # noqa: BLE001  configparser has many error classes
        return ["%s does not parse: %s" % (path, e)]
    out = []
    for sec in cfg.sections():
        for key, value in cfg[sec].items():
            if any(p in value for p in PLACEHOLDERS):
                out.append("[%s] %s = %s is still a placeholder"
                           % (sec, key, value))
    return out


# --------------------------------------------------------------------------
# Clusters
# --------------------------------------------------------------------------
# Princeton Research Computing clusters, as (name, pattern) tried in order
# on each dot-separated label of a Slurm cluster name or hostname.  Login
# nodes carry suffixes (della-gpu, tiger3, adroit5), hence prefixes.
# stellarai comes before stellar, and is also called sai.
CLUSTER_PATTERNS = [
    ("stellarai", r"stellar[-_]?ai|^sai(\d|[-_]|$)"),
    ("stellar", r"^stellar"),
    ("della", r"^della"),
    ("tiger", r"^tiger"),
    ("adroit", r"^adroit"),
    ("citadel", r"^citadel"),
]
PRC_CLUSTERS = tuple(name for name, _ in CLUSTER_PATTERNS)
ALIASES = {"stellar-ai": "stellarai", "sai": "stellarai"}
CLUSTER_NAME = re.compile(r"^[a-z0-9][a-z0-9.-]*$")
SLURM_CONFS = ("/etc/slurm/slurm.conf", "/run/slurm/conf/slurm.conf")


SECURE = re.compile(r"[-_]secure(\d|[-_]|$)")


def match_cluster(text):
    """The known cluster that a name or hostname points to, or None.
    <cluster>-secure is a cluster of its own, not <cluster>."""
    for label in text.lower().split("."):
        for name, pattern in CLUSTER_PATTERNS:
            if re.search(pattern, label):
                return name + "-secure" if SECURE.search(label) else name
    return None


def canonical(name):
    """A cluster name as machines/ uses it: lower case, no '_', aliases
    resolved."""
    name = name.strip().lower().replace("_", "-")
    return ALIASES.get(name, name)


def slurm_cluster_name(text):
    """ClusterName from slurm.conf or `scontrol show config` output."""
    m = re.search(r"(?mi)^\s*ClusterName\s*=\s*(\S+)", text)
    return m.group(1) if m else None


def infer_cluster(env, hostname, slurm_texts=()):
    """(best guess or None, where it came from).  Slurm's own name wins:
    SLURM_CLUSTER_NAME (set inside jobs), then ClusterName from each
    (source, text) in `slurm_texts`, then the hostname."""
    sources = [("$SLURM_CLUSTER_NAME", env.get("SLURM_CLUSTER_NAME"))]
    sources += [(src, slurm_cluster_name(text)) for src, text in slurm_texts]
    host = match_cluster(hostname or "")
    for src, name in sources:
        if name:
            guess = match_cluster(name) or canonical(name)
            # The secure clusters report the base cluster's Slurm name
            # (della-secure says "della"); the hostname tells them apart.
            if host == guess + "-secure":
                return host, "hostname %s (Slurm says %r)" % (hostname, name)
            return (guess, "Slurm cluster name %r from %s" % (name, src))
    name = host
    if name:
        return name, "hostname %s" % hostname
    return None, "hostname %s matches no known cluster" % hostname


def parse_accounts(text):
    """Slurm accounts from `sacctmgr -nP show assoc ... format=account`,
    most associations first."""
    counts = {}
    for line in text.splitlines():
        acct = line.strip().strip("|")
        if acct:
            counts[acct] = counts.get(acct, 0) + 1
    return sorted(counts, key=lambda a: -counts[a])


def most_common(items):
    counts = {}
    for x in items:
        counts[x] = counts.get(x, 0) + 1
    return max(counts, key=lambda x: counts[x]) if counts else None


def cluster_values(nodes):
    """Settings for a .cluster file from glaux.sinfo_nodes(): the most
    common CPU-node and GPU-node shapes, and the partition holding most GPU
    nodes unless that is the default one.  {(section, key): value}, plus
    the GPU type under ("gpu", "type")."""
    cpu = [n for n in nodes.values() if not n[1]] or list(nodes.values())
    gpu = [n for n in nodes.values() if n[1]]
    out = {("node:cpu", "cores_per_node"): most_common(n[0] for n in cpu),
           ("node:gpu", "gpus_per_node"): 0}
    if gpu:
        cores, gpus, kind = most_common(n[:3] for n in gpu)
        part = most_common(p for n in gpu for p in n[3])
        out.update({("node:gpu", "gpus_per_node"): gpus,
                    ("node:gpu", "cores_per_node"): cores,
                    ("gpu", "type"): kind,
                    ("node:gpu", "partition"):
                        "" if not part or part.endswith("*") else part})
    return out


def set_ini_values(text, values):
    """Replace `key = value` lines of an INI text, keeping comments and
    layout.  `values` is {(section, key): value}; other keys are ignored."""
    out, section = [], None
    for line in text.splitlines(True):
        m = re.match(r"\[([^]]+)\]", line)
        if m:
            section = m.group(1)
        m = re.match(r"(\s*(\w+)\s*=)( *)([^#\n]*?)( *#.*)?(\n?)$", line)
        if m and (section, m.group(2)) in values:
            value = str(values[(section, m.group(2))])
            gap = m.group(3) or (" " if value else "")
            comment = m.group(5) or ""
            if comment:         # keep the comment where it was if possible
                width = len(m.group(4)) + len(comment) - len(comment.lstrip())
                value += " " * max(1, width - len(value))
            line = m.group(1) + gap + value + comment.lstrip() + m.group(6)
        out.append(line)
    return "".join(out)


EXAMPLE_TOOLCHAIN = re.compile(r"(?ms)^# >>> example toolchain.*?"
                               r"^# <<< example toolchain\n\n?")
NODE_GPU = re.compile(r"(?ms)^\[node:gpu\]\n.*?(?=^\[|\Z)")


def cluster_file_text(template, cluster, values):
    """TEMPLATE.cluster filled in for `cluster` (from sinfo if `values`),
    without its example toolchain, and without a GPU node type if sinfo
    shows no GPUs."""
    text = template.replace(
        "# Copy to machines/<cluster>.cluster and fill in.",
        "# Written by `glaux.py setup`%s; check with\n"
        "# `%s probe %s`." % (" from sinfo" if values else
                              " (fill in cores and GPUs)", glaux.command(),
                              cluster))
    text = text.replace("<cluster>", cluster)
    text = EXAMPLE_TOOLCHAIN.sub("", text)
    if values and not values.get(("node:gpu", "gpus_per_node")):
        text = NODE_GPU.sub("", text)
    return set_ini_values(text, values)


def example_toolchain(template, cluster):
    """The template's example toolchain section, for a cluster file that
    has no toolchain yet."""
    m = EXAMPLE_TOOLCHAIN.search(template)
    if not m:
        return ""
    lines = m.group(0).splitlines(True)[1:-1]       # without the markers
    return "".join(lines).replace("<cluster>", cluster)


def add_toolchain(text, section):
    """`text` of a cluster file with a toolchain section added before
    [paths] (else at the end)."""
    section = section.rstrip("\n") + "\n\n"
    m = re.search(r"(?m)^\[paths\]", text)
    if not m:
        return text.rstrip("\n") + "\n\n" + section
    return text[:m.start()] + section + text[m.start():]


def cluster_problems(path):
    """What is wrong with a .cluster file: syntax, node numbers, toolchains
    that list unknown nodes or build nothing."""
    try:
        cfg = glaux.read_ini(path)
        nodes = glaux.node_sections(cfg, "node")
        toolchains = glaux.node_sections(cfg, "toolchain")
        for name, conf in nodes.items():
            if int(conf.get("cores_per_node", 0)) <= 0:
                return ["%s: node %s: cores_per_node must be > 0"
                        % (path, name)]
            int(conf.get("gpus_per_node", 0) or 0)
            int(conf.get("max_nodes", 1))
    except Exception as e:         # noqa: BLE001  configparser has many error classes
        return ["%s: %s" % (path, e)]
    if not nodes:
        return ["%s: no [node:<name>] section" % path]
    out = []
    for name, conf in toolchains.items():
        for node in conf.get("nodes", "").replace(",", " ").split():
            if node not in nodes:
                out.append("%s: toolchain %s lists unknown node %s"
                           % (path, name, node))
        if not any(conf.get(k) for k in ("athena", "athenak_cpu",
                                         "athenak_gpu")):
            out.append("%s: toolchain %s sets no build flags, so nothing "
                       "would be built" % (path, name))
    return out


# --------------------------------------------------------------------------
# Modules and toolchains
# --------------------------------------------------------------------------
Module = collections.namedtuple("Module", "full family middle version default")

MODULE_NAME = re.compile(r"^[A-Za-z0-9][\w.+-]*(/[\w.+-]+)+$")
# Markers after a name, attached or not: (D), (L,D), (default), <aliases>.
MARKER = re.compile(r"\(([\w,]+)\)$|<[^>]*>$")


def parse_module_avail(text):
    """[Module] from `module avail` or `module -t avail` output, Lmod or
    Tcl Environment Modules, in either column or terse format.  Headers,
    footers and names without a '/' are skipped; each module is listed
    once, default if any listing marked it (D) or (default)."""
    found = collections.OrderedDict()
    last = None
    for token in text.split():
        default = False
        while True:
            m = MARKER.search(token)
            if not m:
                break
            flags = (m.group(1) or "").split(",")
            default |= "D" in flags or "default" in flags
            token = token[:m.start()]
        if not token:                       # a marker on its own
            if default and last:
                found[last] = found[last]._replace(default=True)
            continue
        if not MODULE_NAME.match(token):
            last = None
            continue
        parts = token.split("/")
        old = found.get(token)
        found[token] = Module(token, parts[0], tuple(parts[1:-1]), parts[-1],
                              default or bool(old and old.default))
        last = token
    return list(found.values())


Shown = collections.namedtuple("Shown", "loads prereqs conflicts")


def parse_module_show(text):
    """What a modulefile asks of others, from `module show` output, each
    list in order and once: modules it loads itself (Tcl `module load` or
    `module add`; Lmod load, depends_on, always_load), modules or bare
    families that must be loaded first (`prereq`, the first of
    alternatives), and families it can't be loaded with (`conflict`)."""
    loads, prereqs, conflicts = [], [], []
    for line in text.splitlines():
        line = line.strip()
        into, names = None, []
        m = re.match(r"module\s+(?:load|add)\s+(.+)$", line)
        if m:
            into, names = loads, m.group(1).split()
        m = re.match(r"(prereq|conflict)\s+(.+)$", line)
        if m:
            into = prereqs if m.group(1) == "prereq" else conflicts
            names = m.group(2).split()
        m = re.match(r"(load|depends_on|always_load|prereq|conflict)"
                     r"\s*\((.*)\)", line)
        if m:
            into = {"prereq": prereqs, "conflict": conflicts}.get(
                m.group(1), loads)
            names = re.findall(r"[\"']([^\"']+)[\"']", m.group(2))
        if into is prereqs:
            names = names[:1]
        for name in names:
            if not name.startswith("-") and name not in into:
                into.append(name)
    return Shown(loads, prereqs, conflicts)


def family(name):
    return name.split("/", 1)[0]


def version_key(version):
    """Sort key for versions such as 2021.15, 4.1.6 or 12.6."""
    return [(0, int(x), "") if x.isdigit() else (1, 0, x)
            for x in re.split(r"[.\-_]", version)]


def best(modules):
    """The default module, else the highest version, or None."""
    return max(modules, key=lambda m: (m.default, version_key(m.version)),
               default=None)


MPI_FAMILIES = collections.OrderedDict([("openmpi", "OpenMPI"),
                                        ("intel-mpi", "IntelMPI")])

# Compiler (as named inside MPI module names) -> (label for machine names,
# Athena++'s --cxx, the MPI wrapper for Intel MPI).  Also the order MPI
# modules are offered in.  Open MPI's wrapper is always mpicxx.
COMPILERS = collections.OrderedDict([
    ("gcc", ("GCC", "g++", "mpicxx")),          # Intel MPI's mpicxx is g++
    ("oneapi", ("Intel-OneAPI", "icpx", "mpiicpx")),
    ("intel-classic", ("Intel-Classic", "icpc", "mpiicpc")),
    ("aocc", ("AOCC", "aocc", "mpicxx")),
    ("nvhpc", ("NVHPC", "nvc++", "mpicxx")),
])

# GPU type from sinfo's GRES -> Kokkos architecture.
KOKKOS_ARCH = {"v100": "VOLTA70", "a100": "AMPERE80", "h100": "HOPPER90",
               "h200": "HOPPER90", "gh200": "HOPPER90", "l40s": "ADA89",
               "b200": "BLACKWELL100", "mi250": "AMD_GFX90A",
               "mi250x": "AMD_GFX90A", "mi300a": "AMD_GFX942"}


def kokkos_arch(gpu_type):
    """Kokkos arch for a GPU type such as "h100", or None if unknown."""
    return KOKKOS_ARCH.get((gpu_type or "").lower())


def split_version(token):
    """'intel-classic-2023.2.3' -> ('intel-classic', '2023.2.3'): the
    version follows the last '-' that comes before a digit.  ('gcc', None)
    for a token without one."""
    m = re.match(r"^(.+?)-(\d[\w.]*)$", token)
    return (m.group(1), m.group(2)) if m else (token, None)


MpiParts = collections.namedtuple("MpiParts", "compiler version cuda")


def mpi_parts(mpi):
    """What an MPI module's name says it was built with, e.g.
    openmpi/cuda-12.6/nvhpc-24.11/4.1.6 -> ('nvhpc', '24.11', '12.6').
    The compiler is None if the name doesn't say."""
    compiler = version = cuda = None
    for token in mpi.middle:
        name, ver = split_version(token)
        if name == "cuda" and cuda is None:
            cuda = ver
        elif compiler is None:
            compiler, version = name.lower(), ver
    return MpiParts(compiler, version, cuda)


def compiler_of(mpi):
    return mpi_parts(mpi).compiler


# Compilers that can host nvcc for AthenaK's CUDA builds.  nvcc_wrapper
# runs nvcc with NVCC_WRAPPER_DEFAULT_COMPILER as host compiler
# (codes/athenak/kokkos/bin/nvcc_wrapper:22), and Kokkos keeps the host
# compiler's identity, NVHPC included, for host flags
# (kokkos/cmake/kokkos_compiler_id.cmake:66-68, 260-263;
# kokkos/cmake/kokkos_arch.cmake:270-272).  nvc++ as the CUDA compiler
# itself is only an internal, default-off Kokkos option
# (kokkos/cmake/kokkos_enable_options.cmake:39), so it is not used.
CUDA_HOSTS = ("gcc", "nvhpc")


def unsupported(mpi):
    """Why setup can't make a toolchain from this MPI module, or None."""
    parts = mpi_parts(mpi)
    if parts.cuda and parts.compiler not in (None,) + CUDA_HOSTS:
        return ("CUDA with %s: AthenaK's GPU builds here use nvcc_wrapper "
                "with %s as host compiler" % (parts.compiler,
                                              " or ".join(CUDA_HOSTS)))
    return None


def module_for(modules, families, version=None):
    """The module of one of `families` with this version, else the best
    one of them; None if there is none."""
    mods = [m for m in modules if m.family in families]
    exact = [m for m in mods if version and m.version == version]
    return best(exact or mods)


def matches(token, name, version):
    """Whether a name-version token in a module path (gcc, oneapi-2024.2,
    openmpi-4.1.6) is `name`, with `version` if both give one."""
    tname, tver = split_version(token)
    return tname == name and (not tver or not version or tver == version)


# `unchecked`: [(module, why)] for modules whose `module show` wasn't read.
Toolchain = collections.namedtuple(
    "Toolchain", "name modules compiler cxx mpicxx hdf5 cuda arch unchecked")

NO_MODULE_SHOW = "module show unavailable"


def resolve_prereq(prereq, modules, planned, hint=None):
    """The module a `prereq` means.  A bare family (prereq nvhpc) never
    becomes `module load nvhpc`, which would load the default: it is the
    version `hint` names (from the MPI's compiler token), else a module of
    that family already planned, else the best one available."""
    if "/" in prereq:
        return prereq
    if hint and hint[0] == prereq and hint[1]:
        exact = module_for(modules, (prereq,), hint[1])
        if exact and exact.version == hint[1]:
            return exact.full
    for name in planned:
        if family(name) == prereq:
            return name
    found = best([m for m in modules if m.family == prereq])
    return found.full if found else None


def with_dependencies(planned, modules, deps, hint=None):
    """(load list, unchecked, notes) for `planned` modules in order, each
    preceded by its prereqs (resolved, and theirs in turn) and the modules
    it loads itself, once each.  deps(module) is a Shown, or a string
    saying why it is unknown; without `deps` nothing is checked."""
    out, unchecked, notes = [], [], []

    def add(name, query=True):
        if name in out:
            return
        info = deps(name) if deps and query else (
            NO_MODULE_SHOW if query else None)
        if isinstance(info, str):
            unchecked.append((name, info))
        elif info:
            for p in info.prereqs:
                target = resolve_prereq(p, modules, out + planned, hint)
                if target is None:
                    notes.append("%s needs %s, which was not found"
                                 % (name, p))
                elif target != name:
                    add(target)
            for dep in info.loads:
                add(dep, query=False)
        out.append(name)

    for name in planned:
        add(name)
    return out, unchecked, notes


def load_conflicts(load, deps):
    """[(a, b)]: modules in `load` whose `conflict` lines name another's
    family.  A family conflicting with itself means one version at a
    time, so only other modules of that family count."""
    out = []
    for a in load:
        info = deps(a) if deps else None
        if not isinstance(info, Shown):
            continue
        for b in load:
            if b != a and family(b) in info.conflicts:
                out.append((a, b))
    return out


def toolchain(mpi, modules, compiler=None, deps=None):
    """The toolchain an MPI module implies: modules to load (compiler,
    CUDA, MPI, matching HDF5) and the compiler commands.  `compiler`
    overrides the one in the module's name.  The system gcc needs no
    module.  A CUDA-aware MPI (openmpi/cuda-12.6/gcc/...) loads the same
    cudatoolkit version and makes a CUDA toolchain (Kokkos arch still to
    be set).  deps(module) gives a module's `module show` (a Shown, or why
    it is unknown); what each module loads or needs first is loaded
    explicitly before it (see with_dependencies)."""
    parts = mpi_parts(mpi)
    comp = compiler or parts.compiler or "gcc"
    label, cxx, intel_wrapper = COMPILERS.get(comp, (comp.upper(), "g++",
                                                     "mpicxx"))
    load = []
    if comp == "oneapi":
        oneapi = module_for(modules, ("intel-oneapi",), parts.version)
        intel = module_for(modules, ("intel",),
                           parts.version or (oneapi and oneapi.version))
        load += [m.full for m in (oneapi, intel) if m]
    elif comp != "gcc" or parts.version:
        own = module_for(modules, (comp,) if comp != "gcc"
                         else ("gcc", "gcc-toolset"), parts.version)
        if own:
            load.append(own.full)
    cuda = None
    if parts.cuda:
        cuda = module_for(modules, ("cudatoolkit", "cuda"), parts.cuda)
        if cuda:
            # After the compiler: nvhpc puts its own CUDA's nvcc on PATH,
            # and the cudatoolkit's must come first.
            load.append(cuda.full)
            label += "-CUDA"
    load.append(mpi.full)
    mpicxx = intel_wrapper if mpi.family == "intel-mpi" else "mpicxx"
    # HDF5 built with this compiler and this MPI (and its version), e.g.
    # hdf5/oneapi-2024.2/intel-mpi/1.14.4.  None for a CUDA-aware MPI:
    # PRC's HDF5 modules are built against the plain one.
    hdf5 = None
    # TODO: allow HDF5 with CUDA-aware MPIs once it is known whether PRC's
    # hdf5/<compiler>/openmpi-<ver> modules load alongside them.
    if not parts.cuda:
        hdf5 = best([m for m in modules if m.family == "hdf5"
                     and any(matches(t, comp, parts.version)
                             for t in m.middle)
                     and any(matches(t, mpi.family, mpi.version)
                             for t in m.middle)])
    if hdf5:
        load.append(hdf5.full)
    load, unchecked, notes = with_dependencies(
        load, modules, deps, (parts.compiler, parts.version))
    # The MPI version tells toolchains with the same compiler apart.
    name = "%s_%s-%s" % (re.sub(r"[^A-Za-z0-9.-]", "-", label),
                         MPI_FAMILIES[mpi.family],
                         re.sub(r"[^A-Za-z0-9.-]", "-", mpi.version))
    return Toolchain(name, load, comp, cxx, mpicxx, bool(hdf5),
                     cuda.full if cuda else None, None, unchecked + [
                         (n, "") for n in notes])


def mpi_modules(modules, gpus=0):
    """MPI modules that setup can use (PRC names them <mpi>/[cuda-<ver>/]
    <compiler>[-<ver>]/<version>).  Defaults first.  On a cluster with
    GPUs, CUDA-aware ones come next: nvhpc builds first, newest CUDA first
    (on della, openmpi/cuda-12.9/nvhpc-25.5/4.1.8); without GPUs they
    come last.  Then those with a matching HDF5; then by MPI, compiler and
    newest version."""
    comps = list(COMPILERS)

    def newest(version):
        return [(-a, -b, c) for a, b, c in version_key(version or "0")]

    def key(m):
        parts = mpi_parts(m)
        cuda_first = bool(parts.cuda) and bool(gpus)
        return (not m.default, bool(parts.cuda) != bool(gpus),
                cuda_first and parts.compiler != "nvhpc",
                newest(parts.cuda) if cuda_first else [],
                not toolchain(m, modules).hdf5,
                list(MPI_FAMILIES).index(m.family),
                comps.index(parts.compiler) if parts.compiler in comps
                else len(comps), parts.compiler or "", newest(m.version))
    return sorted((m for m in modules if m.family in MPI_FAMILIES
                   and not unsupported(m)), key=key)


def cuda_module(modules):
    return best([m for m in modules if m.family in ("cudatoolkit", "cuda")])


def with_cuda(tc, cuda, arch=None):
    """`tc` (built without CUDA) plus a CUDA module, for AthenaK GPU
    builds."""
    label, mpi = tc.name.split("_", 1)
    return tc._replace(name="%s-CUDA_%s" % (label, mpi),
                       modules=tc.modules + [cuda.full], cuda=cuda.full,
                       arch=arch)


def toolchain_name(tc):
    """The section name of a toolchain (no '_': it separates the parts of
    a machine name)."""
    return tc.name.replace("_", "-")


def toolchain_section(tc, nodes):
    """The [toolchain:<name>] section for a toolchain, for `nodes` (a list
    of node type names).  Section names cannot contain '_'."""
    athena = "--cxx=%s" % tc.cxx
    if tc.mpicxx != "mpicxx":
        athena += " --mpiccmd=%s" % tc.mpicxx
    lines = [("# Written by `glaux.py setup` from `module avail`.  Check it "
              "with"),
             "# `%s submit <machine> --verify`." % glaux.command(),
             "[toolchain:%s]" % toolchain_name(tc),
             "nodes       = %s" % " ".join(nodes),
             "modules     = %s" % " ".join(tc.modules)]
    lines += ["# Dependencies of %s not checked (%s)" % (m, why) if why
              else "# %s" % m for m, why in tc.unchecked]
    lines += ["env         = OMP_PROC_BIND=close",
              "              OMP_PLACES=cores"]
    lines += ["athena      = " + athena,
              "athena_hdf5 = " + ("-hdf5 --hdf5_path=${HDF5DIR:-} "
                                  "--lib_path=${HDF5DIR:-}/lib64"
                                  if tc.hdf5 else ""),
              "athenak_cpu = -DCMAKE_CXX_COMPILER=%s -DAthena_ENABLE_MPI=ON "
              "-DKokkos_ARCH_NATIVE=ON" % tc.mpicxx]
    if tc.cuda and tc.arch:
        lines += [("# nvcc_wrapper calls the MPI compiler wrapper as its host "
                   "compiler."),
                  "env_gpu     = NVCC_WRAPPER_DEFAULT_COMPILER=%s" % tc.mpicxx,
                  "athenak_gpu = -DCMAKE_CXX_COMPILER=@ATHENAK@/kokkos/bin/"
                  "nvcc_wrapper -DAthena_ENABLE_MPI=ON "
                  "-DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_%s=ON" % tc.arch]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Interactive steps
# --------------------------------------------------------------------------
def run_cmd(argv, timeout=60):
    """(returncode, stdout + stderr) of a command; (127, message) if it
    can't run or times out."""
    try:
        p = subprocess.Popen(argv, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT,
                             universal_newlines=True)
    except OSError as e:
        return 127, str(e)
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        p.communicate()
        return 124, "timed out after %d s" % timeout
    return p.returncode, out


class Context:
    """Everything the steps need from outside: options, environment,
    `which`, command runners, a hostname and the repository checkout.
    Tests replace them."""

    def __init__(self, args, env=None, which=shutil.which, run=run_cmd,
                 hostname=None, interactive=None, call=subprocess.call,
                 repo=None):
        self.dry_run = getattr(args, "dry_run", False)
        self.cluster = getattr(args, "cluster", None)
        self.module_avail = getattr(args, "module_avail", None)
        self.module_show = getattr(args, "module_show", None)
        self.rebuild = getattr(args, "rebuild", False)
        self.debug = getattr(args, "debug", False)
        self.shown = {}             # module -> its dependencies, or None
        self.env = os.environ if env is None else env
        self.which = which
        self.run = run              # captures output, with a timeout
        self.call = call            # on the terminal (editor, git)
        self.repo = glaux.REPO if repo is None else repo
        self.hostname = socket.gethostname() if hostname is None else hostname
        self.slurm_confs = [p for p in (self.env.get("SLURM_CONF"),)
                            + SLURM_CONFS if p]
        self.nodes = None           # glaux.sinfo_nodes(), once read
        self.interactive = (sys.stdin.isatty() if interactive is None
                            else interactive)
        self.editor = None          # argv, once chosen
        self.machines = []          # machines set up in this session

    # Questions: without a terminal (only allowed with --dry-run) every
    # answer is the default.
    def ask(self, prompt, default=None):
        if not self.interactive:
            if default is None:
                sys.exit("%s: no default without a terminal" % prompt)
            ui.info("%s: %s" % (prompt, default))
            return default
        return ui.ask(prompt, default)

    def confirm(self, prompt, default=False):
        if not self.interactive:
            ui.info("%s: %s" % (prompt, "yes" if default else "no"))
            return default
        return ui.confirm(prompt, default)

    def choose(self, prompt, options, default=0):
        if not self.interactive:
            o = options[default]
            ui.info("%s: %s" % (prompt.rstrip(":"),
                                o[0] if isinstance(o, tuple) else o))
            return o[1] if isinstance(o, tuple) else o
        return ui.choose(prompt, options, default)

    # Files
    def write(self, path, text):
        """Write a new file (never overwrites; callers check first)."""
        if self.dry_run:
            ui.info("[dry-run] would write %s:" % path)
            ui.info("".join("    | " + line
                            for line in text.splitlines(True)))
            return
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(path, "x") as f:
            f.write(text)
        ui.info("Wrote %s" % path)

    def rewrite(self, path, text):
        """Replace the text of an existing file the user can edit (the
        cluster file, which this session wrote or the user owns)."""
        with open(path, "w") as f:
            f.write(text)
        ui.info("Updated %s" % path)

    def pick_editor(self):
        choices = editor_choices(self.env, self.which)
        while True:
            argv = self.choose("Which editor?", choices)
            if argv is None:
                argv = editor_argv(self.ask("Editor command"), self.which)
                if argv is None:
                    ui.warn("not found on PATH")
                    continue
            vim = editor_argv("vim", self.which) or editor_argv("vi",
                                                                self.which)
            if is_emacs(argv) and vim and \
                    self.confirm("Would you rather try vim?", False):
                argv = vim
            return argv

    def edit(self, path, check=None):
        """Open `path` in the editor (chosen once per session), then offer
        to reopen it while `check(path)` reports problems."""
        if not self.confirm("Open %s in an editor?" % path, True):
            return
        if self.dry_run:
            ui.info("[dry-run] would open %s in an editor" % path)
            return
        if self.editor is None:
            self.editor = self.pick_editor()
        while True:
            rc = self.call(self.editor + [path])
            if rc:
                ui.warn("%s exited with %d" % (self.editor[0], rc))
            problems = check(path) if check else []
            for p in problems:
                ui.warn(p)
            if not problems or not self.confirm("Edit it again?", True):
                return


def step_submodules(ctx):
    ui.heading("Codes (git submodules)")
    missing = [p for p in ("codes/athena/configure.py",
                           "codes/athenak/CMakeLists.txt",
                           "codes/athenak/kokkos/CMakeLists.txt")
               if not os.path.exists(os.path.join(ctx.repo, p))]
    if not missing:
        ui.info("Athena++ and AthenaK are checked out.")
        return
    ui.info("Missing: %s" % ", ".join(missing))
    cmd = ["git", "-C", ctx.repo, "submodule", "update", "--init",
           "--recursive"]
    if not ctx.confirm("Run `%s`?" % " ".join(cmd[3:]), True):
        return
    if ctx.dry_run:
        ui.info("[dry-run] would run %s" % " ".join(cmd))
    elif ctx.call(cmd):
        ui.warn("git submodule update failed; run it yourself")


def slurm_texts(ctx):
    """[(source, text)] for infer_cluster: slurm.conf files, else
    `scontrol show config`."""
    out = []
    for path in ctx.slurm_confs:
        try:
            with open(path, errors="replace") as f:
                out.append((path, f.read()))
        except OSError:
            pass
    if not out and ctx.which("scontrol"):
        rc, text = ctx.run(["scontrol", "show", "config"])
        if rc == 0:
            out.append(("scontrol show config", text))
    return out


def choose_cluster(ctx):
    """The cluster's name: --cluster, or a confirmed or corrected guess."""
    ui.heading("Cluster")
    if ctx.cluster:
        name = canonical(ctx.cluster)
        ui.info("Cluster %s (from --cluster)" % name)
    else:
        guess, why = infer_cluster(ctx.env, ctx.hostname, slurm_texts(ctx))
        ui.info("Best guess: %s (%s)" % (guess or "none", why))
        ui.info("Clusters with a machines/ file: %s"
                % (", ".join(glaux.known_clusters()) or "none"))
        name = None
        if not guess and not ctx.interactive:
            sys.exit("Cannot guess the cluster: pass --cluster")
    while not name or not CLUSTER_NAME.match(name):
        if name:
            ui.warn("use lower-case letters, digits, '.' and '-' only")
        name = canonical(ctx.ask("Cluster name (Enter for the guess)", guess)
                         or "")
    return name


def guess_account(ctx):
    """Your Slurm account with the most associations, or ""."""
    user = ctx.env.get("USER")
    if not user or not ctx.which("sacctmgr"):
        return ""
    rc, out = ctx.run(["sacctmgr", "-nP", "show", "assoc", "user=%s" % user,
                       "format=account"])
    accounts = parse_accounts(out) if rc == 0 else []
    if len(accounts) > 1:
        ui.info("Your Slurm accounts: %s" % ", ".join(accounts))
    return accounts[0] if accounts else ""


def read_nodes(ctx):
    """glaux.sinfo_nodes() for the whole cluster ({} without Slurm)."""
    if ctx.nodes is None:
        ctx.nodes = {}
        if ctx.which("sinfo"):
            rc, out = ctx.run(glaux.sinfo_cmd())
            if rc == 0:
                ctx.nodes = glaux.sinfo_nodes(out)
            else:
                ui.warn("sinfo failed: %s" % out.strip())
    return ctx.nodes


def step_cluster_file(ctx, cluster):
    """Make machines/<cluster>.cluster if needed.  Returns its GPU facts,
    {"gpus": per node, "type": e.g. "h100"}."""
    ui.heading("Cluster file")
    path = os.path.join(glaux.MACHINES, cluster + ".cluster")
    nodes = read_nodes(ctx)
    values = cluster_values(nodes) if nodes else {}
    gpu_type = values.pop(("gpu", "type"), "")
    if os.path.exists(path):
        types = file_nodes(path)
        gpus = max([n["gpus"] for n in types] or [0])
        ui.info("%s exists: %s cores/node, %d GPUs/node" % (
            os.path.relpath(path, glaux.REPO),
            ", ".join(str(n["cores"]) for n in types) or "?", gpus))
        return {"gpus": gpus, "type": gpu_type}
    if nodes:
        ui.info("From sinfo (%d nodes): %d cores per CPU node; %s" % (
            len(nodes), values[("node:cpu", "cores_per_node")],
            "%d x %s GPUs and %d cores per GPU node, partition %s" % (
                values[("node:gpu", "gpus_per_node")], gpu_type or "?",
                values[("node:gpu", "cores_per_node")],
                values[("node:gpu", "partition")] or "(default)")
            if values[("node:gpu", "gpus_per_node")] else "no GPU nodes"))
    else:
        ui.info("No sinfo here, so fill in cores and GPUs per node by hand.")
    with open(os.path.join(glaux.MACHINES, "TEMPLATE.cluster")) as f:
        template = f.read()
    ctx.write(path, cluster_file_text(template, cluster, values))
    ctx.edit(path, cluster_problems)
    if ctx.dry_run or not os.path.exists(path):
        gpus = values.get(("node:gpu", "gpus_per_node"), 0)
    else:
        gpus = max([n["gpus"] for n in file_nodes(path)] or [0])
    return {"gpus": gpus, "type": gpu_type}


def file_nodes(path):
    """[{"name", "cores", "gpus"}] for the node types of a cluster file."""
    out = []
    for name, c in glaux.node_sections(glaux.read_ini(path), "node").items():
        try:
            out.append({"name": name, "cores": int(c.get("cores_per_node", 0)),
                        "gpus": int(c.get("gpus_per_node") or 0)})
        except ValueError:
            out.append({"name": name, "cores": 0, "gpus": 0})
    return out


def read_modules(ctx):
    """[Module] from --module-avail FILE or `module -t avail` ([] if there
    is no module command)."""
    if ctx.module_avail:
        with open(ctx.module_avail) as f:
            return parse_module_avail(f.read())
    rc, out = ctx.run(["bash", "-lc", "module -t avail 2>&1"], timeout=120)
    modules = parse_module_avail(out) if rc == 0 else []
    if not modules:
        ui.warn("`module -t avail` found no modules%s" % (
            ": %s" % out.strip().splitlines()[-1] if out.strip() else ""))
    return modules


def module_deps(ctx, name):
    """`module show name` as a Shown, from the module command or a file
    show-<name with / as ->.txt in --module-show DIR; or a string saying
    why it is unknown."""
    if name in ctx.shown:
        return ctx.shown[name]
    if ctx.module_show:
        path = os.path.join(ctx.module_show,
                            "show-%s.txt" % name.replace("/", "-"))
        if os.path.exists(path):
            with open(path) as f:
                result = parse_module_show(f.read())
        else:
            result = "no saved module show"
    elif ctx.module_avail:
        result = NO_MODULE_SHOW
    else:
        rc, out = ctx.run(["bash", "-lc", "module show %s 2>&1"
                           % shlex.quote(name)], timeout=60)
        if rc in (124, 127):
            result = NO_MODULE_SHOW
        elif rc or re.search(r"(?m)^\s*ERROR", out):
            result = "module show reported an error"
        else:
            result = parse_module_show(out)
    ctx.shown[name] = result
    return result


def pick_arch(ctx, gpu):
    arch = kokkos_arch(gpu["type"])
    if arch:
        ui.info("GPU %s: Kokkos arch %s" % (gpu["type"], arch))
        return arch
    return ctx.choose("Kokkos arch for %s GPUs:" % (gpu["type"] or "these"),
                      sorted(set(KOKKOS_ARCH.values())))


def pick_toolchain(ctx, modules, gpu):
    """A Toolchain chosen from the MPI modules, or None for a bare
    template."""
    for m in modules:
        if m.family in MPI_FAMILIES and unsupported(m):
            ui.info("Skipping %s: %s." % (m.full, unsupported(m)))
    mpis = mpi_modules(modules, gpu["gpus"])
    if not mpis:
        ui.info("No MPI modules found.")
        return None

    def label(m):
        tc = toolchain(m, modules)
        tags = [t for t, on in (("default", m.default), ("CUDA", tc.cuda),
                                ("HDF5", tc.hdf5)) if on]
        return m.full + (" (%s)" % ", ".join(tags) if tags else "")
    mpi = ctx.choose(
        "MPI module (its name sets the compiler; CUDA-aware ones give GPU "
        "builds):", [(label(m), m) for m in mpis]
        + [("none of these: edit the template", None)])
    if mpi is None:
        return None
    comp = compiler_of(mpi)
    if comp is None:
        comp = ctx.choose("%s doesn't name its compiler; which is it?"
                          % mpi.full, list(COMPILERS))
    deps = lambda name: module_deps(ctx, name)
    tc = toolchain(mpi, modules, comp, deps=deps)
    for a, b in load_conflicts(tc.modules, deps):
        ui.warn("%s conflicts with %s: edit the cluster file" % (a, b))
    if comp == "gcc" and not ctx.which("g++"):
        ui.warn("no g++ on PATH: add a gcc module to the toolchain")
    if tc.cuda:
        return tc._replace(arch=pick_arch(ctx, gpu))
    cuda = cuda_module(modules)
    cuda_aware = any(mpi_parts(m).cuda for m in mpis)
    if gpu["gpus"] and cuda and comp == "gcc" and not cuda_aware and \
            ctx.confirm("Add AthenaK GPU builds with %s?" % cuda.full, True):
        tc = with_cuda(tc, cuda, pick_arch(ctx, gpu))
    elif gpu["gpus"]:
        ui.info("No GPU builds with this toolchain%s." % (
            ": pick a CUDA-aware MPI in another round for them"
            if cuda_aware else ""))
    return tc


def step_toolchains(ctx, cluster, gpu):
    """Add [toolchain:*] sections to machines/<cluster>.cluster."""
    ui.heading("Toolchains")
    path = os.path.join(glaux.MACHINES, cluster + ".cluster")
    exists = os.path.exists(path)
    have = glaux.cluster_machines(cluster) if exists else []
    ctx.machines += have
    types = file_nodes(path) if exists else [
        {"name": "cpu", "cores": 0, "gpus": 0}] + (
        [{"name": "gpu", "cores": 0, "gpus": gpu["gpus"]}]
        if gpu["gpus"] else [])
    cpu_nodes = [n["name"] for n in types if not n["gpus"]]
    gpu_nodes = [n["name"] for n in types if n["gpus"]]
    if not cpu_nodes:
        ui.warn("%s has no CPU-only node type: add toolchains to it by "
                "hand." % os.path.relpath(path, glaux.REPO))
        return
    if have:
        ui.info("Existing: %s" % ", ".join(have))
        if not ctx.confirm("Set up another toolchain?", False):
            return
    modules = None
    while True:
        if modules is None:
            modules = read_modules(ctx)
        tc = pick_toolchain(ctx, modules, gpu)
        if tc is None:
            with open(os.path.join(glaux.MACHINES, "TEMPLATE.cluster")) as f:
                section = example_toolchain(f.read(), cluster)
            names = ["GCC-OpenMPI"]
            nodes = [cpu_nodes[0]]
        else:
            names = [toolchain_name(tc)]
            nodes = [gpu_nodes[0] if tc.cuda and tc.arch and gpu_nodes
                     else cpu_nodes[0]]
            section = toolchain_section(tc, nodes)
        name = names[0]
        existing = glaux.node_sections(glaux.read_ini(path), "toolchain") \
            if exists else {}
        while True:
            name = ctx.ask("Toolchain name", name)
            if not re.fullmatch(r"[A-Za-z0-9.-]+", name):
                ui.warn("use letters, digits, '.' and '-' only (no '_')")
            elif name in existing:
                what = ctx.choose("[toolchain:%s] exists:" % name,
                                  [("use it", "use"), ("edit it", "edit"),
                                   ("pick another name", "rename")])
                if what == "edit":
                    ctx.edit(path, cluster_problems)
                if what != "rename":
                    break
            else:
                text = section.replace("[toolchain:%s]" % names[0],
                                       "[toolchain:%s]" % name)
                if ctx.dry_run or not exists:
                    ui.info("[dry-run] would add to %s:" % path)
                    ui.info("".join("    | " + line
                                    for line in text.splitlines(True)))
                else:
                    with open(path) as f:
                        ctx.rewrite(path, add_toolchain(f.read(), text))
                ctx.edit(path, cluster_problems)
                break
        machine = "%s_%s_%s" % (cluster, nodes[0], name)
        if machine not in ctx.machines:
            ctx.machines.append(machine)
        if not ctx.confirm("Set up another toolchain?", False):
            return


def step_user_ini(ctx, cluster):
    ui.heading("Your settings (user.ini)")
    path = glaux.user_config()
    if path:
        ui.info("Using %s" % path)
        for p in user_ini_problems(path):
            ui.warn(p)
        if ctx.confirm("Edit it?", False):
            ctx.edit(path, user_ini_problems)
        return
    home, repo = [os.path.expanduser(p) for p in reversed(glaux.USER_CONFIGS)]
    path = ctx.choose("Where should your user.ini go?", [
        ("%s (survives a fresh clone)" % home, home),
        ("%s (this clone only, git-ignored)" % repo, repo)])
    account = ctx.ask("Slurm account (blank: your default)",
                      guess_account(ctx))
    user = ctx.env.get("USER", "")
    mail = ctx.ask("Email for failed-job mail (blank: none)",
                   "%s@princeton.edu" % user
                   if user and re.sub(r"-secure$", "", cluster) in PRC_CLUSTERS
                   else "")
    with open(os.path.join(glaux.REPO, "user.ini.example")) as f:
        example = f.read()
    ctx.write(path, user_ini_text(example, cluster, account, mail))
    if not ctx.dry_run:
        ctx.edit(path, user_ini_problems)


def step_check(ctx, cluster):
    ui.heading("Check")
    if os.path.exists(os.path.join(glaux.MACHINES, cluster + ".cluster")) \
            and ctx.which("sinfo"):
        glaux.cmd_probe(argparse.Namespace(cluster=[cluster]))
    known = glaux.known_machines()
    have = [m for m in ctx.machines if m in known]
    if not have:
        ui.info("Nothing to check yet%s." % (
            " (dry run: no files written)" if ctx.dry_run else ""))
        return
    glaux.cmd_list(argparse.Namespace(machine=have, verbose=False))


def step_verify(ctx):
    """Offer `submit --verify` for the machines set up, and say what next."""
    ui.heading("Verify")
    known = glaux.known_machines()
    have = [m for m in ctx.machines if m in known]
    names = " ".join(have or ctx.machines) or "<machine>"
    cmd = "%s submit %s --verify%s%s" % (
        glaux.command(), names, " --rebuild" if ctx.rebuild else "",
        " --debug" if ctx.debug else "")
    if have and ctx.which("sbatch") and ctx.confirm(
            "Run `%s` now?  It first %s every executable (on the login "
            "node unless the cluster builds as jobs), which takes a while."
            % (cmd, "recompiles" if ctx.rebuild else "compiles missing"),
            True):
        glaux.cmd_submit(argparse.Namespace(
            machine=have, bench=None, device=None, dry_run=ctx.dry_run,
            build_mode=None, time=None, rebuild=ctx.rebuild, no_build=False,
            debug=ctx.debug,
            verify=True, profiler="none", profile_steps="last"))
        ui.info("\nWhen the jobs finish, the PASS/FAIL table is in the "
                "verify-report job's report.out (or run  "
                "%s collect --verify)." % glaux.command())
        return
    if have and not ctx.which("sbatch"):
        ui.info("No sbatch here: run this on the cluster.")
    ui.info("Next:\n  %s\n  %s collect --verify   (when the jobs "
            "finish)" % (cmd, glaux.command()))


def choose_machines(args, ctx=None):
    """Names of the machines that `build` and `submit` should use when none
    are named: those of the cluster (--cluster, else inferred as in setup),
    asking which when several."""
    ctx = ctx or Context(args)
    cluster = choose_cluster(ctx)
    found = [m for m in glaux.known_machines()
             if m.startswith(cluster + "_")]
    if not found:
        sys.exit("No machines for cluster %s: run `%s setup "
                 "--cluster %s` first." % (cluster, glaux.command(), cluster))
    if len(found) == 1:
        ui.info("Using %s" % found[0])
        return found
    options = [("all %d toolchains" % len(found), found)]
    options += [(m, [m]) for m in found]
    return ctx.choose("Which toolchain?", options)


def main(args, ctx=None):
    ctx = ctx or Context(args)
    if not ctx.interactive and not ctx.dry_run:
        sys.exit("setup asks questions, so it needs a terminal.  Without one,"
                 " follow the quick start in README.md, or try --dry-run.")
    step_submodules(ctx)
    cluster = choose_cluster(ctx)
    step_user_ini(ctx, cluster)
    gpu = step_cluster_file(ctx, cluster)
    step_toolchains(ctx, cluster, gpu)
    step_check(ctx, cluster)
    step_verify(ctx)
