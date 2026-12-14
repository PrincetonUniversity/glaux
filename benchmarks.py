"""Benchmark definitions for glaux.py.

This is the file to edit to add, remove or resize benchmarks.

A *build* is one executable per toolchain (machine).  A *benchmark*
is one Slurm job that runs a sequence of *steps* (srun calls) with the same
executable and input file, e.g. a sweep over the number of MPI ranks.

Every benchmark reports zone-cycles per second (the codes print it at the end
of each run), so results are comparable across clusters and toolchains.
"""

# --------------------------------------------------------------------------
# Builds
# --------------------------------------------------------------------------
# Athena++: arguments to configure.py.  The toolchain's ATHENA_CONFIGURE_FLAGS
# (from the toolchain) are appended; @HDF5@ expands to ATHENA_HDF5_FLAGS.
# Pure MPI, one rank per core: -omp would make MPI_Init_thread request
# MPI_THREAD_MULTIPLE, which can slow communication.
ATHENA_BUILDS = {
    "linwave": "--prob=linear_wave -b --flux=hlld -mpi",
    "linwave-hdf5": "--prob=linear_wave -b --flux=hlld -mpi @HDF5@",
    "blast": "--prob=blast -b --flux=hlld -mpi",
    "ot": "--prob=orszag_tang -b --flux=hlld -mpi",
}

# AthenaK: (device, extra CMake flags).  The toolchain's
# ATHENAK_CPU_CMAKE_FLAGS or ATHENAK_GPU_CMAKE_FLAGS are prepended.
ATHENAK_BUILDS = {
    "cpu": ("cpu", ""),
    "cpu-omp": ("cpu", "-DAthena_ENABLE_OPENMP=ON"),
    "cpu-blast": ("cpu", "-DPROBLEM=fluids/blast"),
    "gpu": ("gpu", ""),
    "gpu-blast": ("gpu", "-DPROBLEM=fluids/blast"),
}

# Cells per rank (CPU) and per GPU for the weak-scaling linear-wave runs.
CPU_CELLS_PER_RANK = 64      # 64^3 cells per MPI rank
# MeshBlock size for the 3D CPU runs: Athena++ splits each rank's 64^3 into
# 32^3 blocks; AthenaK uses one 64^3 block per rank.
CPU_BLOCK = {"athena": 32, "athenak": 64}
GPU_CELLS_PER_GPU = 256      # 256^3 cells per GPU
GPU_BLOCK = 128              # MeshBlock size on GPUs

# Node counts for the 2D Orszag-Tang strong-scaling runs (CPU and GPU), cut
# to the cluster's max_nodes (CPU) or gpu max_nodes (GPU).
OT_NODES = (1, 2, 4)
# Node-scaled CPU Orszag-Tang: OT_BLOCK^2 MeshBlocks, as few per rank as
# possible (on the largest node count) while keeping square cells.
OT_BLOCK = 32


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def powers_of_two_upto(n):
    """1, 2, 4, ... up to n, always ending with n itself."""
    out, p = [], 1
    while p < n:
        out.append(p)
        p *= 2
    out.append(n)
    return out


def factor3(n):
    """Split n into (a, b, c) with a*b*c == n, as close to a cube as possible."""
    best = None
    for a in range(1, n + 1):
        if n % a:
            continue
        for b in range(1, n // a + 1):
            if (n // a) % b:
                continue
            c = n // a // b
            dims = tuple(sorted((a, b, c), reverse=True))
            score = dims[0] / dims[2]
            if best is None or score < best[0]:
                best = (score, dims)
    return best[1]


def nodes_upto(counts, max_nodes):
    """The node counts in `counts` that fit in `max_nodes` (at least 1)."""
    return [n for n in counts if n <= max_nodes] or [1]


def squarefree_part(n):
    """Smallest k such that k*n is a perfect square."""
    k, p = 1, 2
    while p * p <= n:
        while n % (p * p) == 0:
            n //= p * p
        if n % p == 0:
            k *= p
            n //= p
        p += 1
    return k * n


def cubic_mesh(n, block):
    """Mesh overrides for an n^3 mesh in block^3 MeshBlocks (domain as in
    the input file)."""
    ov = {"mesh/nx%d" % i: n for i in (1, 2, 3)}
    ov.update({"meshblock/nx%d" % i: block for i in (1, 2, 3)})
    return ov


def weak_mesh(nblocks, block):
    """Mesh overrides for `nblocks` cubic MeshBlocks of `block`^3 cells.

    The domain size is proportional to the number of cells, so every run has
    the same cubic cell size (and therefore the same time step).
    """
    bx, by, bz = factor3(nblocks)
    dx = 1.0 / 64
    ov = {}
    for i, nb in zip((1, 2, 3), (bx, by, bz)):
        ov["mesh/nx%d" % i] = nb * block
        ov["mesh/x%dmin" % i] = 0.0
        ov["mesh/x%dmax" % i] = nb * block * dx
        ov["meshblock/nx%d" % i] = block
    return ov


def cpu_weak_mesh(code, ranks):
    """Mesh overrides for CPU_CELLS_PER_RANK^3 cells on each of `ranks` ranks,
    in the code's CPU_BLOCK^3 MeshBlocks."""
    block = CPU_BLOCK[code]
    return weak_mesh(ranks * (CPU_CELLS_PER_RANK // block)**3, block)


def step(label, nodes, ranks_per_node, threads=1, gpus_per_rank=0,
         overrides=None, cells_per_rank=None, input=None):
    """One srun call.

    `overrides` are input parameters ("block/name": value) set on the command
    line; they must already exist in the input file.  `cells_per_rank` is
    cells per MPI rank (one rank per GPU on GPUs).  `input` replaces the
    benchmark's input file for this step only.
    """
    return {"label": label, "nodes": nodes, "ranks_per_node": ranks_per_node,
            "threads": threads, "gpus_per_rank": gpus_per_rank,
            "overrides": overrides or {}, "cells_per_rank": cells_per_rank,
            "input": input}


def bench(name, code, build, device, input, steps, nlim, time, desc):
    return {"name": name, "code": code, "build": build, "device": device, "input": input,
            "steps": steps, "nlim": nlim, "time": time, "desc": desc}


# --------------------------------------------------------------------------
# Benchmark suite
# --------------------------------------------------------------------------
def define(cluster):
    """Return the list of benchmarks for a cluster.

    `cluster` has attributes: cores_per_node, max_nodes, gpus_per_node,
    gpu_cores_per_node, gpu_max_nodes.
    """
    cores = cluster.cores_per_node
    out = []

    # omp_build is None for Athena++: it always runs one rank per core.
    for code, inp, build, omp_build, blast_build, ot_build in (
            ("athena", "inputs/athena/athinput.linwave3d_mhd",
             "linwave", None, "blast", "ot"),
            ("athenak", "inputs/athenak/linwave3d_mhd.athinput",
             "cpu", "cpu-omp", "cpu-blast", "cpu")):
        n = CPU_CELLS_PER_RANK

        # 1. Intra-node weak scaling: 1, 2, 4, ... ranks on one node with a
        #    fixed 64^3 cells per rank.  Shows single-core speed and how
        #    throughput saturates as memory bandwidth runs out.
        steps = [step("n%03d" % r, 1, r, overrides=cpu_weak_mesh(code, r),
                      cells_per_rank=n**3)
                 for r in powers_of_two_upto(cores)]
        out.append(bench(
            "%s-mhd-node" % code, code, build, "cpu", inp, steps, 50,
            "01:01:00",
            "MHD linear wave, weak scaling 1..%d ranks on one node, %d^3/rank"
            % (cores, n)))

        # 2. Multi-node weak scaling on full nodes: interconnect.
        if cluster.max_nodes > 1:
            steps = [step("N%02d" % nn, nn, cores,
                          overrides=cpu_weak_mesh(code, nn * cores),
                          cells_per_rank=n**3)
                     for nn in powers_of_two_upto(cluster.max_nodes)]
            out.append(bench(
                "%s-mhd-multinode" % code, code, build, "cpu", inp, steps, 50,
                "01:01:00",
                "MHD linear wave, weak scaling 1..%d full nodes, %d^3/rank"
                % (cluster.max_nodes, n)))

        # 3. Hybrid MPI+OpenMP on a full node (AthenaK only): same work per
        #    core, trade ranks for threads.  32^3 MeshBlocks, 8 per core.
        if omp_build:
            steps = []
            for t in (1, 2, 4, 8, 16):
                if t > cores or cores % t:
                    continue
                r = cores // t
                steps.append(step("t%02d" % t, 1, r, threads=t,
                                  overrides=weak_mesh(r * 8 * t, 32),
                                  cells_per_rank=8 * t * 32**3))
            out.append(bench(
                "%s-mhd-hybrid" % code, code, omp_build, "cpu", inp, steps,
                30, "01:01:00",
                "MHD linear wave, full node, MPI ranks x OpenMP threads"))

        # 4. Blast wave, the same problem in both codes.
        #    Athena++: root 256^3 + 2 levels of AMR (refinement + load
        #    balancing) on a full node, then a static 1024^3 mesh (the finest
        #    AMR resolution) for comparison.  That needs ~650-950 GB, so it
        #    runs on max_nodes nodes; its memory use (collect: rss_gb) sets
        #    the smallest safe node count.  AthenaK can only refine on
        #    density, which is uniform here (drat = 1), so it runs a uniform
        #    mesh only.
        if code == "athena":
            out.append(bench(
                "athena-blast-amr", code, blast_build, "cpu",
                "inputs/athena/athinput.blast3d_mhd_amr",
                [step("amr", 1, cores),
                 step("uniform1024", cluster.max_nodes, cores,
                      input="inputs/athena/athinput.blast3d_mhd_uniform")],
                100, "01:01:00",
                "MHD blast wave, 3-level AMR on 1 node vs uniform 1024^3 on "
                "%d nodes" % cluster.max_nodes))
        else:
            out.append(bench(
                "athenak-blast", code, blast_build, "cpu",
                "inputs/athenak/blast3d_mhd_uniform.athinput",
                [step("uniform512", 1, cores)], 100, "01:01:00",
                "MHD blast wave, uniform 512^3, full node"))

        # 5. 2D Orszag-Tang vortex, fixed 4096^2 mesh on 1, 2, 4 full nodes
        #    (up to max_nodes; strong scaling).
        ot_inp = ("inputs/athena/athinput.orszag_tang2d" if code == "athena"
                  else "inputs/athenak/orszag_tang2d.athinput")
        ot_nodes = nodes_upto(OT_NODES, cluster.max_nodes)
        out.append(bench(
            "%s-ot2d" % code, code, ot_build, "cpu", ot_inp,
            [step("N%02d" % nn, nn, cores) for nn in ot_nodes], 200,
            "01:01:00",
            "2D MHD Orszag-Tang 4096^2, strong scaling on %s nodes"
            % ",".join(map(str, ot_nodes))))

        # 5b. 2D Orszag-Tang sized to the node, in 32^2 MeshBlocks.  The
        #     problem needs the periodic unit square, so square cells need a
        #     square grid of blocks: on the largest node count N each rank
        #     gets the fewest blocks k that make N*cores*k a perfect square
        #     (on 4 nodes, k = 1 for 64 cores/node, 2 for 128, 6 for 96).  A
        #     small, communication-heavy strong-scaling test.
        ranks = max(ot_nodes) * cores
        k = squarefree_part(ranks)
        side = round((ranks * k)**0.5) * OT_BLOCK
        ov = {"mesh/nx1": side, "mesh/nx2": side,
              "meshblock/nx1": OT_BLOCK, "meshblock/nx2": OT_BLOCK}
        out.append(bench(
            "%s-ot2d-mb%d" % (code, OT_BLOCK), code, ot_build, "cpu", ot_inp,
            [step("N%02d" % nn, nn, cores, overrides=ov) for nn in ot_nodes],
            1000, "01:01:00",
            "2D MHD Orszag-Tang %d^2 (%d^2 MeshBlocks, %d per rank on %d "
            "nodes), strong scaling on %s nodes"
            % (side, OT_BLOCK, k, max(ot_nodes),
               ",".join(map(str, ot_nodes)))))

    # 6. HDF5 I/O (Athena++): identical runs with and without output; the
    #    wall-time difference is the I/O cost.  Athena++ can only override
    #    parameters that already exist, so the I/O step uses its own input.
    ov = cpu_weak_mesh("athena", cores)
    out.append(bench(
        "athena-io-hdf5", "athena", "linwave-hdf5", "cpu",
        "inputs/athena/athinput.linwave3d_mhd",
        [step("no-output", 1, cores, overrides=ov,
              cells_per_rank=CPU_CELLS_PER_RANK**3),
         step("hdf5-every-2", 1, cores, overrides=ov,
              cells_per_rank=CPU_CELLS_PER_RANK**3,
              input="inputs/athena/athinput.linwave3d_mhd_hdf5")],
        20, "01:01:00",
        "MHD linear wave, full node, HDF5 dump every 2 cycles vs none"))

    # ---------------------------- GPU (AthenaK) ----------------------------
    gpus = cluster.gpus_per_node
    if gpus > 0:
        inp = "inputs/athenak/linwave3d_mhd.athinput"

        # 7. Single-GPU problem-size sweep: where does the GPU saturate?
        #    Ascending, so a step that runs out of GPU memory (512^3 is about
        #    45 GB by estimate, more than a 40 GB A100) is the last one.
        steps = []
        for n in (32, 64, 128, 256, 384, 512):
            blk = min(n, GPU_BLOCK)
            steps.append(step("%03d^3" % n, 1, 1, gpus_per_rank=1,
                              overrides=weak_mesh((n // blk)**3, blk),
                              cells_per_rank=n**3))
        out.append(bench(
            "athenak-gpu-size", "athenak", "gpu", "gpu", inp, steps, 200,
            "01:01:00", "MHD linear wave on 1 GPU, 32^3..512^3 cells"))

        # 8. Weak scaling across the GPUs of one node.
        nb = (GPU_CELLS_PER_GPU // GPU_BLOCK)**3
        steps = [step("g%02d" % g, 1, g, gpus_per_rank=1,
                      overrides=weak_mesh(g * nb, GPU_BLOCK),
                      cells_per_rank=GPU_CELLS_PER_GPU**3)
                 for g in powers_of_two_upto(gpus)]
        out.append(bench(
            "athenak-gpu-node", "athenak", "gpu", "gpu", inp, steps, 200,
            "01:01:00", "MHD linear wave, weak scaling 1..%d GPUs, %d^3/GPU"
            % (gpus, GPU_CELLS_PER_GPU)))

        # 9. Multi-node GPU weak scaling.
        if cluster.gpu_max_nodes > 1:
            steps = [step("N%02d" % nn, nn, gpus, gpus_per_rank=1,
                          overrides=weak_mesh(nn * gpus * nb, GPU_BLOCK),
                          cells_per_rank=GPU_CELLS_PER_GPU**3)
                     for nn in powers_of_two_upto(cluster.gpu_max_nodes)]
            out.append(bench(
                "athenak-gpu-multinode", "athenak", "gpu", "gpu", inp, steps,
                200, "01:01:00",
                "MHD linear wave, weak scaling 1..%d full GPU nodes"
                % cluster.gpu_max_nodes))

        # 10. Blast wave on all GPUs of one node: static 512^3 mesh in 128^3
        #     MeshBlocks (no AMR; see 4).
        uni_ov = {"meshblock/nx%d" % i: 128 for i in (1, 2, 3)}
        out.append(bench(
            "athenak-gpu-blast", "athenak", "gpu-blast", "gpu",
            "inputs/athenak/blast3d_mhd_uniform.athinput",
            [step("uniform512", 1, gpus, gpus_per_rank=1, overrides=uni_ov)],
            100, "01:01:00",
            "MHD blast wave, uniform 512^3, %d GPUs" % gpus))

        # 11. 2D Orszag-Tang vortex, fixed 8192^2 mesh in 512^2 MeshBlocks on
        #     1, 2, 4 full GPU nodes (up to gpu max_nodes; strong scaling).
        ot_nodes = nodes_upto(OT_NODES, cluster.gpu_max_nodes)
        ov = {"mesh/nx1": 8192, "mesh/nx2": 8192,
              "meshblock/nx1": 512, "meshblock/nx2": 512}
        out.append(bench(
            "athenak-gpu-ot2d", "athenak", "gpu", "gpu",
            "inputs/athenak/orszag_tang2d.athinput",
            [step("N%02d" % nn, nn, gpus, gpus_per_rank=1, overrides=ov)
             for nn in ot_nodes], 500, "01:01:00",
            "2D MHD Orszag-Tang 8192^2, strong scaling on %s GPU nodes"
            % ",".join(map(str, ot_nodes))))

    return out


# --------------------------------------------------------------------------
# Verification checks (submit --verify)
# --------------------------------------------------------------------------
# Ranks per CPU check: more than one, so MPI boundary exchange runs.
CHECK_RANKS = 4


def checks(cluster):
    """Return one tiny run per (code, build, input file) used by define().

    A check only shows that the executable starts with the input file and
    takes one time step (submit --verify runs it for 1 cycle), so the meshes
    are small and every run fits on part of one node.  Each check overrides
    at least the parameters the benchmarks override for the same input, so
    those overrides are exercised too (tests/test_bench.py checks both).
    """
    r = CHECK_RANKS
    linwave = weak_mesh(8, 16)                    # 32^3 in 16^3 blocks
    cube = cubic_mesh(32, 16)
    amr = cubic_mesh(64, 16)                      # root grid; still refines
    square = {"mesh/nx1": 128, "mesh/nx2": 128,
              "meshblock/nx1": 32, "meshblock/nx2": 32}
    a, k = "inputs/athena/athinput.", "inputs/athenak/"
    table = [
        # name, code, build, input, overrides, ranks, threads
        ("athena-linwave", "athena", "linwave", a + "linwave3d_mhd",
         linwave, r, 1),
        ("athena-hdf5-off", "athena", "linwave-hdf5", a + "linwave3d_mhd",
         linwave, r, 1),
        # Writes one HDF5 dump, at cycle 0.
        ("athena-hdf5-on", "athena", "linwave-hdf5", a + "linwave3d_mhd_hdf5",
         linwave, r, 1),
        ("athena-blast-amr", "athena", "blast", a + "blast3d_mhd_amr",
         amr, r, 1),
        ("athena-blast", "athena", "blast", a + "blast3d_mhd_uniform",
         cube, r, 1),
        ("athena-ot2d", "athena", "ot", a + "orszag_tang2d", square, r, 1),
        ("athenak-linwave", "athenak", "cpu", k + "linwave3d_mhd.athinput",
         linwave, r, 1),
        ("athenak-omp", "athenak", "cpu-omp", k + "linwave3d_mhd.athinput",
         linwave, r // 2, 2),
        ("athenak-blast", "athenak", "cpu-blast",
         k + "blast3d_mhd_uniform.athinput", cube, r, 1),
        ("athenak-ot2d", "athenak", "cpu", k + "orszag_tang2d.athinput",
         square, r, 1),
    ]
    out = []
    for name, code, build, inp, ov, ranks, threads in table:
        s = step("check", 1, ranks, threads=threads, overrides=ov)
        out.append(bench(name, code, build, "cpu", inp, [s], 1, None,
                         "Check: %d ranks%s" % (ranks, " x %d threads" % threads
                                                if threads > 1 else "")))

    gpus = cluster.gpus_per_node
    if gpus > 0:
        g = min(2, gpus)          # two GPUs if possible, so MPI runs between them
        gcube = cubic_mesh(64, 32)
        for name, build, inp, ov in (
                ("athenak-gpu-linwave", "gpu", "linwave3d_mhd.athinput",
                 weak_mesh(8, 32)),
                ("athenak-gpu-blast", "gpu-blast",
                 "blast3d_mhd_uniform.athinput", gcube),
                ("athenak-gpu-ot2d", "gpu", "orszag_tang2d.athinput",
                 dict(square, **{"meshblock/nx1": 64, "meshblock/nx2": 64}))):
            s = step("check", 1, g, gpus_per_rank=1, overrides=ov)
            out.append(bench(name, "athenak", build, "gpu", k + inp, [s], 1,
                             None, "Check: %d GPUs" % g))
    return out
