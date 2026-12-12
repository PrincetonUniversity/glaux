# Reading the results

[Back to the README](../README.md)

`collect` prints one table per run and merges every step into
`results/<cluster>.csv`. A step already in the CSV (same machine, benchmark,
run and step) is replaced, and the other rows are kept, so collecting one
machine or pruning `runs/` doesn't drop committed results. To remove rows,
edit the CSV. `-o <file>` writes the collected rows to a fresh file instead.
The columns:

- `zcps`: total zone-cycles per second. For Athena++ this is
  `zone-cycles/cpu_second`, timed with `clock()` on rank 0: CPU time, which
  matches wall time while ranks busy-poll in MPI but leaves out time spent
  blocked. AthenaK's figure is wall time.
- `zcps_per_rank`: per MPI rank. GPU runs have one rank per GPU, so for them
  this is per GPU. This is the number to compare across clusters.
- `cells_per_rank`: cells per rank (per GPU on GPUs), where the benchmark
  sets it.
- `efficiency`: `zcps_per_rank` relative to the first step of the same run,
  divided by threads per rank so that AthenaK's hybrid sweep compares like
  with like (every other run has one thread per rank). This is weak-scaling
  efficiency for the sweeps and strong-scaling efficiency for the OT runs.
- `s_per_cycle`: solver time per cycle (CPU time for Athena++, as above). Use
  it to compare an AMR run with its uniform equivalent: both have the same
  finest cell size, so they take the same time step.
- `wall_s`: wall time of the whole `srun`, including startup. Use it for the
  I/O benchmark.
- `rss_gb`: peak resident memory of the largest rank, from Slurm accounting
  (`sacct` MaxRSS, saved in the run's `sacct.txt`). Slurm samples it every
  30 s or so by default, so very short steps may read low.
- `node_rss_gb`: `rss_gb` × ranks per node, an upper bound on the memory a
  node needs for that step. Use it to size memory-bound runs.
- `commit`: code commit, from the build's `build_info.txt`.
