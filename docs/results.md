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

## Viewing the results

`site/index.html` is a small web page that plots and tabulates every
`results/*.csv` in the browser: pick a benchmark and a metric, then compare
machines (hover for details, click table headers to sort). Failed steps
(`rc` not 0) are hidden unless you tick "show failed runs". The view is kept
in the URL, so a link shares exactly what you are looking at.

On GitHub it is published to Pages
(<https://princetonuniversity.github.io/glaux/>) whenever `main` changes
`results/` or `site/`. To preview locally, with no packages to install:

```bash
scripts/build_site.sh && python3 -m http.server -d _site 8000   # then open http://localhost:8000
```

The published CSVs keep stable URLs, so a notebook can read them directly:

```python
import pandas as pd
df = pd.read_csv("https://princetonuniversity.github.io/glaux/results/della.csv")
```

If you add or rename a CSV column, update `EXPECTED_COLUMNS` in
`site/index.html`; `tests/test_site.py` fails until it matches
`glaux.FIELDS`.
