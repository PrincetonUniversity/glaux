# Verification mode

[Back to the README](../README.md)

`./glaux.py submit <machine> --verify` checks that every executable builds,
starts with each input file it is benchmarked with, and takes a time step,
without spending hours on benchmarks. It runs the checks in
`benchmarks.checks()`, not the benchmarks themselves:

- One check per (code, build, input file) that a benchmark uses, on a tiny
  mesh (at most 64³): 4 MPI ranks on CPUs (2 ranks × 2 threads for AthenaK's
  OpenMP build), 2 GPUs on GPU nodes. Athena++'s AMR blast keeps AMR on, so
  refinement and load balancing still run.
- Each check sets at least the input parameters the benchmarks override for
  that input, so a parameter a benchmark tweaks is also tried here. The tests
  fail if a benchmark uses a build, input or override that no check covers.
- Every check runs exactly 1 cycle (`time/nlim=1`).
- All checks go into one job per device (`verify-cpu`, `verify-gpu`) that asks
  for only the cores or GPUs the largest check needs, not a whole node, so it
  should start quickly. They use `verify_time` and `verify_extra` from the
  cluster file or `user.ini`; set a test/debug QOS there for faster turnaround.

Problems that show up only at full-node scale (binding, memory, launching
every rank) are not checked; the first steps of the real benchmarks catch
them.

`--bench` (matching check names, e.g. `'athenak-*'`) and `--device` narrow
it down as usual. `submit --verify` also queues a small `verify-report` job
(`afterany` the checks, so it runs even if one fails) whose output
`runs/<machine>/verify-report/<stamp>/report.out` holds the table; it exits 1,
which Slurm mails if `mail_user` is set, when a step failed. `--no-report`
skips it. `./glaux.py collect --verify`
reports the latest verification run of each machine as PASS (exit code 0 and
exactly 1 cycle), FAIL (with the log to look at) or NOT RUN, and exits non-zero
unless everything passed. Plain `collect` ignores verification runs.
