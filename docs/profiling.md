# Profiling

[Back to the README](../README.md)

`--profiler` inserts a tool into the `srun` line of the profiled steps:

| Profiler | Wraps | Output |
|---|---|---|
| `map`, `perf-report`, `ddt` (Linaro Forge) | the whole `srun` | `<step>.map`, `<step>.html` |
| `nsys` (NVIDIA) | each rank | `<step>.<rank>.nsys-rep` |
| `vtune` (Intel) | each rank | `<step>.vtune*/` |

The tool must be available in the job's environment, so add e.g.
`linaro-forge` to the toolchain's `modules`. Profiled steps run slower, so collect
timing numbers from unprofiled runs.
