"""Data-parallel BM25 scoring across processes.

`workload` holds the shared, framework-agnostic scoring core. `mp_score`
parallelises it with the standard-library `multiprocessing` module (always
runnable). `mpi_score` is the equivalent using mpi4py for distributed-memory
ranks (runnable wherever an MPI runtime is installed).
"""
