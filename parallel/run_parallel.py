"""Run the parallel scoring demo with whatever backend is available.

If an MPI runtime and mpi4py are installed, this prints the exact ``mpirun``
command to launch the distributed version. Otherwise it runs the
``multiprocessing`` benchmark, which is always available, so there is always a
real parallel run to show.

    python -m parallel.run_parallel
"""

from __future__ import annotations

import shutil
import sys


def mpi_available() -> tuple[bool, str]:
    """Return (available, reason). MPI needs both mpi4py and a launcher."""
    launcher = shutil.which("mpirun") or shutil.which("mpiexec")
    try:
        import mpi4py  # noqa: F401
    except ImportError:
        return False, "mpi4py is not installed"
    if not launcher:
        return False, "no mpirun/mpiexec launcher on PATH"
    return True, launcher


def main() -> None:
    available, info = mpi_available()
    if available:
        print(f"MPI runtime detected ({info}). Launch the distributed version with:\n")
        print("    mpirun -n 4 python -m parallel.mpi_score --docs 40000 --queries 40\n")
        print("Running the multiprocessing benchmark as well for a local speedup table:\n")
    else:
        print(f"MPI not available ({info}); running the multiprocessing equivalent.\n")

    from . import mp_score

    sys.argv = ["mp_score", "--workers", "1,2,4,8"]
    mp_score.main()


if __name__ == "__main__":
    main()
