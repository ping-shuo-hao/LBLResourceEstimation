"""Deprecated split (2026-09-19): the baseline now lives in
``baseline_scheduling.py`` (the prep-assignment policy) and
``baseline_simulation.py`` (the simulator, output format identical to
simulation.py). This shim keeps old imports working."""

from teleportation.GateModel.baseline_simulation import simulate, main  # noqa: F401

if __name__ == "__main__":
    main()
