"""End-to-end Rz execution pipeline: compile pass -> scheduling policy ->
stochastic resource-state factory -> round-level execution.

Protocols: baseline_simulation (standard blocking injection),
simulation (pure non-blocking parity-ancilla), hybrid_simulation
(per-rotation mode selection). All three return the same SimResult
history format, defined in simulation.py. See SUMMARY.md for the design
rationale and test_hybrid.py for the verification suite."""
