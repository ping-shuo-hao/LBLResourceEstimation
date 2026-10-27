# Archived: the hybrid as of 2026-10-08 (pre-fusion, pre-detection)

Byte-identical copies taken on 2026-10-26 before the merge of D (light
host footprint + least-busy host choice), ZZ fusion (parity hosting of
cx-rz-cx triples) and wait-for cycle detection into engine.py.

* the engine itself is kept importable as `PBCModel/engine_hybrid_20261008.py`
  (strategy `hybrid_20261008` in `simulate()`), exactly as `engine_old_hybrid.py`
  preserves the pre-2026-10-08 strategy;
* `README.md` and `tests/` here are the versions that described and tested it;
* the experiment caches under `results/physical/ancilla_nk*/` with key
  "hybrid" were produced by this engine.
