"""P4L5: ZZ-fusion (variants_p4.P4, parity hosting of cx-rz-cx triples) +
L5 (variants_guard, wait-for cycle detection, no preparation filters), on
D. Subclass composition only; the frozen engine is never edited.

GuardMixin sits first in the MRO so its hooks (_connect, _process_prep,
_host_candidates, _process_gadget, _try_relocate, ...) wrap P4's engine
path; P4's _execute_cnot (fused open) is wrapped here only to register
the gadget it commits in the detector's label map and relocation order
(P4 commits without _try_relocate). A FusedZZ waiting at its data tiles
never holds a bus-tile claim and never waits unboundedly (no host -> it
un-fuses in the same step), so it needs no wait-for edges of its own.
Knob fuse=False gives L5 exactly; cycle detection cannot be switched off
here (use P4 for that arm)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import variants_guard as VG                                       # noqa: E402
import variants_p4 as P4M                                         # noqa: E402


class P4L5(VG.GuardMixin, P4M.P4):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.cnot_mode, self.guard = "detect", False

    def _execute_cnot(self, g):
        n0 = len(self.gadgets)
        out = super()._execute_cnot(g)
        for i, gad in enumerate(self.gadgets[n0:]):   # a fused open committed
            self._open_seq[gad.gid] = n0 + 1 + i
            self._label_gad[gad.label] = gad
        return out


VARIANTS = {"P4L5": P4L5}
KNOBS = ("fuse",)


def make(name, nq, gates, seed, d, k, record_events=False, **knobs):
    for key in knobs:
        if key not in KNOBS:
            raise TypeError(f"unknown knob {key!r}; knobs: {KNOBS}")
    return VARIANTS[name](nq, gates, d=d, seed=seed, extra_ancilla=k,
                          record_events=record_events, **knobs)
