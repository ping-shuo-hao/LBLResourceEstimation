"""Explicit measurement bits and the Pauli-frame criterion.

Replaces the old "flip a 1/2 coin for success" shortcut. Every rung now
samples a real, unbiased measurement bit and the branch is DERIVED from the
compile pass's criterion:

    rung k of gadget i succeeds  iff  s_k XOR parity(f_i) == 0

`f_i` is the criterion set from Gate_tracking: the earlier gadgets whose
Pauli residue, conjugated through the intervening Cliffords, ANTICOMMUTES
with this rotation's axis. Their values `M_j` are the fold-back X-readouts,
also sampled here. Two consequences the coin could not express:

  * If any label in `f_i` is still unknown, the criterion CANNOT be
    evaluated — the gadget does not know success from failure and must
    stall, holding its ancilla. That stall is now a consequence of missing
    information rather than a hand-placed rule.
  * The bits are recorded, so a trace can be replayed and checked against
    an exact state-vector simulation (tests/test_frame_criterion.py).

Sampling is uniform: s_k and the fold-back m are exactly unbiased for every
state and angle (Born rule), which is why the old coin reproduced the right
rung-count distribution while getting the dependency structure wrong.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class BitEvent:
    """One recorded measurement outcome."""
    round: int
    node: int
    kind: str           # 'rung' | 'foldback' | 'tlike'
    bit: int            # the raw sampled outcome
    crit_parity: int    # parity of the criterion set at decision time
    resolved: bool      # True iff the branch was taken (criterion known)
    note: str = ""

    def __repr__(self):
        return (f"r{self.round} node{self.node} {self.kind} "
                f"bit={self.bit} f={self.crit_parity} {self.note}")


class FrameState:
    """Per-run store of sampled bits, resolved labels, and the criterion."""

    def __init__(self, draw_bit):
        self._draw = draw_bit          # () -> 0/1, uniform
        self.value = {}                # label -> 0/1 (fold-back outcome)
        self.time = {}                 # label -> round it resolved
        self.log: list[BitEvent] = []

    # -- sampling -----------------------------------------------------------
    def sample(self):
        """One unbiased measurement bit."""
        return self._draw()

    # -- the criterion ------------------------------------------------------
    def known(self, crit):
        """Can parity(f_i) be evaluated yet?"""
        return all(m in self.value for m in crit)

    def parity(self, crit):
        """parity(f_i); only meaningful when known(crit)."""
        return sum(self.value[m] for m in crit) & 1

    def succeeds(self, bit, crit):
        """rung succeeds iff s_k XOR parity(f_i) == 0."""
        return (bit ^ self.parity(crit)) == 0

    def benign(self, bit, crit, benign_value):
        """t-like: outcome is benign iff raw XOR parity(f_i) == BENIGN."""
        return (bit ^ self.parity(crit)) == (benign_value or 0)

    # -- resolution ---------------------------------------------------------
    def resolve(self, label, bit, rnd):
        """Record a gadget's fold-back outcome: M_i = m, unblocking readers."""
        if label is None:
            return
        self.value[label] = bit
        self.time[label] = rnd

    def record(self, rnd, node, kind, bit, crit, resolved, note=""):
        self.log.append(BitEvent(
            rnd, node, kind, bit,
            self.parity(crit) if self.known(crit) else -1, resolved, note))
