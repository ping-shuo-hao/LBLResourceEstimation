"""THE angle-classification policy for the gate-model pipeline.

One implementation, one knob. Every component that asks "is this angle a
Clifford / does this gate need a magic state / what kind of gadget is it"
calls into this module — the compile pass, the layer balancer, the planner
and all three simulators. Nothing else is allowed its own threshold: a
component with a different tolerance creates a band where one part says
"rotation" and another says "Clifford", and gates are silently dropped or
the run deadlocks (that bug has now been found twice).

Adjusting the tolerance
-----------------------
Per run (preferred)::

    simulate(circuit, k, r, clifford_atol=1e-7)

Globally, for every caller that does not pass one, change CLIFFORD_ATOL
below. The value is a distance in units of pi/2, measured symmetrically to
the NEAREST multiple — so `atol` means "angles within atol*(pi/2) radians
of a Clifford angle are treated as Clifford".

Note on the factory: RzFactoryModel carries its own RESCQ-faithful test
(asymmetric fmod) for standalone/oracle use. The pipeline always builds it
with clifford_check=False, so that test is inert here and this module
remains the only policy in force.
"""

from __future__ import annotations

import math

CLIFFORD_ATOL = 1e-9        # the knob, in units of pi/2

_HALF_PI = math.pi / 2
_QUARTER_PI = math.pi / 4


def is_clifford_angle(theta, atol: float = CLIFFORD_ATOL) -> bool:
    """True iff theta is (within atol) a multiple of pi/2."""
    if theta is None:
        return False
    k = theta / _HALF_PI
    return abs(k - round(k)) <= atol


def classify_rotation(name, theta, atol: float = CLIFFORD_ATOL):
    """'clifford' | 'tlike' | 'general' | None (not a rotation).

    t/tdg are t-like by name. An rz is Clifford if its angle is a multiple
    of pi/2, t-like if it is an odd multiple of pi/4, general otherwise.
    """
    if name in ("t", "tdg"):
        return "tlike"
    if name != "rz":
        return None
    if is_clifford_angle(theta, atol):
        return "clifford"
    k = theta / _QUARTER_PI
    if abs(k - round(k)) <= atol:
        return "tlike"
    return "general"


def needs_magic(name, theta, atol: float = CLIFFORD_ATOL) -> bool:
    """True iff the gate consumes at least one resource state. Derived from
    classify_rotation, so the two can never disagree."""
    return classify_rotation(name, theta, atol) in ("tlike", "general")


def tlike_parts(name, theta):
    """Decompose a t-like target: (sign, cliff_k) with

        theta = cliff_k * (pi/2) + sign * (pi/4),   cliff_k in {0,1,2,3}

    so Rz(3pi/4) -> (+1, 1), i.e. S . Rz(pi/4). Dropping cliff_k silently
    executes a different rotation. t/tdg are (+-1, 0) by definition.
    Assumes the angle is already t-like per classify_rotation -- no
    tolerance is needed here, rounding to the nearest decomposition is all.
    """
    if name == "t":
        return +1, 0
    if name == "tdg":
        return -1, 0
    r = math.remainder(theta, 2 * math.pi)
    sign = +1 if r > 0 else -1
    cliff_k = int(round((theta - sign * _QUARTER_PI) / _HALF_PI)) % 4
    return sign, cliff_k
