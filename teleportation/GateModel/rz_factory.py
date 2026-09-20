"""RESCQ-style resource-state ("magic factory") preparation model.

Transcribed from the RESCQ artifact (Sethi & Baker, ASPLOS'25),
RESCQ/simulator/Gate.cpp :: RzGate::getThetaPrepareTime (lines 157-199).
A |m_theta> state is prepared demand-side in a single patch by racing
M = ((d-1)/2)^2 post-selected [[4,1,1,2]] copies (4 syndrome rounds per
round of racing) until one accepts, then expanding to distance d with a
second detection step (2 rounds); an expansion failure restarts everything.
All acceptance probabilities are analytic (closed form); durations are
Monte Carlo draws.

Faithful to the C++ in: the probability formulas (including the partial
even-fault sum that omits the i == N term for even N, and fabs(fmod(theta,
pi/2)) > 1e-6 as the non-Clifford test with its asymmetry around Clifford
angles), the code's copy count ((d-1)/2)^2 (the paper says (d^2-1)/2), and
the restart-everything expansion semantics.

Deliberate deviations, each documented where it occurs:
  * native time unit is INTEGER SYNDROME ROUNDS (1 lattice-surgery cycle
    = d rounds); use .cycles() / *_cycles helpers for RESCQ's float unit;
  * the planning expectation is the exact Wald formula, not RESCQ's
    memoized 100k-draw Monte Carlo mean;
  * sample_prepare_trace exposes attempt-level structure (per-trial round
    counts) that the C++ collapses into one opaque scalar.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterator, Optional, Union

import numpy as np

STAGE1_ROUNDS = 4  # syndrome rounds per [[4,1,1,2]] racing round (4/d cycles)
EXPANSION_ROUNDS = 2  # syndrome rounds per expansion trial (2/d cycles)
MIN_PREP_ROUNDS = STAGE1_ROUNDS + EXPANSION_ROUNDS

_CLIFFORD_ATOL = 1e-6


def is_clifford_angle(theta: float) -> bool:
    """RzGate::isNonClifford negated: fabs(fmod(theta, pi/2)) <= 1e-6.

    fmod (not remainder) on purpose: theta just BELOW a multiple of pi/2
    tests non-Clifford while just above tests Clifford, matching the C++.
    """
    return abs(math.fmod(theta, math.pi / 2)) <= _CLIFFORD_ATOL


def circuit_success_probability(n_ops: int, p: float) -> float:
    """P(even number of faults among n_ops operations), transcribed exactly.

    Sums even i in [0, n_ops) as the C++ does; for even n_ops this omits
    the i == n_ops term (~p^N, negligible) versus the clean closed form
    (1 + (1-2p)^N)/2.
    """
    return sum(
        math.comb(n_ops, i) * p**i * (1 - p) ** (n_ops - i)
        for i in range(0, n_ops, 2)
    )


@dataclass(frozen=True)
class AcceptanceProbs:
    """Analytic acceptance probabilities for one (d, p, epsilon)."""

    q: float  # per-[[4,1,1,2]]-copy acceptance (Gate.cpp line 185)
    r: float  # per racing round: 1 - (1-q)^M over M parallel copies
    p_exp: float  # expansion + second detection acceptance
    m_copies: int  # M = ((d-1)/2)^2 (code's count, not the paper's)
    s1: float  # stage-1 success up to measurement 1
    sm: float  # per-measurement-group success (1-p)^4
    s2: float  # success between measurements 1 and 2


@dataclass(frozen=True)
class PrepEvent:
    """One attempt inside a preparation: a classical decision point."""

    start: int  # syndrome rounds since prep start
    end: int
    kind: str  # "stage1" or "expansion"
    success: bool


@dataclass(frozen=True)
class PrepareTrace:
    """Attempt-level structure of one preparation draw.

    trials[j] = number of stage-1 racing rounds in expansion trial j;
    every trial but the last ended in expansion failure (full restart).
    Empty trials means a Clifford angle: no preparation needed.
    """

    trials: tuple[int, ...]

    @property
    def total_rounds(self) -> int:
        return sum(STAGE1_ROUNDS * k + EXPANSION_ROUNDS for k in self.trials)

    @property
    def n_expansion_trials(self) -> int:
        return len(self.trials)

    @property
    def stage1_rounds(self) -> int:
        return STAGE1_ROUNDS * sum(self.trials)

    def events(self) -> Iterator[PrepEvent]:
        t = 0
        for j, k in enumerate(self.trials):
            last_trial = j == len(self.trials) - 1
            for i in range(k):
                yield PrepEvent(t, t + STAGE1_ROUNDS, "stage1", i == k - 1)
                t += STAGE1_ROUNDS
            yield PrepEvent(t, t + EXPANSION_ROUNDS, "expansion", last_trial)
            t += EXPANSION_ROUNDS

    def state_at(self, t_rounds: int) -> Optional[PrepEvent]:
        """The event in progress at time t (rounds since prep start).

        None once the preparation has finished (t >= total_rounds).
        """
        if t_rounds < 0:
            raise ValueError("t_rounds must be non-negative")
        for ev in self.events():
            if ev.start <= t_rounds < ev.end:
                return ev
        return None


class RzFactoryModel:
    """Samples how long one patch takes to produce a ready |m_theta>.

    Prep only: injection and the RUS ladder are the consumer's business.
    Each instance owns its own RNG stream; give concurrent patches
    separate instances (or Generators) to avoid RESCQ's shared-stream
    reproducibility gotcha.
    """

    def __init__(
        self,
        d: int,
        p: float,
        rotation_error_model: Optional[Callable[[float, float], float]] = None,
        rng: Union[None, int, np.random.Generator] = None,
        copies_per_tile: Optional[int] = None,
        clifford_check: bool = True,
    ):
        if d < 3 or d % 2 == 0:
            raise ValueError(f"code distance must be odd and >= 3, got {d}")
        if not 0.0 < p < 0.5:
            raise ValueError(f"physical error rate must be in (0, 0.5), got {p}")
        self.d = d
        self.p = p
        # Shipped RESCQ model: epsilon = p, theta ignored (main.cpp line 78).
        self._eps_model = rotation_error_model or (lambda p_, theta: p_)
        self.copies_per_tile = copies_per_tile or ((d - 1) // 2) ** 2
        self.rng = (
            rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        )
        # clifford_check=False: treat EVERY requested angle as a generic
        # rotation (no internal Clifford test) — the caller owns angle
        # classification (used by the simulators; default True stays
        # RESCQ-faithful for the standalone/oracle tests).
        self.clifford_check = clifford_check
        self._probs_memo: dict[float, AcceptanceProbs] = {}

    # -- analytic layer ---------------------------------------------------

    def acceptance_probs(self, theta: float) -> AcceptanceProbs:
        eps = self._eps_model(self.p, theta)
        cached = self._probs_memo.get(eps)
        if cached is not None:
            return cached
        p = self.p
        csp = lambda n: circuit_success_probability(n, p)
        s1 = csp(16) * (1 - eps) + (1 - csp(16)) * eps
        sm = (1 - p) ** 4
        s2 = csp(12)
        # Gate.cpp line 185, term for term (1/15 accidental-return model).
        q = s1 * sm * (s2 * sm + (1 - s2) * (1 - sm) / 15) + (1 - s1) * (
            1 - sm
        ) / 15 * ((1 - s2) / 15 * sm + (s2 + 14 * (1 - s2) / 15) * (1 - sm) / 15)
        r = 1 - (1 - q) ** self.copies_per_tile
        p_exp = (csp(7) * csp(5)) ** ((self.d * self.d - 1) // 2)
        probs = AcceptanceProbs(q, r, p_exp, self.copies_per_tile, s1, sm, s2)
        self._probs_memo[eps] = probs
        return probs

    def expected_prepare_rounds(self, theta: float) -> float:
        """Exact Wald mean (replaces RESCQ's 100k-draw MC estimate)."""
        if self.clifford_check and is_clifford_angle(theta):
            return 0.0
        pr = self.acceptance_probs(theta)
        return (STAGE1_ROUNDS / pr.r + EXPANSION_ROUNDS) / pr.p_exp

    def expected_prepare_cycles(self, theta: float) -> float:
        return self.expected_prepare_rounds(theta) / self.d

    # -- sampling layer ---------------------------------------------------

    def sample_prepare_trace(self, theta: float) -> PrepareTrace:
        """One draw with full attempt-level structure."""
        if self.clifford_check and is_clifford_angle(theta):
            return PrepareTrace(())
        pr = self.acceptance_probs(theta)
        trials = []
        while True:
            trials.append(int(self.rng.geometric(pr.r)))
            if self.rng.random() < pr.p_exp:
                return PrepareTrace(tuple(trials))

    def sample_prepare_traces(self, theta: float, n_patches: int) -> tuple[PrepareTrace, ...]:
        return tuple(self.sample_prepare_trace(theta) for _ in range(n_patches))

    def sample_all_patch_rounds(self, theta: float, n_patches: int) -> np.ndarray:
        """Each racing patch's full (untruncated) draw, in rounds."""
        return np.array(
            [t.total_rounds for t in self.sample_prepare_traces(theta, n_patches)],
            dtype=np.int64,
        )

    def sample_prepare_rounds(self, theta: float, n_patches: int = 1) -> int:
        """Time until the FIRST of n_patches racing patches has the state.

        The caller decides what racing means (truncation of losers etc.);
        this just returns the winner's draw. Built on the trace sampler,
        so scalar and trace views can never disagree.
        """
        if n_patches < 1:
            raise ValueError("n_patches must be >= 1")
        if self.clifford_check and is_clifford_angle(theta):
            return 0
        return min(
            self.sample_prepare_trace(theta).total_rounds for _ in range(n_patches)
        )

    def sample_prepare_rounds_batch(
        self, theta: float, n: int, n_patches: int = 1
    ) -> np.ndarray:
        """n independent winner draws, vectorized (for bulk statistics).

        Statistically identical to the trace path: total stage-1 racing
        rounds across G ~ Geom(p_exp) expansion trials is the sum of G
        iid Geom(r) draws, i.e. NegativeBinomial(G, r) failures plus G.
        """
        if self.clifford_check and is_clifford_angle(theta):
            return np.zeros(n, dtype=np.int64)
        pr = self.acceptance_probs(theta)
        g = self.rng.geometric(pr.p_exp, size=(n, n_patches))
        k_total = self.rng.negative_binomial(g, pr.r) + g
        rounds = STAGE1_ROUNDS * k_total + EXPANSION_ROUNDS * g
        return rounds.min(axis=1).astype(np.int64)

    def mc_mean_rounds(
        self, theta: float, n: int = 100_000, n_patches: int = 1
    ) -> float:
        """Monte Carlo mean, for validation against the Wald formula
        (n_patches = 1) and for racing expectations that have no closed form."""
        return float(self.sample_prepare_rounds_batch(theta, n, n_patches).mean())

    # -- unit helpers ------------------------------------------------------

    def cycles(self, rounds):
        """Convert syndrome rounds to lattice-surgery cycles (RESCQ's unit)."""
        return np.asarray(rounds) / self.d if np.ndim(rounds) else rounds / self.d
