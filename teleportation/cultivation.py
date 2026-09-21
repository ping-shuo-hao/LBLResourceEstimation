"""
Probabilistic model of magic state cultivation, grounded in the data released
with "Magic State Cultivation" (Gidney, Shutty, Jones, arXiv:2409.17595;
Zenodo DOI 10.5281/zenodo.13777072).

The model is a two-layer stochastic process per cultivation attempt:

  Layer 1 -- hard postselection (failure model).
    An attempt runs `attempt_rounds` QEC rounds (inject+cultivate, then
    escape+stabilize, then a gap-wait for decoder latency). Each round r
    carries an abort hazard h_r; if any postselection check fires the attempt
    is discarded THAT round and restarts from zero (this is the paper's
    "if any detector from these stages fires, we discard and start over").
    Hazards are taken from a measured per-round profile at p0 = 1e-3
    (teleportation/data/cultivation_cycle_profile.csv) and scaled to other
    physical error rates in the log domain,
        log(1 - h_r(p)) = (p/p0) * log(1 - h_r(p0)),
    which reproduces the empirical stage-1 survival law s1(p) = exp(-c*p)
    exactly (measured c is constant to +/-0.6% over p in [5e-4, 2e-3]:
    c(3) ~ 618, c(5) ~ 2959).

  Layer 2 -- gap channel (quality model).
    An attempt that survives to the end receives a complementary gap g (dB)
    drawn from the measured distribution P(gap = g | survived), and is
    erroneous with the measured per-bin probability err(g). Both come from
    the Zenodo end-to-end histograms (teleportation/data/
    cultivation_gap_curves.csv: correct/erroneous kept shots per gap bin,
    for d1 in {3,5} -> d2 = 15, p in {5e-4, 1e-3, 2e-3}). For intermediate
    p the survival function and per-bin error are interpolated in ln p.
    The gap is only roughly log-odds calibrated (measured err(g) sits 1-10x
    above 1/(1+10^(g/10))), so the model uses measured bins, never the
    calibration formula. Simulated states are S|+> (b=Y); per the paper's
    Assumption 3.1 a T state carries twice the error: eps_T = 2 * eps.

    A gap threshold G turns the model into a factory policy: keep iff
    gap >= G. This trades throughput (attempts, rounds, volume per kept
    state) against kept-state infidelity.

Self-contained copy of new_code/cultivation.py (teleportation/ must not
depend on files outside the folder). Data files (under teleportation/data/):
  cultivation_gap_curves.csv    raw Zenodo histograms (ground truth)
  cultivation_cycle_profile.csv per-round hazards + active qubit counts
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

DATA = Path(__file__).resolve().parent / "data"

P0 = 1e-3                 # reference physical error rate of the hazard profile
MEASURED_PS = (5e-4, 1e-3, 2e-3)
T_STATE_FACTOR = 2.0      # Assumption 3.1: eps_T = 2 * eps(S|+> simulation)


# ------------------------------------------------------------------ data layer
@dataclass(frozen=True)
class GapCurve:
    """One end-to-end Zenodo configuration: histogram over gap bins."""
    d1: int
    p: float
    total_shots: int
    hard_discards: int
    gaps: np.ndarray          # int dB bins with >= 1 kept shot
    kept: np.ndarray          # correct + erroneous per bin
    errors: np.ndarray        # erroneous per bin

    @property
    def survived(self) -> int:
        return int(self.kept.sum())

    @property
    def s1(self) -> float:
        """Stage-1 (hard postselection) survival probability."""
        return 1.0 - self.hard_discards / self.total_shots


def _load_gap_curves(d1: int) -> Dict[float, GapCurve]:
    rows: Dict[float, List[Tuple[int, int, int]]] = {}
    meta: Dict[float, Tuple[int, int]] = {}
    with open(DATA / "cultivation_gap_curves.csv") as f:
        for r in csv.DictReader(f):
            if r["task"] != "end2end-inplace-distillation" or int(r["d1"]) != d1:
                continue
            p = float(r["p"])
            c, e = int(r["correct_kept_at_gap"]), int(r["erroneous_kept_at_gap"])
            if c + e == 0:
                continue
            rows.setdefault(p, []).append((int(r["gap_db"]), c + e, e))
            meta[p] = (int(r["total_shots"]), int(r["hard_postselection_discards"]))
    out = {}
    for p, bins in rows.items():
        bins.sort()
        g, k, e = map(np.array, zip(*bins))
        out[p] = GapCurve(d1, p, meta[p][0], meta[p][1], g, k, e)
    return out


def _load_cycle_profile(d1: int) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """(hazard per round at p0, active qubits per round, phase labels)."""
    hz, qb, ph = [], [], []
    with open(DATA / "cultivation_cycle_profile.csv") as f:
        for r in csv.DictReader(f):
            if int(r["d1"]) != d1 or r["phase"] == "gap-decision" or r["abort_hazard"] == "":
                continue
            hz.append(float(r["abort_hazard"]))
            qb.append(int(r["qubits_active"]))
            ph.append(r["phase"])
    return np.array(hz), np.array(qb, dtype=float), ph


# ------------------------------------------------------------------ model
@dataclass(frozen=True)
class Policy:
    """Factory operating point: keep survivors with gap >= gap_cut."""
    d1: int
    p: float
    gap_cut: int
    p_survive: float          # stage 1
    p_pass: float             # P(gap >= cut | survived)
    p_keep: float             # per-attempt keep probability
    eps: float                # kept-state error (S|+> convention, as simulated)
    eps_T: float              # T-state error, = T_STATE_FACTOR * eps
    attempts_per_kept: float
    rounds_per_kept: float    # expected wall-clock QEC rounds (aborts end early)
    volume_per_kept: float    # expected qubit*rounds
    lambda_per_round: float   # kept states per round per patch
    interpolated: bool        # True if p is not one of the measured values


class CultivationModel:
    """Cultivation as a restart process with a gap-graded output channel."""

    def __init__(self, d1: int = 5, p: float = 1e-3):
        if d1 not in (3, 5):
            raise ValueError("d1 must be 3 or 5 (the simulated configurations)")
        if not (MEASURED_PS[0] <= p <= MEASURED_PS[-1]):
            raise ValueError(f"p={p} outside the measured range {MEASURED_PS}; "
                             "extrapolation would be unsupported by data")
        self.d1, self.p = d1, float(p)
        self.curves = _load_gap_curves(d1)
        hz0, self.qubits, self.phases = _load_cycle_profile(d1)
        self.attempt_rounds = len(hz0)

        # Calibrate the hazard profile so its product matches the measured s1
        # at p0 exactly, then scale to p in the log domain. Zero-hazard
        # (gap-wait) rounds stay zero.
        s1_p0 = self.curves[P0].s1
        log1m = np.log1p(-hz0)
        k = math.log(s1_p0) / log1m.sum()
        self.log1m_hazard = log1m * k * (self.p / P0)
        self.hazards = -np.expm1(self.log1m_hazard)

        # c such that s1(p) = exp(-c p); by construction of the scaling law.
        self.c = -math.log(s1_p0) / P0
        self.p_survive = math.exp(-self.c * self.p)
        self.interpolated = all(abs(self.p - q) > 1e-12 for q in self.curves)

        self._build_gap_channel()

    # -------------------------------------------------------------- layer 2
    def _build_gap_channel(self) -> None:
        """Gap pmf + per-bin error at self.p on the union grid of gap bins.

        At measured p: exact empirical values. Otherwise: interpolate the
        survival function P(gap >= G | survived) and the per-bin error in
        ln p between the two bracketing measured curves (survival functions
        are monotone in both G and p, which makes them the robust object to
        interpolate; the pmf is recovered by differencing).
        """
        ps = sorted(self.curves)
        grid = np.unique(np.concatenate([self.curves[q].gaps for q in ps]))
        self.gap_grid = grid

        def sf_and_err(q: float) -> Tuple[np.ndarray, np.ndarray]:
            c = self.curves[q]
            kept = np.zeros(len(grid))
            errs = np.zeros(len(grid))
            kept[np.searchsorted(grid, c.gaps)] = c.kept
            errs[np.searchsorted(grid, c.gaps)] = c.errors
            sf = kept[::-1].cumsum()[::-1] / c.survived
            with np.errstate(divide="ignore", invalid="ignore"):
                err = np.where(kept > 0, errs / np.maximum(kept, 1), np.nan)
            return sf, err

        if not self.interpolated:
            sf, err = sf_and_err(self.p)
        else:
            lo = max(q for q in ps if q <= self.p)
            hi = min(q for q in ps if q >= self.p)
            w = (math.log(self.p) - math.log(lo)) / (math.log(hi) - math.log(lo))
            sf_lo, err_lo = sf_and_err(lo)
            sf_hi, err_hi = sf_and_err(hi)
            floor = 1e-12
            sf = np.exp((1 - w) * np.log(sf_lo + floor) + w * np.log(sf_hi + floor)) - floor
            sf = np.clip(sf, 0.0, 1.0)
            err = np.where(
                np.isnan(err_lo), err_hi,
                np.where(np.isnan(err_hi), err_lo,
                         np.exp((1 - w) * np.log(err_lo + floor)
                                + w * np.log(err_hi + floor)) - floor))
        self.gap_sf = sf
        self.gap_pmf = np.append(sf[:-1] - sf[1:], sf[-1])
        self.err_at_gap = np.nan_to_num(err, nan=0.0)

    # -------------------------------------------------------------- queries
    def gap_table(self) -> List[dict]:
        """P(gap = g | survived) and per-bin infidelity, one dict per bin."""
        return [{"gap_db": int(g), "p_gap_given_survived": float(m),
                 "err": float(e), "err_T": float(min(1.0, T_STATE_FACTOR * e))}
                for g, m, e in zip(self.gap_grid, self.gap_pmf, self.err_at_gap)
                if m > 0]

    def policy(self, gap_cut: int) -> Policy:
        sel = self.gap_grid >= gap_cut
        p_pass = float(self.gap_pmf[sel].sum())
        if p_pass <= 0:
            raise ValueError(f"gap_cut={gap_cut} rejects every survivor at p={self.p}")
        eps = float((self.gap_pmf[sel] * self.err_at_gap[sel]).sum() / p_pass)
        p_keep = self.p_survive * p_pass
        attempts = 1.0 / p_keep

        # Expected wall-clock rounds of one attempt, separating aborted
        # (ends at its abort round) from completed attempts (full length).
        surv_to = np.exp(np.concatenate([[0.0], np.cumsum(self.log1m_hazard)]))
        p_abort_at = surv_to[:-1] * self.hazards                 # abort in round r+1
        rounds = np.arange(1, self.attempt_rounds + 1)
        e_rounds_abort = float((p_abort_at * rounds).sum())
        e_vol_prefix = np.cumsum(self.qubits)
        e_vol_abort = float((p_abort_at * e_vol_prefix).sum())
        full_rounds = float(self.attempt_rounds)
        full_vol = float(e_vol_prefix[-1])
        # attempts: (attempts - 1) failures on average; a gap-rejected attempt
        # costs the full attempt (the state is discarded only at the end).
        p_fail = 1.0 - p_keep
        p_gap_rej = self.p_survive * (1.0 - p_pass)
        e_rounds_fail = ((e_rounds_abort + p_gap_rej * full_rounds) / p_fail
                         if p_fail > 0 else 0.0)
        e_vol_fail = ((e_vol_abort + p_gap_rej * full_vol) / p_fail
                      if p_fail > 0 else 0.0)
        rounds_per_kept = (attempts - 1.0) * e_rounds_fail + full_rounds
        volume_per_kept = (attempts - 1.0) * e_vol_fail + full_vol

        return Policy(self.d1, self.p, int(gap_cut), self.p_survive, p_pass,
                      p_keep, eps, min(1.0, T_STATE_FACTOR * eps), attempts,
                      rounds_per_kept, volume_per_kept, 1.0 / rounds_per_kept,
                      self.interpolated)

    def frontier(self, cuts: Optional[Sequence[int]] = None) -> List[Policy]:
        """Rate-fidelity frontier: one Policy per gap threshold."""
        if cuts is None:
            cuts = [int(g) for g, m in zip(self.gap_grid, self.gap_pmf) if m > 0]
        out = []
        for g in cuts:
            try:
                out.append(self.policy(g))
            except ValueError:
                break
        return out

    # -------------------------------------------------------------- sampling
    def sample_attempt(self, rng: np.random.Generator) -> dict:
        """One attempt, no gap threshold involved: either aborts at some round,
        or survives and delivers a state graded by its complementary gap.
        A surviving state carries its own per-bin infidelity (eps / eps_T,
        fidelity = 1 - eps_T for a T state)."""
        u = rng.random(self.attempt_rounds)
        aborted = u < self.hazards
        if aborted.any():
            r = int(np.argmax(aborted)) + 1
            return {"survived": False, "rounds": r,
                    "volume": float(self.qubits[:r].sum()), "gap": None,
                    "eps": None, "eps_T": None, "erroneous": None}
        g_idx = rng.choice(len(self.gap_grid), p=self.gap_pmf / self.gap_pmf.sum())
        eps = float(self.err_at_gap[g_idx])
        return {"survived": True, "rounds": self.attempt_rounds,
                "volume": float(self.qubits.sum()),
                "gap": int(self.gap_grid[g_idx]),
                "eps": eps, "eps_T": min(1.0, T_STATE_FACTOR * eps),
                "erroneous": bool(rng.random() < eps)}

    def sample_kept_state(self, rng: np.random.Generator, gap_cut: int) -> dict:
        """Repeat attempts until one is kept (survives with gap >= gap_cut)."""
        attempts = rounds = volume = 0
        while True:
            a = self.sample_attempt(rng)
            attempts += 1
            rounds += a["rounds"]
            volume += a["volume"]
            if a["survived"] and a["gap"] >= gap_cut:
                bin_err = float(self.err_at_gap[
                    np.searchsorted(self.gap_grid, a["gap"])])
                return {"attempts": attempts, "rounds": rounds, "volume": volume,
                        "gap": a["gap"], "erroneous": a["erroneous"],
                        "eps": bin_err,
                        "eps_T": min(1.0, T_STATE_FACTOR * bin_err)}
