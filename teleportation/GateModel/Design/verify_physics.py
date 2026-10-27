#!/usr/bin/env python3
"""R7 of verify_schedule.py: exact state-vector replay of an executed run.

Self-contained on purpose: nothing here imports the engine or the frame
tracker. Conventions (DESIGN.md Part I SS2 / Part II SS2, re-derived and then
validated by the shipped schedulers passing 100% of replays):

  resource state   |m_th> = (|0> + e^{i th}|1>)/sqrt2 on the site, entering
                   the simulation at the CX that consumes it;
  cx_inj (q, a)    CNOT control q, target a;  mz_inj a = Z-measure a: s = 0
                   applies Rz(+th) to q, s = 1 applies Rz(-th);
  cx_open (q, h)   host h enters in |0>, CNOT q -> h (Z-copy of q);
  mx_fold h        X-measure h: outcome m leaves Z^m on q (the frame label);
  rz(th)           diag(1, e^{i th});  s/sdg/t/tdg/x/y/z/h/cx/cz/swap usual.

Every injection measurement must have Born probability exactly 1/2 (the
engine's unbiased coin is only faithful if it does), and every ancilla must
leave the simulation through its own measurement (or be in a product state
at the end). The final data state is compared with the ideal circuit output
(a) up to the EXACT Pauli implied by the fold-back outcomes -- each relocated
source rotation j on wire q with outcome m = 1 contributes Z_q propagated
through every later source Clifford in program order (injected rotations and
oriented S/S^dag repairs leave the frame unchanged by design) -- and
(b) up to the best Pauli over all 4^n (Walsh-Hadamard search, n <= 10).
The data qubits start in a generic random n-qubit state (random_input), not
|0..0>, so the comparison is effectively one of operators: the protocol must
be right for every input, and |0..0> outputs such as |+>^n hide errors.
"""

from __future__ import annotations

import math

import numpy as np

S2 = 1 / math.sqrt(2)
H = np.array([[1, 1], [1, -1]], dtype=complex) * S2
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
DIAG = {"z": -1, "s": 1j, "sdg": -1j, "t": np.exp(1j * math.pi / 4),
        "tdg": np.exp(-1j * math.pi / 4)}
CLIFF1 = {"h", "s", "sdg", "x", "y", "z"}


class Unsupported(Exception):
    pass


class SV:
    """State vector over a dynamic list of qubit labels (axis i = axes[i])."""

    def __init__(self, n, init=None):
        if init is None:
            self.psi = np.zeros((2,) * n, dtype=complex)
            self.psi[(0,) * n] = 1
        else:
            self.psi = np.array(init, dtype=complex).reshape((2,) * n)
        self.axes = list(range(n))

    def _ix(self, **fix):
        idx = [slice(None)] * len(self.axes)
        for q, v in fix.items():
            idx[self.axes.index(int(q[1:]))] = v
        return tuple(idx)

    def phase(self, q, ph):
        self.psi[self._ix(**{f"q{q}": 1})] *= ph

    def mat(self, q, U):
        ax = self.axes.index(q)
        self.psi = np.moveaxis(np.tensordot(U, self.psi, axes=([1], [ax])),
                               0, ax)

    def gate(self, name, qs, theta=None):
        if name in DIAG:
            self.phase(qs[0], DIAG[name])
        elif name == "rz":
            self.phase(qs[0], np.exp(1j * theta))
        elif name == "x":
            a, b = self._ix(**{f"q{qs[0]}": 0}), self._ix(**{f"q{qs[0]}": 1})
            self.psi[a], self.psi[b] = self.psi[b].copy(), self.psi[a].copy()
        elif name == "y":
            self.mat(qs[0], Y)
        elif name == "h":
            self.mat(qs[0], H)
        elif name in ("cx", "cx_inj", "cx_open"):
            c, t = qs
            a = self._ix(**{f"q{c}": 1, f"q{t}": 0})
            b = self._ix(**{f"q{c}": 1, f"q{t}": 1})
            self.psi[a], self.psi[b] = self.psi[b].copy(), self.psi[a].copy()
        elif name == "cz":
            self.psi[self._ix(**{f"q{qs[0]}": 1, f"q{qs[1]}": 1})] *= -1
        elif name == "swap":
            i, j = self.axes.index(qs[0]), self.axes.index(qs[1])
            self.axes[i], self.axes[j] = self.axes[j], self.axes[i]
        else:
            raise Unsupported(f"gate {name!r}")

    def add(self, q, vec):
        self.psi = np.multiply.outer(self.psi, np.asarray(vec, dtype=complex))
        self.axes.append(q)

    def measure(self, q, basis, bit):
        """Project q onto the recorded outcome and drop it. Returns the Born
        probability of that outcome."""
        if basis == "X":
            self.mat(q, H)
        ax = self.axes.index(q)
        sub = np.take(self.psi, bit, axis=ax)
        p = float(np.vdot(sub, sub).real)
        self.psi = sub / math.sqrt(p) if p > 1e-300 else sub
        self.axes.pop(ax)
        return p

    def split_product(self, q):
        """If q is in a product state with the rest, drop it and return True."""
        ax = self.axes.index(q)
        m = np.moveaxis(self.psi, ax, 0).reshape(2, -1)
        s = np.linalg.svd(m, compute_uv=False)
        if s[1] > 1e-7 * max(s[0], 1e-300):
            return False
        u, _, vh = np.linalg.svd(m)
        rest = vh[0] * np.linalg.norm(m)
        self.psi = rest.reshape(self.psi.shape[:ax] + self.psi.shape[ax + 1:])
        self.axes.pop(ax)
        return True

    def data_vector(self, n):
        order = [self.axes.index(q) for q in range(n)]
        v = np.transpose(self.psi, order).reshape(-1)
        return v / np.linalg.norm(v)


def is_tlike(th, atol=1e-9):
    k = th / (math.pi / 4)
    return abs(k - round(k)) <= atol and round(k) % 2 == 1


def random_input(n, seed):
    """A generic (entangled, symmetry-free) n-qubit input: replaying from it
    instead of |0..0> makes R7 an operator check -- |0..0> often yields
    outputs such as |+>^n that hide whole classes of errors."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    return v / np.linalg.norm(v)


def ideal_state(nodes, n, init=None):
    """Ideal output of the source circuit (program order; terminal m_z
    ignored -- a mid-circuit one raises Unsupported)."""
    measured = set()
    sv = SV(n, init)
    for nd in nodes:
        if nd.name == "m_z":
            measured.add(nd.qubits[0])
            continue
        if measured & set(nd.qubits):
            raise Unsupported("mid-circuit measurement in the source circuit")
        sv.gate(nd.name, nd.qubits, nd.theta)
    return sv.data_vector(n)


def propagate_z(nodes, j, q, n):
    """Z_q inserted right after source node j, conjugated through every later
    source Clifford (phases ignored). Returns (x, z) bit lists."""
    x, z = [0] * n, [0] * n
    z[q] = 1
    for nd in nodes[j + 1:]:
        nm, qs = nd.name, nd.qubits
        if nm == "h":
            a = qs[0]
            x[a], z[a] = z[a], x[a]
        elif nm in ("s", "sdg"):
            z[qs[0]] ^= x[qs[0]]
        elif nm == "rz" and not is_tlike(nd.theta):
            k = nd.theta / (math.pi / 2)
            if abs(k - round(k)) <= 1e-9 and round(k) % 2:
                z[qs[0]] ^= x[qs[0]]
        elif nm == "cx":
            c, t = qs
            x[t] ^= x[c]
            z[c] ^= z[t]
        elif nm == "cz":
            a, b = qs
            z[a] ^= x[b]
            z[b] ^= x[a]
        elif nm == "swap":
            a, b = qs
            x[a], x[b] = x[b], x[a]
            z[a], z[b] = z[b], z[a]
    return x, z


def apply_pauli(v, x, z, n):
    N = 1 << n
    idx = np.arange(N)
    xm = sum(1 << (n - 1 - q) for q in range(n) if x[q])
    zm = sum(1 << (n - 1 - q) for q in range(n) if z[q])
    par = np.array([bin(i & zm).count("1") & 1 for i in range(N)])
    w = v * (1 - 2 * par)           # Z^z v
    return w[idx ^ xm]               # X^x Z^z v


def best_pauli(a, b, n, chunk=256):
    """max over Paulis P of |<P b | a>|, and that P as a string."""
    N = 1 << n
    idx = np.arange(N)
    best, arg = -1.0, (0, 0)
    for x0 in range(0, N, chunk):
        xs = np.arange(x0, min(N, x0 + chunk))
        C = (a[None, :] * np.conj(b[idx[None, :] ^ xs[:, None]]))
        C = C.reshape((len(xs),) + (2,) * n)
        for ax in range(1, n + 1):
            s0, s1 = np.take(C, 0, axis=ax), np.take(C, 1, axis=ax)
            C = np.stack([s0 + s1, s0 - s1], axis=ax)
        A = np.abs(C.reshape(len(xs), N))
        i = int(A.argmax())
        if A.flat[i] > best:
            best, arg = float(A.flat[i]), (int(xs[i // N]), i % N)
    xm, zm = arg
    s = "".join({(0, 0): "I", (1, 0): "X", (0, 1): "Z", (1, 1): "Y"}[
        ((xm >> (n - 1 - q)) & 1, (zm >> (n - 1 - q)) & 1)] for q in range(n))
    return best, s


def replay(nodes, n, program, outcomes, reloc, max_qubits=20, tol=1e-7,
           init=None):
    """program: list of ('g', name, qubits, theta) | ('enter', q, theta|None)
    | ('m', basis, q, meas_id) | ('src_m', q).  outcomes: meas_id -> bit.
    reloc: list of (source node j, data wire q, fold-back meas_id).
    init: data input state (default |0..0>; the verifier passes
    random_input). Returns dict(ok, problems, implied, best, pauli,
    max_active)."""
    out = dict(ok=False, problems=[], implied=None, best=None, pauli=None,
               max_active=n)
    try:
        ideal = ideal_state(nodes, n, init)
    except Unsupported as e:
        out["skipped"] = str(e)
        return out
    sv, live, measured_src = SV(n, init), set(), set()
    prob = out["problems"]
    for step in program:
        tag = step[0]
        if tag == "enter":
            _, q, th = step
            if q in live:
                prob.append(f"ancilla {q} re-entered while still entangled")
                return out
            vec = [1, 0] if th is None else [S2, S2 * np.exp(1j * th)]
            sv.add(q, vec)
            live.add(q)
            out["max_active"] = max(out["max_active"], len(sv.axes))
            if len(sv.axes) > max_qubits:
                out["skipped"] = f"more than {max_qubits} active qubits"
                return out
        elif tag == "g":
            _, name, qs, th = step
            for q in qs:
                if q >= n and q not in live:
                    prob.append(f"{name}{qs} acts on ancilla {q} that holds "
                                f"no live state")
                    return out
            if measured_src & set(qs):
                out["skipped"] = "gate after a source measurement"
                return out
            sv.gate(name, qs, th)
        elif tag == "m":
            _, basis, q, mid = step
            bit = outcomes.get(mid)
            if q not in live or bit is None:
                prob.append(f"M{basis}({q}): no live ancilla / no outcome")
                return out
            p = sv.measure(q, basis, bit)
            live.discard(q)
            if abs(p - 0.5) > 1e-6:
                prob.append(f"M{basis}({q}) outcome {bit} has Born "
                            f"probability {p:.6g}, not 1/2")
                if p < 1e-12:
                    return out
        elif tag == "src_m":
            measured_src.add(step[1])
    for q in sorted(live):
        if not sv.split_product(q):
            prob.append(f"ancilla {q} still entangled with the data at the "
                        f"end")
            return out
    a = sv.data_vector(n)
    x, z = [0] * n, [0] * n
    for j, q, mid in reloc:
        if outcomes.get(mid) == 1:
            px, pz = propagate_z(nodes, j, q, n)
            x = [u ^ v for u, v in zip(x, px)]
            z = [u ^ v for u, v in zip(z, pz)]
    out["implied"] = float(abs(np.vdot(apply_pauli(ideal, x, z, n), a)))
    if n <= 10:
        out["best"], out["pauli"] = best_pauli(a, ideal, n)
    if out["implied"] < 1 - tol:
        if out["best"] is not None and out["best"] >= 1 - tol:
            prob.append(f"output equals ideal only up to Pauli {out['pauli']}"
                        f", not the frame-implied one (overlap "
                        f"{out['implied']:.6f}): frame bookkeeping wrong")
        else:
            prob.append(f"output is not the ideal state up to any Pauli "
                        f"(implied-frame overlap {out['implied']:.6f}, best "
                        f"Pauli overlap {out['best']})")
    out["ok"] = not prob
    return out
