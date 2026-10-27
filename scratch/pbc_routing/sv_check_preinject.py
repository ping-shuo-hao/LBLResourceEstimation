"""Exact state-vector check of the hosted-rotation gadget with the engine's
bookkeeping, in BOTH measurement orders:
  original : open (P x Z_h) -> rung (Z_h x Z_r, X_r) -> commit -> ... -> X_h
  swapped  : rung first on the |+> host -> open -> commit (same rule) -> X_h
Engine rules under test (engine.py _process_gadget / _publish_measurement):
  rung publishes bit = s, xpar ^= x;  commit: good = bit ^ m0 ^ fpar;
  on failure the next rung uses the doubled angle;  fold: label M = m ^ xpar;
  claim: final data state = P^M . exp(-i theta P / 2) |psi>  (global phase aside).
Every outcome branch is enumerated (up to RUNGS rungs, then the exact
remaining rotation is applied to the host as the stand-in for a longer
ladder).  P = Z (one data qubit) and P = Z Z (two data qubits).  fpar = 0
here (no earlier labels); the engine's frame parity only flips the sign
convention of 'good' and of the tail, which these branches exercise through
m0."""
import itertools
import numpy as np

rng = np.random.default_rng(7)
I2 = np.eye(2); Z = np.diag([1, -1]); X = np.array([[0, 1], [1, 0]])
PLUS = np.array([1, 1]) / np.sqrt(2)


def rz(phi):                       # exp(-i phi Z/2) up to global phase
    return np.diag([1, np.exp(1j * phi)])


def op(gates, n):                  # dict qubit->2x2 on n qubits
    m = np.array([[1.0 + 0j]])
    for q in range(n):
        m = np.kron(m, gates.get(q, I2))
    return m


def project(state, pauli, outcome):   # eigenvalue (-1)^outcome of `pauli`
    proj = (np.eye(len(state)) + (-1) ** outcome * pauli) / 2
    out = proj @ state
    p = np.vdot(out, out).real
    return (out / np.sqrt(p) if p > 1e-12 else None), p


def same_up_to_phase(a, b):
    return abs(abs(np.vdot(a, b)) - 1) < 1e-9


WRONG_RULE = False                 # negative control: flip the benign rule


FPAR = 0                           # frame parity: 1 = an X residue on wire 0


def run(order, nd, theta, RUNGS=3):
    """Enumerate all branches. Qubits: data 0..nd-1, host nd, resources
    nd+1 .. nd+RUNGS. Returns (#branches, #ok, total probability)."""
    n = nd + 1 + RUNGS
    h = nd
    P_data = op({q: Z for q in range(nd)}, nd)
    P = op({q: Z for q in range(nd)}, n)
    psi0 = rng.normal(size=2 ** nd) + 1j * rng.normal(size=2 ** nd)
    psi0 /= np.linalg.norm(psi0)
    # host |+>, resources |Rz(theta 2^j)> = Rz(.) |+>
    state = psi0
    state = np.kron(state, PLUS)
    for j in range(RUNGS):
        state = np.kron(state, rz(theta * 2 ** j) @ PLUS)
    target = P_data @ np.linalg.matrix_power(P_data, 0)  # placeholder
    branches = ok = 0; ptot = 0.0

    def rung_meas(st, j, s, x):
        r = nd + 1 + j
        st, p1 = project(st, op({h: Z, r: Z}, n), s)
        if st is None:
            return None, 0.0
        st, p2 = project(st, op({r: X}, n), x)
        return st, p1 * (p2 if st is not None else 0.0)

    def open_meas(st, m):
        return project(st, op({**{q: Z for q in range(nd)}, h: Z}, n), m)

    # enumerate: m0, then rung outcomes (s_j, x_j) for j = 0.., then fold m
    for m0 in (0, 1):
        for bits in itertools.product((0, 1), repeat=2 * RUNGS):
            for mf in (0, 1):
                st, prob = state, 1.0
                xpar, applied = 0, []
                done, j = False, 0
                if order == "original":
                    st, p = open_meas(st, m0); prob *= p
                    if st is None: continue
                else:                                  # swapped: rung 0 first
                    st, p = rung_meas(st, 0, bits[0], bits[1]); prob *= p
                    if st is None: continue
                    xpar ^= bits[1]
                    st, p = open_meas(st, m0); prob *= p
                    if st is None: continue
                    good = (bits[0] ^ m0 ^ FPAR ^ WRONG_RULE) == 0
                    if good: done = True
                    j = 1
                while not done:
                    if j >= RUNGS:
                        # stand-in for the rest of the ladder: the exact
                        # remaining correction on the host, sign by m0
                        rem = theta * 2 ** j * (-1) ** (m0 ^ FPAR)
                        st = op({h: rz(rem)}, n) @ st
                        done = True
                        break
                    s, x = bits[2 * j], bits[2 * j + 1]
                    st, p = rung_meas(st, j, s, x); prob *= p
                    if st is None: break
                    xpar ^= x
                    good = (s ^ m0 ^ FPAR ^ WRONG_RULE) == 0
                    j += 1
                    if good: done = True
                if st is None or prob < 1e-12:
                    continue
                if not done:
                    continue
                if any(bits[2 * j:]):      # unused rung bits: count once
                    continue
                # fold: X_h outcome mf, label M = mf ^ xpar
                st, p = project(st, op({h: X}, n), mf); prob *= p
                if st is None or prob < 1e-12: continue
                M = mf ^ xpar
                # reduce to the data register: resources and host are now
                # product states; take the data component by contracting
                full = st.reshape([2] * n)
                # contract host and resources against their (measured) states
                hv = np.array([1, (-1) ** mf]) / np.sqrt(2)
                vec = np.tensordot(full, hv, axes=([nd], [0]))
                for j2 in range(RUNGS):
                    if order == "swapped" and j2 == 0:
                        xv = np.array([1, (-1) ** bits[1]]) / np.sqrt(2)
                    elif j2 < j or (order == "swapped" and j2 < j):
                        xv = np.array([1, (-1) ** bits[2 * j2 + 1]]) / np.sqrt(2)
                    else:
                        xv = rz(theta * 2 ** j2) @ PLUS      # untouched resource
                    vec = np.tensordot(vec, xv.conj(), axes=([nd], [0]))
                data = vec.reshape(-1)
                data /= np.linalg.norm(data)
                # with an X residue on wire 0 (frame parity 1) the
                # physical state is X|phi>; the logical rotation on |phi>
                # is the physical rotation by -theta on X|phi>
                expect = np.linalg.matrix_power(P_data, M) @ \
                    expm_rot(P_data, theta * (-1) ** FPAR) @ psi0
                branches += 1; ptot += prob
                ok += same_up_to_phase(data, expect)
    return branches, ok, ptot


def expm_rot(P, theta):            # exp(-i theta P / 2)
    w, v = np.linalg.eigh(P)
    return v @ np.diag(np.exp(-1j * theta * w / 2)) @ v.conj().T


if __name__ == "__main__":
    import sys
    WRONG_RULE = "--wrong" in sys.argv
    print("NEGATIVE CONTROL (benign rule flipped)" if WRONG_RULE else "engine rules")
    for FPAR in (0, 1):
        print(f"-- frame parity f = {FPAR} (resource always prepared with +theta)")
        for nd, label in ((1, "P = Z_q"), (2, "P = Z_a Z_b")):
            for theta in (0.3, 1.1, np.pi / 4):
                for order in ("original", "swapped"):
                    b, ok, pt = run(order, nd, theta)
                    print(f"   {label:12s} theta={theta:5.3f} {order:9s}: {ok:3d}/{b:3d} branches match"
                          f"  (total prob {pt:.3f})")
