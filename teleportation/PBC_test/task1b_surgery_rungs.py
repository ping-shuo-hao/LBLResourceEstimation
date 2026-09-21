"""TASK 1b — the RUS rung as TWO Pauli measurements (true lattice surgery),
checked against the rule sheet `nonblocking_rus_pbc_rules.md`.

[task1_pbc_gadget.py](task1_pbc_gadget.py) models each cascade rung the
GATE-LEVEL way: CX(a -> r) then a destructive Z measurement of the resource.
The rule sheet models it the SURGERY way, as two Pauli measurements:

    merge  M_{Z_a (x) Z_{r_k}}  -> s_k      (the success test)
    split  M_{X_{r_k}}          -> x_k      (frees the resource)

These are different protocols with different byproduct bookkeeping. The split
leaves a Z on the ancilla, which anticommutes with the final X_a readout, so
every rung flips the residue:

    M_i = m_i (+) x_1 (+) ... (+) x_K       (rule sheet section 4)

whereas the gate-level rung produces no x_k at all and task1 therefore uses
M = m (+) (known Z-prep byproducts). This file verifies the surgery form and
its frame rule directly, and confirms that dropping x_k breaks it.

It also confirms the rule sheet's section 6 formulation of the criterion —
UNSIGNED resource states |m_{2^{k-1} theta}> with the test s_k (+) c_i == 0,
where c_i = b_i (+) [P_i, F] — as opposed to task1's equivalent signed-prep
formulation (prepare at (-1)^{c_i} * angle, test s_k == 0).

Run:  .venv/bin/python -m teleportation.PBC_test.task1b_surgery_rungs
"""
import itertools
import numpy as np

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0]).astype(complex)
PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}


def kron(*ms):
    out = np.array([[1.0]], dtype=complex)
    for m in ms:
        out = np.kron(out, m)
    return out


def pauli_op(s):
    return kron(*[PAULI[c] for c in s])


def project(state, op, outcome):
    sign = 1.0 if outcome == 0 else -1.0
    return 0.5 * (np.eye(op.shape[0]) + sign * op) @ state


def rot(op, angle):
    return np.cos(angle / 2) * np.eye(op.shape[0]) - 1j * np.sin(angle / 2) * op


def norm(v):
    return float(np.linalg.norm(v))


def same_ray(a, b, tol=1e-9):
    na, nb = norm(a), norm(b)
    if na < tol or nb < tol:
        return na < tol and nb < tol
    return abs(abs(np.vdot(a, b)) - na * nb) < tol * max(1.0, na * nb)


def drop_last(st, nkeep):
    """Trace out the last qubit after it has been projected to a product."""
    blk = st.reshape(2 ** nkeep, 2)
    col = 0 if norm(blk[:, 0]) >= norm(blk[:, 1]) else 1
    return blk[:, col]


def surgery_gadget(psi, n, p_str, theta, branch, *, frame="", include_xk=True):
    """Spec section 2: merge P(x)Z_a -> b; per rung merge Z_a(x)Z_r -> s_k and
    split X_r -> x_k; readout X_a -> m.  M_i = m ^ XOR_k x_k.

    branch = [b, (s_1,x_1), (s_2,x_2), ...] with the last rung succeeding.
    Returns list of (data_state, M).
    """
    b = branch[0]
    rungs = branch[1:]
    Pd = pauli_op(p_str + "I")
    Za = pauli_op("I" * n + "Z")
    Xa = pauli_op("I" * n + "X")

    st = psi.copy()
    if frame:
        st = pauli_op(frame) @ st
    st = np.kron(st, np.array([1, 1], dtype=complex) / np.sqrt(2))

    # ---- merge with the data (the only step touching data)
    st = project(st, Pd @ Za, b)
    if norm(st) < 1e-12:
        return None

    # criterion c_i = b ^ [P, F]
    f = 0
    if frame:
        F, Pp = pauli_op(frame), pauli_op(p_str)
        f = 0 if np.allclose(F @ Pp, Pp @ F) else 1
    c = b ^ f

    xsum = 0
    ang = theta
    ok = False
    for (s_k, x_k) in rungs:
        res = rot(Z, ang) @ (np.array([1, 1], dtype=complex) / np.sqrt(2))
        st = np.kron(st, res)
        # merge Z_a (x) Z_r
        ZaZr = kron(*([I2] * n), Z, Z)
        st = project(st, ZaZr, s_k)
        if norm(st) < 1e-12:
            return None
        # split X_r
        Xr = kron(*([I2] * n), I2, X)
        st = project(st, Xr, x_k)
        if norm(st) < 1e-12:
            return None
        st = drop_last(st, n + 1)
        xsum ^= x_k
        if s_k ^ c == 0:            # spec section 3: per-rung, against c alone
            ok = True
            break
        ang *= 2
    if not ok:
        return None

    out = []
    for m in (0, 1):
        s2 = project(st, Xa, m)
        if norm(s2) < 1e-12:
            continue
        data = drop_last(s2, n)
        M = m ^ (xsum if include_xk else 0)
        out.append((data, M))
    return out or None


def check(p_str, n, rng, K=3, frame="", include_xk=True):
    psi = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    psi /= np.linalg.norm(psi)
    theta = float(rng.uniform(0.15, 1.4))
    tgt = rot(pauli_op(p_str), theta) @ psi
    F = pauli_op(frame) if frame else np.eye(2 ** n)
    P = pauli_op(p_str)
    checked = bad = 0
    for nr in range(1, K + 1):
        for b in (0, 1):
            c = b ^ (0 if not frame else
                     (0 if np.allclose(pauli_op(frame) @ P, P @ pauli_op(frame))
                      else 1))
            # rung j<nr must FAIL (s = 1^c), last must SUCCEED (s = c)
            for xs in itertools.product((0, 1), repeat=nr):
                rungs = [((1 ^ c) if j < nr - 1 else c, xs[j])
                         for j in range(nr)]
                got = surgery_gadget(psi, n, p_str, theta, [b] + rungs,
                                     frame=frame, include_xk=include_xk)
                if got is None:
                    continue
                for data, M in got:
                    if norm(data) < 1e-12:
                        continue
                    checked += 1
                    want = F @ (P if M else np.eye(2 ** n)) @ tgt
                    if not same_ray(data, want):
                        bad += 1
    return checked, bad


rng = np.random.default_rng(11)
print("TRUE surgery rung: merge Z_a(x)Z_r -> s_k, split X_r -> x_k\n")

print("with  M = m XOR (x_1 ^ ... ^ x_K)   [the spec's rule]")
tot = totbad = 0
for n in (1, 2):
    for p in ("".join(t) for t in itertools.product("IXYZ", repeat=n)):
        if p.count("I") == n:
            continue
        ch, bd = check(p, n, rng)
        tot += ch
        totbad += bd
print(f"   {tot} branches, {totbad} mismatches")

for fr in ("ZI", "XI"):
    ch, bd = check("XZ", 2, rng, frame=fr)
    print(f"   frame {fr}: {ch} branches, {bd} mismatches")
    tot += ch
    totbad += bd
print(f"   TOTAL {tot}, mismatches {totbad}")

print("\nwith  M = m only  (drop x_k -- MUST fail if x_k is real)")
ch, bd = check("XZ", 2, rng, include_xk=False)
print(f"   {bd}/{ch} wrong")
ch, bd = check("Z", 1, rng, include_xk=False)
print(f"   {bd}/{ch} wrong (single qubit)")
