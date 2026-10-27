"""Critic I: exact state-vector check of the SWAPPED-order gadget (pre-rung
before the open) against the engine's bookkeeping.

Qubits: q (data, random state), h (host, |+>), r (resource |theta>).
Standard order:  open (Z_q Z_h -> m0), rung (Z_h Z_r -> s, X_r -> x), fold (X_h -> m)
Swapped order:   rung (Z_h Z_r -> s, X_r -> x), open (Z_q Z_h -> m0), fold (X_h -> m)
Claim (engine formula): data receives  Z^{x xor m} . diag(1, e^{i (-1)^{s xor m0} theta})
i.e. benign iff s xor m0 == 0 (f = 0 frame), label M = m xor x, identical in both
orders; and after the open, further host Z-rotations by alpha rotate the data by
(-1)^{m0} alpha (so a second rung / the tail behave exactly as in the standard
order). All 8 (s, x, m0) / (m) branches are post-selected and compared up to
global phase; every outcome has probability 1/2 independent of the data."""
import itertools
import numpy as np

rng = np.random.default_rng(7)
I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], complex)
Z = np.diag([1, -1]).astype(complex)
PLUS = np.array([1, 1], complex) / np.sqrt(2)


def kron(*ops):
    out = np.array([[1]], complex)
    for o in ops:
        out = np.kron(out, o)
    return out


def rz(theta):
    return np.diag([1, np.exp(1j * theta)])


def proj(op, outcome):
    """Projector onto eigenvalue (-1)^outcome of the Pauli op."""
    return (np.eye(op.shape[0]) + (-1) ** outcome * op) / 2


def same_up_to_phase(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return False
    ov = abs(np.vdot(a, b)) / (na * nb)
    return abs(ov - 1) < 1e-9


def run_order(psi, theta, order, s, x, m0, m, alpha=None, s2=None, x2=None):
    """order 'std' or 'pre'. Optional second rung with angle alpha AFTER the
    open (outcomes s2, x2) in both orders. Returns (data state, prob)."""
    # qubit order (q, h, r); a second resource r2 is appended when alpha given
    nres = 2 if alpha is not None else 1
    state = psi
    state = np.kron(state, PLUS)                       # h
    res = (np.array([1, 0], complex) + np.exp(1j * theta) * np.array([0, 1], complex)) / np.sqrt(2)
    state = np.kron(state, res)                        # r
    if alpha is not None:
        res2 = (np.array([1, 0], complex) + np.exp(1j * alpha) * np.array([0, 1], complex)) / np.sqrt(2)
        state = np.kron(state, res2)                   # r2
    n = 2 + nres
    def op_at(P, i):
        return kron(*[P if j == i else I2 for j in range(n)])
    ZqZh = op_at(Z, 0) @ op_at(Z, 1)
    ZhZr = op_at(Z, 1) @ op_at(Z, 2)
    Xr = op_at(X, 2)
    Xh = op_at(X, 1)
    prob = 1.0
    def meas(P, o):
        nonlocal state, prob
        state = proj(P, o) @ state
        p = np.vdot(state, state).real
        prob *= p
        if p > 1e-14:
            state = state / np.sqrt(p)
    if order == "std":
        meas(ZqZh, m0); meas(ZhZr, s); meas(Xr, x)
    else:
        meas(ZhZr, s); meas(Xr, x); meas(ZqZh, m0)
    if alpha is not None:
        ZhZr2 = op_at(Z, 1) @ op_at(Z, 3)
        Xr2 = op_at(X, 3)
        meas(ZhZr2, s2); meas(Xr2, x2)
    meas(Xh, m)
    # trace out everything but q: all ancillas are now in product X-eigenstates
    # (post-measurement), so the data state is the q-marginal vector
    full = state.reshape(2, -1)
    # pick the nonzero column (ancillas are in a definite product state)
    U, S, Vh = np.linalg.svd(full)
    assert S[1] < 1e-9, "data not disentangled"
    return U[:, 0], prob


def main():
    thetas = [0.3, np.pi / 4, -np.pi / 4, 1.1, -2.0, 3 * np.pi / 4]
    nchk = 0
    for theta in thetas:
        for trial in range(3):
            psi = rng.normal(size=2) + 1j * rng.normal(size=2)
            psi /= np.linalg.norm(psi)
            for s, x, m0, m in itertools.product((0, 1), repeat=4):
                want = (np.linalg.matrix_power(Z, x ^ m)
                        @ rz((-1) ** (s ^ m0) * theta) @ psi)
                for order in ("std", "pre"):
                    got, p = run_order(psi, theta, order, s, x, m0, m)
                    assert abs(p - 1 / 16) < 1e-9, (order, s, x, m0, m, p)
                    assert same_up_to_phase(got, want), (order, theta, s, x, m0, m)
                    nchk += 1
            # second rung after the open (correction ladder / doubled angle):
            # host rotation by alpha acts on the data as (-1)^{m0} alpha, in
            # both orders, with byproduct Z^{x2} folded into the label
            alpha = float(np.fmod(2 * theta, 2 * np.pi))
            for s, x, m0, m, s2, x2 in itertools.product((0, 1), repeat=6):
                want = (np.linalg.matrix_power(Z, x ^ x2 ^ m)
                        @ rz((-1) ** (s2 ^ m0) * alpha)
                        @ rz((-1) ** (s ^ m0) * theta) @ psi)
                for order in ("std", "pre"):
                    got, p = run_order(psi, theta, order, s, x, m0, m, alpha, s2, x2)
                    assert abs(p - 1 / 64) < 1e-9
                    assert same_up_to_phase(got, want), ("2nd rung", order, theta, s, x, m0, m, s2, x2)
                    nchk += 1
    # the frame f: an X-type frame Pauli on q before the rotation turns
    # Rz(theta) into Rz(-theta): benign iff s xor m0 xor f == 0 -- a pure
    # relabelling of the target angle, independent of the order; checked by
    # conjugation identity
    for theta in thetas:
        assert np.allclose(X @ rz(theta) @ X, np.exp(1j * theta) * rz(-theta))
    print(f"criticI_math: {nchk} post-selected branches agree with the engine's "
          f"formula in BOTH orders (rotation sign (-1)^(s xor m0), label M = m xor "
          f"xor(x), second rung (-1)^(s2 xor m0) alpha); all outcome probabilities 1/2")


if __name__ == "__main__":
    main()
