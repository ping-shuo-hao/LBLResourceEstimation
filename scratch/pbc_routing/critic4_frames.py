"""(7) Frame argument, checked mechanically.

My own symbolic Pauli-frame pass (independent of Gate_tracking) over a
circuit in which every fusable triple cx(a,b); rz(b); cx(a,b) is replaced
by ONE node 'zz' (a,b): a new label whose residue is Z_a Z_b and whose
criterion set is the labels whose current frame Pauli anticommutes with
Z_a Z_b (x[a] ^ x[b] == 1). Compared with compile_frames on the ORIGINAL
circuit: for every rotation (fused or not) the label and crit must agree,
and the final masks must agree label by label. Also the direct claim: the
crit compile_frames gives the fused rz equals {m : x_m[a]^x_m[b]} taken
just before cx1, and label M's final mask equals Z_a Z_b right after cx3."""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import critic4_common as C                                        # noqa: E402
from teleportation.PBCModel.circuits import to_gatenodes           # noqa: E402
from teleportation.GateModel.Design.Gate_tracking import compile_frames  # noqa: E402
from teleportation.GateModel.Design.angles import classify_rotation      # noqa: E402


def my_pass(gates, nq, fused):
    """gates: original list; fused: list of (g1, g3, g2). Returns
    (annotations {gid -> (label, crit)}, final masks {label -> (z, x)})."""
    skip = {g for g1, g3, _ in fused for g in (g1, g3)}
    zz_of = {g2: (g1, g3) for g1, g3, g2 in fused}
    masks, ann, n_lab = {}, {}, 0
    for gid, g in enumerate(gates):
        if gid in skip:
            continue
        if g[0] == "h":
            q = g[1]
            for z, x in masks.values():
                z[q], x[q] = x[q], z[q]
            continue
        if g[0] == "cx":
            c, t = g[1], g[2]
            for z, x in masks.values():
                x[t] ^= x[c]
                z[c] ^= z[t]
            continue
        q, th = g[1], g[2]
        kind = classify_rotation("rz", th)
        if gid in zz_of:
            a, b = gates[zz_of[gid][0]][1], gates[zz_of[gid][0]][2]
            assert b == q
            assert kind in ("tlike", "general")
            crit = frozenset(m for m, (z, x) in masks.items() if x[a] ^ x[b])
            ann[gid] = (n_lab, crit)
            z = [0] * nq
            x = [0] * nq
            z[a] = z[b] = 1
            masks[n_lab] = (z, x)
            n_lab += 1
            continue
        if kind == "clifford":
            k = int(round(th / (math.pi / 2)))
            if k % 2:
                for z, x in masks.values():
                    z[q] ^= x[q]
            continue
        crit = frozenset(m for m, (z, x) in masks.items() if x[q])
        ann[gid] = (n_lab, crit)
        z = [0] * nq
        x = [0] * nq
        z[q] = 1
        masks[n_lab] = (z, x)
        n_lab += 1
    return ann, masks


def check(name, nq, gates):
    comp = compile_frames(to_gatenodes(gates))
    fused = C.fusable_triples(gates, comp.annotations)
    mine, final = my_pass(gates, nq, fused)
    ref = {gid: (a.label, frozenset(a.crit)) for gid, a in comp.annotations.items()}
    assert set(mine) == set(ref), (name, set(mine) ^ set(ref))
    for gid in ref:
        assert mine[gid] == ref[gid], (name, gid, mine[gid], ref[gid])
    for m, (z, x) in final.items():
        assert comp.frame_final[m] == (z, x), (name, m)
    # the direct claim on every fused triple
    for g1, g3, g2 in fused:
        a, b = gates[g1][1], gates[g1][2]
        def bit(v, q):                      # a prefix may compile fewer qubits
            return v[q] if q < len(v) else 0
        pre = compile_frames(to_gatenodes(gates[:g1]))          # just before cx1
        anti = frozenset(m for m, (z, x) in pre.frame_final.items()
                         if bit(x, a) ^ bit(x, b))
        assert anti == frozenset(comp.annotations[g2].crit), (name, g2, anti)
        post = compile_frames(to_gatenodes(gates[:g3 + 1]))     # right after cx3
        z, x = post.frame_final[comp.annotations[g2].label]
        assert all(bit(z, q) == (1 if q in (a, b) else 0) for q in range(nq)) \
            and not any(x), (name, g2, z, x)
    return len(fused), len(ref)


if __name__ == "__main__":
    tot_f = tot_r = 0
    for name, (nq, gates, _) in C.circuits().items():
        f, r = check(name, nq, gates)
        tot_f += f
        tot_r += r
        print(f"  {name:9s} fusable={f:3d} rotations={r:3d}  ok")
    # a few hundred random circuits with triples, incl. tlike angles and
    # Clifford-classified rz's between labels
    import random
    for s in range(300):
        rng = random.Random(s)
        nq = rng.randrange(2, 7)
        nq2, gates, _ = C.triple_circuit(nq, rng.randrange(10, 60), 500 + s,
                                         n_triples=rng.randrange(1, 6),
                                         n_decoys=rng.randrange(0, 5))
        f, r = check(f"rand{s}", nq2, gates)
        tot_f += f
        tot_r += r
    print(f"frame check: {tot_f} fused triples, {tot_r} rotations compared; "
          f"all labels, crit sets and final masks identical")
