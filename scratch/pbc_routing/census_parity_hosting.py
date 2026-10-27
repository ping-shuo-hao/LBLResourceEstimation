#!/usr/bin/env python3
"""Census of fusable  cx(a,b); rz(theta) b; cx(a,b)  triples (parity hosting, P4).

Run from the project root:  .venv/bin/python scratch/pbc_routing/census_parity_hosting.py

strict : nothing else touches a or b between the two cx (program order per wire);
relaxed: additionally Clifford rz on a or b may sit between them (Z on the control
         commutes through cx; Clifford Z on the target becomes a Clifford ZZ).
Exactly one non-Clifford rz on b is required in both variants; greedy left-to-right,
each gate consumed by at most one triple.

Bus model: a CNOT occupies L tiles for 2 cycles; a fused gadget replaces TWO
CNOTs by one 1-cycle merge over ~1.0*L tiles  ->  saved = F*(4L - L) = 3FL,
baseline = 2L*#cx, so reduction% = 3F/(2*#cx) (independent of L).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from teleportation.PBCModel.circuits import load_qasm_circuit     # noqa: E402
from teleportation.PBCModel.engine import is_non_clifford         # noqa: E402

CIRCUITS = [
    ("qft_n18", "data/circuits/QasmBench/Clifford+Rz/qft_n18.qasm", 11.2),
    ("qft_n29", "data/circuits/QasmBench/Clifford+Rz/qft_n29.qasm", 16.2),
    ("qft_n63", "data/circuits/QasmBench/Clifford+Rz/qft_n63.qasm", 24.5),
    ("swap_test_n41", "data/circuits/QasmBench/Clifford+Rz/swap_test_n41.qasm", 12.0),
    ("adder_n64", "data/circuits/QasmBench/Clifford+Rz/adder_n64.qasm", 12.0),
    ("ising_n34", "data/circuits/QasmBench/Clifford+Rz/ising_n34.qasm", 12.0),
    ("mqt/qft_5", "data/circuits/mqt/Clifford+Rz/qft_5.qasm", 12.0),
    ("mqt/qft_8", "data/circuits/mqt/Clifford+Rz/qft_8.qasm", 12.0),
    ("mqt/qft_10", "data/circuits/mqt/Clifford+Rz/qft_10.qasm", 12.0),
]


def wires(g):
    return (g[1], g[2]) if g[0] == "cx" else (g[1],)


def diagnostics(gates, consumed):
    """(identity pairs, near-misses).  identity pair = cx(a,b);cx(a,b) adjacent on
    BOTH wires (the loader dropped a sub-1e-6 rz between them -> the two CNOTs cancel);
    near-miss = non-Clifford rz on b, not next to any fused gate, whose per-wire
    neighbours are both cx targeting b with DIFFERENT controls (Toffoli-style ladder,
    not P4-fusable)."""
    per_wire, pos = {}, {}
    for k, g in enumerate(gates):
        for w in wires(g):
            pos[(k, w)] = len(per_wire.setdefault(w, []))
            per_wire[w].append(k)
    ident, near = 0, 0
    for k, g in enumerate(gates):
        if g[0] == "cx":
            a, b = g[1], g[2]
            pa, pb = pos[(k, a)], pos[(k, b)]
            if pa > 0 and pb > 0 and per_wire[a][pa - 1] == per_wire[b][pb - 1] \
                    and gates[per_wire[a][pa - 1]] == g:
                ident += 1
        elif g[0] == "rz" and is_non_clifford(g[2]):
            b, p = g[1], pos[(k, g[1])]
            seq = per_wire[b]
            if 0 < p < len(seq) - 1:
                gp, gn = gates[seq[p - 1]], gates[seq[p + 1]]
                if seq[p - 1] in consumed or seq[p + 1] in consumed:
                    continue
                if gp[0] == "cx" and gn[0] == "cx" and gp[2] == b == gn[2] and gp[1] != gn[1]:
                    near += 1
    return ident, near


def count_triples(gates, relaxed):
    """Greedy census; returns number of fused triples."""
    per_wire = {}                                   # wire -> [gate idx ...]
    pos = {}                                        # (idx, wire) -> position in per_wire[wire]
    for k, g in enumerate(gates):
        for w in wires(g):
            pos[(k, w)] = len(per_wire.setdefault(w, []))
            per_wire[w].append(k)

    def is_cliff_rz(g, w):
        return g[0] == "rz" and g[1] == w and not is_non_clifford(g[2])

    def is_nc_rz(g, w):
        return g[0] == "rz" and g[1] == w and is_non_clifford(g[2])

    consumed, n = set(), 0
    for k, g in enumerate(gates):
        if g[0] != "cx" or k in consumed:
            continue
        a, b = g[1], g[2]
        # walk back on wire b: [Clifford rz]* , exactly one non-Clifford rz, then cx(a,b)
        seq_b = per_wire[b]
        p = pos[(k, b)] - 1
        between_b, nc = [], None
        ok = False
        while p >= 0:
            j = seq_b[p]
            gj = gates[j]
            if j in consumed:
                break
            if is_nc_rz(gj, b) and nc is None:
                nc = j
            elif relaxed and is_cliff_rz(gj, b):
                pass
            elif gj[0] == "cx" and gj[1] == a and gj[2] == b and nc is not None:
                ok = True
                break
            else:
                break
            between_b.append(j)
            p -= 1
        if not ok:
            continue
        i = seq_b[p]
        # walk back on wire a from k: [Clifford rz]* then the same cx i
        seq_a = per_wire[a]
        q = pos[(k, a)] - 1
        between_a = []
        while q >= 0 and seq_a[q] != i:
            if relaxed and is_cliff_rz(gates[seq_a[q]], a) and seq_a[q] not in consumed:
                between_a.append(seq_a[q])
                q -= 1
            else:
                break
        if q < 0 or seq_a[q] != i:
            continue
        consumed.update([i, k] + between_b + between_a)
        n += 1
    return n, consumed


def main():
    hdr = ("circuit", "nq", "gates", "cx", "rz_nc", "rz_cl", "h",
           "F_strict", "F_relax", "cx_rm%", "rz_fus%", "L", "saved_tc", "red%",
           "ident_pairs", "red%+ident", "near_miss")
    rows = []
    for name, rel, L in CIRCUITS:
        nq, gates = load_qasm_circuit(ROOT / rel)
        cx = sum(g[0] == "cx" for g in gates)
        rz_nc = sum(g[0] == "rz" and is_non_clifford(g[2]) for g in gates)
        rz_cl = sum(g[0] == "rz" and not is_non_clifford(g[2]) for g in gates)
        h = sum(g[0] == "h" for g in gates)
        Fs, _ = count_triples(gates, relaxed=False)
        Fr, consumed = count_triples(gates, relaxed=True)
        ident, near = diagnostics(gates, consumed)
        F = Fr                                         # ceiling uses the relaxed count
        cx_rm = 100.0 * 2 * F / cx if cx else 0.0
        rz_fus = 100.0 * F / rz_nc if rz_nc else 0.0
        saved = F * (2 * 2 * L - 1 * 1.0 * L)          # two 2-cycle CNOTs -> one 1-cycle merge
        red = 100.0 * saved / (2 * L * cx) if cx else 0.0
        red_i = 100.0 * (saved + ident * 4 * L) / (2 * L * cx) if cx else 0.0
        rows.append((name, nq, len(gates), cx, rz_nc, rz_cl, h, Fs, Fr,
                     f"{cx_rm:.1f}", f"{rz_fus:.1f}", L, f"{saved:.0f}", f"{red:.1f}",
                     ident, f"{red_i:.1f}", near))
    widths = [max(len(str(r[i])) for r in rows + [hdr]) for i in range(len(hdr))]
    for r in [hdr] + rows:
        print("  ".join(str(v).rjust(w) for v, w in zip(r, widths)))
    print("\nF_* = fused triples (strict / relaxed); cx_rm% = 2F/cx; rz_fus% = F/rz_nc;"
          " saved_tc = 3FL bus-tile-cycles; red% = 3F/(2cx) (relaxed F);"
          "\nident_pairs = adjacent cx(a,b);cx(a,b) with nothing between (cancel, 4L each,"
          " no merge) -> red%+ident; near_miss = rz_nc between cx targets with different"
          " controls (Toffoli ladder).")


if __name__ == "__main__":
    main()
