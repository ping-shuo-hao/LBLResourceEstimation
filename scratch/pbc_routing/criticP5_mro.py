"""Q1: MRO / hook reach for P4L5.
 (i)  static: each GuardMixin hook is the attribute P4L5 resolves to;
 (ii) dynamic: sys.setprofile records every code object executed during
      full runs; the GuardMixin hook bodies, P4's fused _execute_cnot body,
      _pick_fused_host, and the engine bodies they wrap must all appear;
      a FusedZZ must have reached P4._execute_cnot (fused commits > 0);
 (iii) fused counts / fused_done equal P4's on the same runs."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
import critic_common as CC
import variants as V
import variants_p4 as P4M
import variants_p4l5 as P5
import variants_guard as VG
from teleportation.PBCModel.engine import Engine

HOOKS = ("_process_gadget", "_host_candidates", "_process_prep", "_connect",
         "_try_relocate", "_single_qubit_candidates", "_dfs_path", "_release_path",
         "_detect", "_break_cycle", "_waits_on", "_reaches", "_zsites",
         "_process_gadget_jump", "_filter", "_guarded")
bad = []
for name in HOOKS:
    if getattr(P5.P4L5, name) is not getattr(VG.GuardMixin, name):
        bad.append(("static", name, next(c.__name__ for c in P5.P4L5.__mro__ if name in c.__dict__)))
assert P5.P4L5.__dict__["_execute_cnot"] is P5.P4L5._execute_cnot
# super() chain of P4L5._execute_cnot: GuardMixin has none -> P4's
assert "_execute_cnot" not in VG.GuardMixin.__dict__
assert P4M.P4.__dict__["_execute_cnot"] is P4M.P4._execute_cnot
print("static MRO:", [c.__name__ for c in P5.P4L5.__mro__])
print("static hooks resolve to GuardMixin:", not bad, bad)

# ---- dynamic: which code objects actually run -------------------------------
WANT = {
    "GuardMixin._process_gadget": VG.GuardMixin._process_gadget.__code__,
    "GuardMixin._detect": VG.GuardMixin._detect.__code__,
    "GuardMixin._host_candidates": VG.GuardMixin._host_candidates.__code__,
    "GuardMixin._process_prep": VG.GuardMixin._process_prep.__code__,
    "GuardMixin._connect": VG.GuardMixin._connect.__code__,
    "GuardMixin._dfs_path": VG.GuardMixin._dfs_path.__code__,
    "GuardMixin._try_relocate": VG.GuardMixin._try_relocate.__code__,
    "GuardMixin._single_qubit_candidates": VG.GuardMixin._single_qubit_candidates.__code__,
    "GuardMixin._waits_on": VG.GuardMixin._waits_on.__code__,
    "GuardMixin._reaches": VG.GuardMixin._reaches.__code__,
    "P4L5._execute_cnot": P5.P4L5._execute_cnot.__code__,
    "P4._execute_cnot": P4M.P4._execute_cnot.__code__,
    "P4._pick_fused_host": P4M.P4._pick_fused_host.__code__,
    "P4._unfuse": P4M.P4._unfuse.__code__,
    "Light._host_candidates": V.Light._host_candidates.__code__,
    "TrafficMixin._hosts_cut_off": V.TrafficMixin._hosts_cut_off.__code__,
    "Engine._process_gadget": Engine._process_gadget.__code__,
    "Engine._process_prep": Engine._process_prep.__code__,
    "Engine._connect": Engine._connect.__code__,
    "Engine._execute_cnot": Engine._execute_cnot.__code__,
    "Engine._try_relocate": Engine._try_relocate.__code__,
    "Engine._pick_host": Engine._pick_host.__code__,
}
NOT_WANT = {"GuardMixin._break_cycle (no-break run)": VG.GuardMixin._break_cycle.__code__}
seen = {}
def prof(frame, event, arg):
    if event == "call":
        co = frame.f_code
        seen[co] = seen.get(co, 0) + 1
def traced_run(eng):
    sys.setprofile(prof)
    try:
        return eng.run()
    finally:
        sys.setprofile(None)

circ = CC.circuits()
# fusion-heavy circuits: QFT / QPE (cp decomposition gives cx-rz-cx triples);
# the recorded trap (rand8) for the detector's break path; k=4 for _hosts_cut_off
cases = [("qft_5", 2, 3, 7), ("qft_4", 1, 13, 3), ("qpeexact_4", 4, 3, 1),
         ("dense6", 3, 3, 5), ("rand8", 1, 3, 2)]
all_ok = True
union = {}
for name, k, d, seed in cases:
    nq, gates = circ[name]
    seen.clear()
    a = P5.make("P4L5", nq, gates, seed, d, k, record_events=True)
    cyc = traced_run(a)
    b = P4M.make("P4", nq, gates, seed, d, k, record_events=True)
    cyc_b = b.run()
    for co, n in seen.items():
        union[co] = union.get(co, 0) + n
    if a.stats["cycle_breaks"] == 0:
        unexpected = [n for n, co in NOT_WANT.items() if co in seen]
    else:
        unexpected = []
    same_fused = (a.stats["fused"] == b.stats["fused"] and a.fused_done == b.fused_done
                  and a.stats["unfused"] == b.stats["unfused"])
    print(f"{name} k={k} d={d} s={seed}: cycles P4L5 {cyc} P4 {cyc_b}; fused {a.stats['fused']} / P4 {b.stats['fused']} "
          f"unfused {a.stats['unfused']}; breaks {a.stats['cycle_breaks']} checks {a.stats['cycle_checks']}")
    print("   calls:", {n: seen.get(co, 0) for n, co in WANT.items()})
    if unexpected:
        print("   UNEXPECTED:", unexpected); all_ok = False
    if not same_fused:
        print("   FUSED MISMATCH vs P4"); all_ok = False
    if a.stats["fused"] == 0 and name.startswith("q"):
        print("   no fused commit in a QFT/QPE run?"); all_ok = False
missing = [n for n, co in WANT.items() if co not in union]
print("code objects never executed over the 5 runs:", missing)
all_ok = all_ok and not missing
print("Q1 dynamic OK:", all_ok)
