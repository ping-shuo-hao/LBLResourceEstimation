"""Which blocking situations does the preemption rule actually meet, and
does it decline every non-host-prep blocker? Classify every not-ready tile
on every CNOT path at every _execute_cnot call (P and GP, several seeds)."""
from collections import Counter
from critic_common import circuits, make, audit_run, check_log, CritP, CritGP2, EPS
from teleportation.PBCModel.engine import HostGadget, Rz, Cnot

class Cover:
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.cover = Counter()
    def _preempt_host_preps(self, g, path):
        kinds = []
        for tile in path:
            if tile.busy_until() <= self.t + EPS and tile.top() is g:
                continue
            q = tile.queue
            if tile.kind != "anc":
                kinds.append("data_tile_busy")
            elif tile.top() is g:
                kinds.append("anc_g_at_head_but_busy")
            elif not q:
                kinds.append("anc_empty_queue_busy")
            else:
                o, assoc = q[0]
                pos = next((i for i, (x, _) in enumerate(q) if x is g), None)
                if isinstance(o, Cnot):
                    kinds.append("other_cnot_at_head")
                elif isinstance(o, Rz):
                    kinds.append("data_anchored_prep_at_head" + ("_corner" if assoc is not None else ""))
                elif isinstance(o, HostGadget):
                    pair = (tile, None)
                    if pos != 1:
                        kinds.append(f"host_prep_head_g_at_pos{pos}")
                    elif tile.busy_until() <= self.t + EPS:
                        kinds.append("host_prep_matured")
                    elif pair not in o.preparing:
                        kinds.append("host_claim_not_live")
                    else:
                        kinds.append("host_prep_in_progress")
                else:
                    kinds.append("other")
        n0 = self.stats["preempt"]
        super()._preempt_host_preps(g, path)
        did = self.stats["preempt"] - n0
        if did:
            assert all(k == "host_prep_in_progress" for k in kinds), kinds
            assert did == len(kinds)
            self.cover["PREEMPTED paths"] += 1
        elif kinds:
            self.cover["declined paths: " + ("all host preps?!" if all(k == "host_prep_in_progress" for k in kinds) else "mixed/other")] += 1
        for k in kinds:
            self.cover[("victim " if did else "blocker ") + k] += 1

class CP(Cover, CritP): pass
class CGP(Cover, CritGP2): pass

C = circuits()
tot = Counter()
for name in ("qft_5", "rand6", "rand8", "dense6", "qpeexact_4"):
    nq, gates = C[name]
    for d in (3, 13):
        for k in (1, 3, 5):
            for seed in range(4):
                for cls in (CP, CGP):
                    eng = cls(nq, gates, d=d, seed=seed, extra_ancilla=k, record_events=True)
                    audit_run(eng, gates); check_log(eng)
                    tot.update(eng.cover)
for k, v in sorted(tot.items()):
    print(f"{v:7d}  {k}")
