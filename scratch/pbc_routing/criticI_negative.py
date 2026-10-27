"""Critic I negative controls: seeded violations of the PI rules must be
CAUGHT by audit_pi and/or check_pi (otherwise the green grid proves
nothing). Also: the UNMODIFIED audit on PI(pre=True) runs must fail ONLY
for the two stated reasons (pre-rung record precedes m0; aborted gadgets),
which shows the remap is necessary and no wider than stated."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import criticI_common as C                                        # noqa: E402
import variants_pre as PRE                                        # noqa: E402
from teleportation.PBCModel.engine import OPEN_TIME, MX_TIME, EPS  # noqa: E402
from teleportation.PBCModel.tests.test_realizability import audit  # noqa: E402

CIRC = C.circuits()


class EarlyRealize(PRE.PI):                 # label realized at reservation
    def _reserve(self, g, tile, pos, h, zv, dep):
        super()._reserve(g, tile, pos, h, zv, dep)
        self.realized.add(self.ann[g.gid].label)


class NoHostWait(PRE.PI):                   # open while the pre-rung is in flight
    def _try_relocate(self, g):
        gad = self._pre_of.get(g)
        if gad is None:
            return super()._try_relocate(g)
        host = gad.host
        saved = host.busy
        if host.busy_until() > self.t + EPS:
            host.busy = saved + [(self.t, self.t)]   # pretend free
            try:
                ok = super()._try_relocate(g)
            finally:
                if not ok:
                    host.busy = saved
                else:
                    # keep the rung interval AND the open interval (overlap)
                    host.busy = saved + [host.busy[-1]]
            return ok
        return super()._try_relocate(g)


class StdWhileHosted(PRE.PI):               # data-anchored racing not suppressed
    def _process_prep(self, anchor_tile, owner, *a, **k):
        return PRE.V.LightTraffic._process_prep(self, anchor_tile, owner, *a, **k)

    def _execute_rz(self, g):               # and the engine's std path runs
        if g in self._pre_of:
            return PRE.V.LightTraffic._execute_rz(self, g)
        return super()._execute_rz(g)


class EarlyM0(PRE.PI):                      # m0 published at the open's START
    def _schedule_meas(self, end, gad, kind):
        if kind == "open" and isinstance(gad, PRE.PreGadget):
            end = self.t
        super()._schedule_meas(end, gad, kind)


class NoAbortMX(PRE.PI):                    # abandon releases the host instantly
    def _abandon(self, g, gad):
        host = gad.host
        self._clear_preparing(gad, gad.preparing)
        if host.busy_until() > self.t + EPS:
            self._push_time(host.busy_until())
            return
        gad.phase, gad.aborted, gad.t_end = "done", True, self.t
        host.remove(gad)
        self.active_hosts.discard(host)
        del self._pre_of[g]
        self._ready_since.pop(g, None)
        self._no_pre.add(g.gid)
        g.in_prep = True
        self.stats["pre_abandoned"] += 1
        self._push_time(self.t)


class ReserveActive(PRE.PI):                # reservation ignores active hosts
    def _free_hosts(self):
        return [h for h in self.host_tiles if h.busy_until() <= self.t + EPS
                and (h.top() is None or isinstance(h.top(), PRE.PreGadget))]


class WrongBit(PRE.PI):                     # commits with a flipped pre bit
    def _publish_measurement(self, end, gid, kind, gad):
        super()._publish_measurement(end, gid, kind, gad)
        if kind == "rung" and isinstance(gad, PRE.PreGadget) and gad.phase == "pre":
            gad.bit ^= 1


def try_catch(cls, name, want_fail_in=("audit_pi", "check_pi")):
    caught, ran = set(), 0
    for cname in ("qft_5", "cx_b", "rnd_c", "rz_only"):
        nq, gates = CIRC[cname]
        for seed in range(4):
            for d, k, kn in ((3, 3, dict()), (13, 5, dict(pre_floor=0, abandon=2.0))):
                eng = cls(nq, gates, d=d, seed=seed, extra_ancilla=k,
                          record_events=True, **kn)
                eng.realized = C.TimedSet(eng)
                try:
                    cyc = eng.run()
                except RuntimeError as exc:
                    caught.add("RuntimeError")
                    continue
                ran += 1
                try:
                    PRE.audit_pi(eng, cyc, *C.counts(gates), gates)
                except AssertionError as exc:
                    caught.add("audit_pi")
                try:
                    C.check_pi(eng, cyc, gates)
                except AssertionError as exc:
                    caught.add("check_pi")
                except Exception as exc:
                    caught.add(f"check_pi:{type(exc).__name__}")
    status = "CAUGHT" if caught & set(want_fail_in) or (caught and not ran) else "MISSED"
    print(f"  {name:16s} {status:7s} by {sorted(caught) or 'nothing'} ({ran} completed runs)")
    return status == "CAUGHT"


def unmodified_audit_reasons():
    """The verbatim audit on PI(pre=True): classify the failure."""
    reasons = {}
    for cname in ("qft_5", "cx_b", "rnd_c", "rz_only", "qpeexact_4"):
        nq, gates = CIRC[cname]
        for seed in range(6):
            for d, k, kn in ((3, 3, dict()), (13, 5, dict(pre_floor=0, abandon=2.0)),
                             (3, 2, dict(abandon=1e9))):
                eng = C.make_pi(nq, gates, seed, d, k, **kn)
                cyc = eng.run()
                n_ab = eng.stats["pre_abandoned"]
                n_pre = sum(1 for g in eng.gadgets if isinstance(g, PRE.PreGadget)
                            and not g.aborted and g.pre_inj is not None)
                try:
                    audit(eng, cyc, *C.counts(gates), gates)
                    key = "PASS"
                except AssertionError as exc:
                    msg = str(exc)
                    if "'rung', 'm0'" in msg or ("rung" in msg and "m0" in msg):
                        key = "R6 shape (rung before m0)"
                    elif "foldback" in msg or "resolved" in msg or "gadget" in msg and "done" in msg:
                        key = "R4 (aborted gadget: no fold)"
                    else:
                        key = "other: " + msg[:90]
                reasons.setdefault(key, []).append((cname, seed, d, k, n_pre, n_ab))
    for key, lst in reasons.items():
        print(f"  unmodified audit on PI(pre=True): {key}: {len(lst)} runs; e.g. {lst[0]}")
    # PASS must only happen when there is nothing to remap
    for key, lst in reasons.items():
        if key == "PASS":
            assert all(n_pre == 0 and n_ab == 0 for *_, n_pre, n_ab in lst), lst[:3]
    return reasons


if __name__ == "__main__":
    print("criticI_negative: seeded violations")
    ok = True
    ok &= try_catch(EarlyRealize, "EarlyRealize")
    ok &= try_catch(NoHostWait, "NoHostWait")
    ok &= try_catch(StdWhileHosted, "StdWhileHosted")
    ok &= try_catch(EarlyM0, "EarlyM0")
    ok &= try_catch(NoAbortMX, "NoAbortMX")
    ok &= try_catch(ReserveActive, "ReserveActive")
    ok &= try_catch(WrongBit, "WrongBit")
    print("all seeded violations caught:", ok)
    unmodified_audit_reasons()
