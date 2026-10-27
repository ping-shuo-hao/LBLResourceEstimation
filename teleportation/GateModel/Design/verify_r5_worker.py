#!/usr/bin/env python3
"""R5 helper of verify_schedule.py. Run with `python -I` so nothing but the
given code root provides the `teleportation` package:

    verify_r5_worker.py ROOT JOBS.json   ->  JSON on stdout

JOBS = [[circuit_path, "A0" | "BASE", k, seed], ...]. For each job the
shipped scheduler runs through ROOT's execution.run (r = 17, engine
defaults); the result row is [path, sched, k, seed, cycles, sha1 of the
per-round action stream, number of actions, total_rounds]."""

import hashlib
import json
import sys

root, jobs = sys.argv[1], json.load(open(sys.argv[2]))
sys.path.insert(0, root)

import teleportation.GateModel.Design.execution as X               # noqa: E402
from teleportation.GateModel.Design.scheduler_baseline import (    # noqa: E402
    BaselineScheduler)
from teleportation.GateModel.Design.scheduler_hybrid import (      # noqa: E402
    HybridScheduler)

rows = []
for path, sched, k, seed in jobs:
    sch = HybridScheduler(path, 17) if sched == "A0" else \
        BaselineScheduler(path, 17)
    h, cnt, orig = hashlib.sha1(), [0], sch.decide

    def decide(view, orig=orig, h=h, cnt=cnt):
        acts = orig(view) or []
        if acts:
            h.update(f"{view.t}:{list(acts)!r};".encode())
            cnt[0] += len(acts)
        return acts
    sch.decide = decide
    res = X.run(path, sch, k=k, r=17, seed=seed)
    rows.append([path, sched, k, seed, res.cycles, h.hexdigest(), cnt[0],
                 res.total_rounds])
print(json.dumps(dict(exec_file=X.__file__, results=rows)))
