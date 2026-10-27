import argparse
import collections
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback
import zipfile

import numpy as np

ROOT = Path(__file__).resolve()
for parent in (Path.cwd(), *ROOT.parents):
    if (parent / 'teleportation' / 'PBCModel' / 'engine.py').is_file():
        sys.path.insert(0, str(parent))
        break
    if (parent / 'PBCModel' / 'engine.py').is_file() and parent.name == 'teleportation':
        sys.path.insert(0, str(parent.parent))
        break
from teleportation.PBCModel import engine as mod

TOL = 1e-8


def coord(t):
    return (t.row, t.col)


def near(a, b):
    return abs(a - b) <= TOL


def adj(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1]) == 1


def cliff(a):
    return abs(math.fmod(a, math.pi / 2)) <= 1e-6


def serial(x):
    if isinstance(x, dict):
        return {str(k): serial(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [serial(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if hasattr(x, 'row'):
        return list(coord(x))
    return x


class Checked(mod.Engine):
    def __init__(self, *args, **kwargs):
        self.issues = []
        self.tokens = {}
        self.groups = {}
        self.calls = []
        self.current = None
        self.pub = None
        self.draws = []
        self.script = None
        self.plans = {}
        self.pub_calls = 0
        self.script_pos = 0
        self.insert_midpoints = False
        self.trace_hits = collections.Counter()
        self.cancelled = []
        self.last_clock = 0.0
        super().__init__(*args, **kwargs)

    def check(self, ok, code, **evidence):
        if not ok:
            item = dict(code=code, time=self.t, **serial(evidence))
            if len(self.issues) < 100 and item not in self.issues:
                self.issues.append(item)
        return bool(ok)

    def _coin(self):
        if self.pub is not None and self.pub[0] in self.plans:
            gid,kind,end=self.pub;plan=self.plans[gid]
            if kind=='open':bit=plan['m0']
            elif kind=='fold':
                xpar=0
                for rec in self.meas_record:
                    if rec[1]==gid and rec[2]=='rung':xpar^=rec[4]
                bit=plan['label']^xpar
            else:
                idx=sum(r[1]==gid and r[2]=='rung' for r in self.meas_record)
                if idx>20:raise RuntimeError('scripted gadget exceeded 20 rungs')
                bit=plan['x'] if self.pub_calls else plan['m0']^plan['parity']^int(idx<plan['failures'])
            self.pub_calls+=1
        elif self.script is None:
            bit = super()._coin()
        else:
            if self.script_pos >= len(self.script):
                raise AssertionError('measurement script exhausted')
            bit = self.script[self.script_pos]
            self.script_pos += 1
        self.draws.append((self.t, self.pub, bit))
        if self.current is not None:
            self.current['coins'].append(bit)
        return bit

    def _busy(self, tile, s, e, tag, gid, expected=None):
        self.check(near(s, self.t), 'BILL_TIME', tag=tag, start=s, gid=gid)
        self.check(e >= s-TOL, 'NEGATIVE_INTERVAL', tag=tag, end=e)
        if e > s+TOL:
            self.check(tile.busy_until() <= s+TOL, 'TILE_OVERLAP', tile=coord(tile),
                       old=list(tile.busy[-1]), interval=(s,e), tag=tag, gid=gid)
        top = tile.top()
        if tag == 'open':
            self.check(top is None or getattr(top, 'gid', None) == gid,
                       'OPEN_FOREIGN_CLAIM', tile=coord(tile), gid=gid,
                       owner=getattr(top, 'gid', None))
        elif tag != 'prep':
            self.check(top is not None and getattr(top, 'gid', None) == gid,
                       'QUEUE_HEAD', tile=coord(tile), tag=tag, gid=gid,
                       owner=getattr(top, 'gid', None))
        if tile in getattr(self, 'active_hosts', ()):
            owner = next((g for g in self.gadgets if g.host is tile and g.phase != 'done'), None)
            if owner is None and isinstance(top, mod.HostGadget):
                owner = top
            self.check(owner is not None and owner.gid == gid,
                       'HOST_FOREIGN_USE', tile=coord(tile), tag=tag, gid=gid)
        if tag == 'prep':
            old = self.tokens.get(coord(tile))
            self.check(old is None or old['used'] or old['cancelled'],
                       'HELD_STATE_OVERWRITTEN', tile=coord(tile), previous=old)
            self.check(top is not None, 'PREP_OWNER', tile=coord(tile))
            self.tokens[coord(tile)] = dict(owner=getattr(top, 'gid', None),
                theta=getattr(top, 'theta', None), start=s, end=e, used=False, cancelled=False)
            if self.parallel and self.host_strategy == 'hybrid':
                self.check(tile not in self.slot_tiles, 'SLOT_PREPARATION', tile=coord(tile))
        else:
            key = (tag, gid, s, e)
            if key not in self.groups:
                owner = self.current['owner'] if self.current else None
                self.groups[key] = dict(tag=tag, gid=gid, start=s, end=e, tiles=[],
                    orientation={q: t.rotated for q,t in self.data.items()},
                    theta=getattr(owner, 'theta', None),
                    name=getattr(owner, 'name', None),
                    anchor=coord(owner.host) if isinstance(owner, mod.HostGadget) else
                           (coord(self.data[owner.qubit]) if isinstance(owner, mod.Rz) else None),
                    z_vertical=getattr(owner, 'z_vertical', None))
            group = self.groups[key]
            self.check(coord(tile) not in group['tiles'], 'DUPLICATE_PARTICIPANT', gid=gid, tag=tag)
            group['tiles'].append(coord(tile))
            if tag in ('rung', 'inject') and self.current:
                owner = self.current['owner']
                is_resource = any(a is tile for a,c in owner.preparing)
                if is_resource:
                    tok = self.tokens.get(coord(tile))
                    required = tag == 'rung' or (owner.name != 'Hadamard' and not cliff(owner.theta))
                    self.check(tok is not None and tok['owner'] == gid and not tok['used']
                               and not tok['cancelled'] and tok['end'] <= s+TOL,
                               'RESOURCE_NOT_READY', tile=coord(tile), token=tok, gid=gid)
                    if tok is not None:
                        self.check(not required or tok['end'] > tok['start']+TOL,
                                   'ZERO_MAGIC_PREPARATION', token=tok, gid=gid)
                        self.check(tok['theta'] is not None and
                                   abs(math.remainder(tok['theta']-owner.theta, 2*math.pi)) < TOL,
                                   'RESOURCE_ANGLE', token=tok, theta=owner.theta, gid=gid)
                        tok['used'] = True
                        group['resource'] = coord(tile)
                        group['prepared_at'] = tok['end']
        super()._busy(tile, s, e, tag, gid, expected)

    def _record(self, tile, s, e, tag, gid):
        if tag == 'prep_trunc':
            tok = self.tokens.get(coord(tile))
            self.check(tok is not None and not tok['used'], 'INVALID_DISCARD', tile=coord(tile), token=tok)
            if tok:
                tok['cancelled'] = True
                self.cancelled.append(dict(tile=coord(tile), time=s, **tok))
        return super()._record(tile,s,e,tag,gid)

    def _clear_preparing(self, owner, preparing, keep=None):
        before = {coord(t): list(t.busy) for t in self.tiles.values()}
        allowed = {coord(a) for a,c in preparing if keep is None or (a,c) != keep}
        for a,c in preparing:
            if coord(a) in allowed:
                self.check(a.top() is owner, 'DISCARD_FOREIGN_RESOURCE', gid=owner.gid, tile=coord(a))
        out = super()._clear_preparing(owner, preparing, keep)
        for rc,old in before.items():
            now = self.tiles[rc].busy
            if now != old:
                self.check(rc in allowed, 'FOREIGN_TRUNCATION', tile=rc, gid=owner.gid)
                self.check(len(now) <= len(old) and now[:-1] == old[:max(0,len(now)-1)],
                           'HISTORY_REWRITE', tile=rc, gid=owner.gid)
        return out

    def _invoke(self, method, owner):
        old = self.current
        context = dict(owner=owner, coins=[], start=self.t,
                       theta=getattr(owner, 'theta', None))
        self.current = context
        n = len(self.events)
        try:
            return method(owner)
        finally:
            ev = self.events[n:]
            tags = {e[4] for e in ev if e[5] == owner.gid}
            for tag in ('inject','rung','tail'):
                if tag in tags:
                    self.calls.append(dict(gid=owner.gid, tag=tag, time=context['start'],
                        theta=context['theta'], coins=list(context['coins']),
                        name=getattr(owner,'name',None)))
            self.current = old

    def _try_relocate(self, g):
        succeeded=getattr(g,'succeeded',False)
        result=super()._try_relocate(g)
        self.check(not (result and succeeded),'RELOCATED_COMPLETED_ROTATION',gid=g.gid)
        return result

    def _execute_rz(self, g):
        return self._invoke(super()._execute_rz, g)

    def _inject_rung(self, g):
        return self._invoke(super()._inject_rung, g)

    def _process_gadget(self, g):
        n = len(self.frame_log)
        old = self.current
        self.current = dict(owner=g, coins=[], start=self.t, theta=g.theta)
        try:
            out = super()._process_gadget(g)
        finally:
            self.current = old
        for t,gid,kind,bit,par,_ in self.frame_log[n:]:
            if kind == 'rung':
                deps = [x for x in self.gadgets if x.label in g.crit]
                self.check(all(x.label in self.resolved for x in deps),
                           'EARLY_FRAME_COMMIT', gid=gid, dependencies=[x.label for x in deps])
                if all(x.label in self.resolved for x in deps):
                    want = sum(self.resolved[x.label] for x in deps) % 2
                    self.check(par == want, 'FRAME_PARITY', gid=gid, actual=par, wanted=want)
                pubs = [r for r in self.meas_record if r[1] == gid and r[2] == 'rung']
                self.check(bool(pubs) and pubs[-1][0] <= t+TOL and pubs[-1][3] == bit,
                           'EARLY_RUNG_COMMIT', gid=gid)
        return out

    def _schedule_meas(self, end, gad, kind):
        self.check(end > self.t+TOL, 'MEASUREMENT_ZERO_DELAY', gid=gad.gid, kind=kind)
        super()._schedule_meas(end,gad,kind)
        if self.insert_midpoints:
            self._push_time((self.t+end)/2)

    def _publish_measurement(self,end,gid,kind,gad):
        tag = {'open':'open','rung':'rung','fold':'mx'}[kind]
        self.check(near(self.t,end), 'EARLY_MEASUREMENT_PUBLICATION', gid=gid, end=end)
        self.check(any(k[0] == tag and k[1] == gid and near(k[3],end) for k in self.groups),
                   'MEASUREMENT_WITHOUT_OPERATION', gid=gid, kind=kind, end=end)
        self.pub = (gid,kind,end)
        self.pub_calls = 0
        n = len(self.draws)
        try:
            super()._publish_measurement(end,gid,kind,gad)
        finally:
            self.pub = None
        self.check(len(self.draws)-n == (2 if kind == 'rung' else 1),
                   'RAW_OUTCOME_COUNT', gid=gid, kind=kind)

    def step(self):
        done = super().step()
        self.check(self.t >= self.last_clock-TOL, 'CLOCK_REVERSED', old=self.last_clock)
        self.last_clock = self.t
        for end,gid,_,kind,gad in self.meas_queue:
            self.check(end > self.t+TOL, 'OVERDUE_MEASUREMENT', gid=gid, kind=kind, end=end)
            if kind == 'fold':
                self.check(gad.label not in self.resolved, 'EARLY_LABEL', gid=gid)
                self.check(gad.host in self.active_hosts, 'EARLY_HOST_RELEASE', gid=gid)
            elif kind == 'rung':
                self.check(gad.bit is None, 'EARLY_RUNG_BIT', gid=gid)
        if self.host_cap is not None:
            self.check(len(self.active_hosts) <= self.host_cap, 'HOST_CAP')
        return done


def path_check(e, group, start, end):
    pts = group['tiles']
    e.check(len(pts) >= 2 and len(set(pts)) == len(pts), 'PATH_PARTICIPANTS', group=group)
    if not pts or start not in pts or end not in pts:
        e.check(False, 'PATH_ENDPOINT', group=group)
        return None
    ordered = ([pts[0]] + pts[2:] + [pts[1]]) if group['tag']=='open' else pts
    e.check(ordered[0] == start and ordered[-1] == end and all(adj(a,b) for a,b in zip(ordered,ordered[1:])),
            'ROUTE_ORDER',group=group)
    graph = {p:[] for p in pts}
    for a,b in zip(ordered,ordered[1:]):
        if adj(a,b):graph[a].append(b);graph[b].append(a)
    seen = {start}; todo = [start]
    while todo:
        for q in graph[todo.pop()]:
            if q not in seen: seen.add(q); todo.append(q)
    e.check(len(seen) == len(pts), 'DISCONNECTED_ROUTE', group=group)
    e.check(all(len(ns) == (1 if p in (start,end) else 2) for p,ns in graph.items()),
            'ROUTE_NOT_SIMPLE_PATH', group=group)
    for p in pts:
        if p not in (start,end):
            e.check(e.tiles[p].kind == 'anc', 'ROUTE_THROUGH_DATA', group=group, tile=p)
    return graph


def audit(e, spec):
    gates = spec['gates']
    by = collections.defaultdict(list)
    for g in e.groups.values(): by[g['gid']].append(g)
    gids = {g.gid:g for g in e.gadgets}
    intervals = collections.defaultdict(list)
    for group in e.groups.values():
        tag,gid,s,end = group['tag'],group['gid'],group['start'],group['end']
        tiles = group['tiles']; dur=end-s
        for p in tiles: intervals[p].append((s,end,tag,gid))
        e.check(end <= e.t+TOL, 'END_BEFORE_OPERATION', group=group)
        if tag in ('open','mx','rotate','cnot','tail'):
            wanted = dict(open=1,mx=1,rotate=3,cnot=2,tail=2)[tag]
            e.check(near(dur,wanted), 'OPERATION_DURATION', group=group)
        if tag == 'open':
            gad = gids.get(gid)
            if gad is None: e.check(False,'OPEN_WITHOUT_GADGET',gid=gid);continue
            dq=e.data[gad.src.qubit];h=coord(gad.host)
            graph=path_check(e,group,coord(dq),h)
            e.check(gad.host in e.slot_tiles,'NON_SLOT_HOST',gid=gid)
            if graph and len(graph[coord(dq)]) == len(graph[h]) == 1:
                dn=graph[coord(dq)][0];hn=graph[h][0]
                e.check((dn[1] == dq.col) == group['orientation'][gad.src.qubit],
                        'OPEN_WRONG_DATA_BOUNDARY',group=group)
                e.check((hn[1] == h[1]) == gad.z_vertical,'OPEN_WRONG_HOST_BOUNDARY',group=group)
        elif tag == 'cnot':
            src=gates[gid];c=e.data[src[1]];t=e.data[src[2]]
            graph=path_check(e,group,coord(c),coord(t))
            if graph and len(graph[coord(c)]) == len(graph[coord(t)]) == 1:
                cn=graph[coord(c)][0];tn=graph[coord(t)][0]
                e.check((cn[1] == c.col) == group['orientation'][src[1]],'CX_CONTROL_BOUNDARY',group=group)
                e.check((tn[1] == t.col) != group['orientation'][src[2]],'CX_TARGET_BOUNDARY',group=group)
        elif tag in ('rotate','tail'):
            e.check(len(tiles) == 2 and adj(*tiles),'WORKSPACE_GEOMETRY',group=group)
        elif tag == 'mx':
            e.check(gid in gids and tiles == [coord(gids[gid].host)],'FOLD_PARTICIPANTS',group=group)
        elif tag in ('inject','rung'):
            a=group['anchor']; r=group.get('resource')
            e.check(a in tiles and r in tiles and a != r, 'INJECTION_PARTICIPANTS',group=group)
            if a not in tiles or r not in tiles:continue
            magic = tag == 'rung' or (group['name'] != 'Hadamard' and not cliff(group['theta']))
            zv=group['z_vertical'] if tag == 'rung' else group['orientation'][gates[gid][1]]
            others=[p for p in tiles if p not in (a,r)]
            if not others:
                e.check(adj(a,r),'NONADJACENT_RESOURCE',group=group)
                if magic:e.check((r[1] == a[1]) == zv,'ZZ_WRONG_BOUNDARY',group=group)
                e.check(near(dur,1 if magic else 2),'INJECTION_DURATION',group=group)
            else:
                e.check(len(others) == 1 and near(dur,2),'L_PARTICIPANTS',group=group)
                c=others[0]
                e.check(adj(a,c) and adj(c,r),'L_DISCONNECTED',group=group)
                e.check((c[1] == a[1]) != zv,'L_WRONG_BOUNDARY',group=group)
            e.check(group.get('prepared_at',math.inf) <= s+TOL,'UNPREPARED_INJECTION',group=group)
    for p,ivs in intervals.items():
        ivs.sort()
        for x,y in zip(ivs,ivs[1:]):e.check(x[1] <= y[0]+TOL,'FINAL_OVERLAP',tile=p,left=x,right=y)
    done={}
    for gid,src in enumerate(gates):
        gs=by[gid]
        opens=[g for g in gs if g['tag']=='open']
        inj=[g for g in gs if g['tag']=='inject']
        cx=[g for g in gs if g['tag']=='cnot']
        if src[0]=='cx':
            e.check(len(cx)==1,'CX_EXECUTION_COUNT',gid=gid,count=len(cx))
            use=cx
        elif opens:
            e.check(len(opens)==1,'OPEN_EXECUTION_COUNT',gid=gid,count=len(opens))
            e.check(not any(g['start'] >= opens[0]['start']-TOL for g in inj),
                    'STANDARD_AFTER_RELOCATION',gid=gid)
            use=opens
        else:
            e.check(bool(inj),'MISSING_EXECUTION',gid=gid)
            use=inj
        if use:done[gid]=(min(g['start'] for g in use),max(g['end'] for g in use))
    last={}
    for gid,src in enumerate(gates):
        qs=src[1:3] if src[0]=='cx' else (src[1],)
        for q in qs:
            if q in last and gid in done and last[q] in done:
                e.check(done[gid][0] >= done[last[q]][1]-TOL,'WIRE_DEPENDENCY',gid=gid,predecessor=last[q])
            last[q]=gid
    for tile in e.tiles.values():
        e.check(not tile.queue,'FINAL_CLAIM',tile=coord(tile),owners=[getattr(o,'gid',None) for o,a in tile.queue])
        e.check(tile.busy_until() <= e.t+TOL,'FINAL_BUSY',tile=coord(tile))
    e.check(not e.meas_queue and not e.active_hosts,'FINAL_PENDING')
    for p,tok in e.tokens.items():e.check(tok['used'] or tok['cancelled'],'FINAL_RESOURCE',tile=p,token=tok)
    pub={}
    for gad in e.gadgets:
        records=[r for r in e.meas_record if r[1]==gad.gid]
        kinds=[r[2] for r in records]
        e.check(len(kinds)>=3 and kinds[0]=='m0' and kinds[-1]=='fold' and all(k=='rung' for k in kinds[1:-1]),
                'MEASUREMENT_SEQUENCE',gid=gad.gid,records=records)
        if not records or records[-1][2]!='fold':continue
        x=0
        for r in records[1:-1]: x ^= r[4]
        e.check(records[-1][4] == records[-1][3]^x,'FOLD_XOR',gid=gad.gid)
        e.check(e.resolved.get(gad.label) == records[-1][4],'RESOLVED_LABEL',gid=gad.gid)
        pub[gad.label]=records[-1][0]
        commits=[r for r in e.frame_log if r[1]==gad.gid and r[2]=='rung']
        e.check(len(commits)==len(records)-2,'COMMIT_COUNT',gid=gad.gid)
        for com,r in zip(commits,records[1:-1]):
            e.check(com[0]>=r[0]-TOL and com[3]==r[3],'COMMIT_RAW_BIT',gid=gad.gid)
        e.check(gad.phase=='done','INCOMPLETE_GADGET',gid=gad.gid)
    for gad in e.gadgets:
        for com in (r for r in e.frame_log if r[1]==gad.gid and r[2]=='rung'):
            for lab in gad.crit:
                if lab in pub:e.check(pub[lab]<=com[0]+TOL,'CROSS_GADGET_CAUSALITY',gid=gad.gid,label=lab)
    for call in e.calls:
        if call['tag']=='inject' and call['name']!='Hadamard' and not cliff(call['theta']):
            e.check(len(call['coins'])==1,'MISSING_INJECTION_OUTCOME',call=call)
    if e.parallel and e.host_strategy=='hybrid':
        expected={}
        successors={i:set() for i in range(len(gates))};last={}
        for i,g in enumerate(gates):
            for q in (g[1:3] if g[0]=='cx' else (g[1],)):
                if q in last:successors[last[q]].add(i)
                last[q]=i
        for i in reversed(range(len(gates))):
            g=gates[i];w=4 if g[0]=='rz' and not cliff(g[2]) else 2
            expected[i]=w+max((expected[j] for j in successors[i]),default=0)
        e.check(e.cohei==expected,'COHEIGHT',actual=e.cohei,expected=expected)


def apply(st, matrix, axis):
    return np.moveaxis(np.tensordot(matrix,st,axes=(1,axis)),0,axis)


def rz(theta):
    return np.diag(np.exp(np.array([-1j,1j])*theta/2))


def cx(st,c,t):
    st=st.copy();sl=[slice(None)]*st.ndim;sl[c]=1
    sub=st[tuple(sl)]
    st[tuple(sl)]=np.flip(sub,axis=t-(t>c))
    return st


def replay(e,spec):
    gates=spec['gates'];n=spec['nq']
    if not spec.get('replay',False):return 'not_requested'
    if n>4 or len(e.gadgets)>8:return 'size_limit'
    if any(g['tag']=='tail' for g in e.groups.values()):return 'tail_operator_not_recorded'
    calls={(c['gid'],c['time']):c for c in e.calls if c['tag']=='inject'}
    for c in calls.values():
        if c['name']!='Hadamard' and not cliff(c['theta']) and len(c['coins'])!=1:
            return 'missing_raw_standard_outcome'
    dim=2**n; st=np.eye(dim,dtype=complex).reshape([2]*n+[dim]);ideal=st.copy()
    H=np.array([[1,1],[1,-1]])/math.sqrt(2);X=np.array([[0,1],[1,0]]);Z=np.diag([1,-1])
    for g in gates:
        if g[0]=='cx':ideal=cx(ideal,g[1],g[2])
        else:ideal=apply(ideal,H if g[0]=='h' else rz(g[2]),g[1])
    hosts={};records=collections.defaultdict(list)
    for r in e.meas_record:records[(r[1],r[2])].append(r)
    rindex=collections.Counter();gadgets={g.gid:g for g in e.gadgets}
    groups=sorted(e.groups.values(),key=lambda g:(g['start'],g['gid'],g['tag']))
    for group in groups:
        gid=group['gid'];tag=group['tag'];g=gates[gid]
        if tag=='rotate':continue
        if tag=='cnot':st=cx(st,g[1],g[2])
        elif tag=='inject':
            c=calls[(gid,group['start'])];theta=c['theta']
            matrix=H if c['name']=='Hadamard' else rz(theta*((-1)**c['coins'][0] if c['coins'] else 1))
            st=apply(st,matrix,g[1])
        elif tag=='open':
            m0=records[(gid,'m0')][0][3];h=st.ndim-1;hosts[gid]=h
            st=np.stack([st,st],axis=h)/math.sqrt(2)
            shape=[1]*st.ndim;shape[g[1]]=2
            a=np.arange(2).reshape(shape);shape=[1]*st.ndim;shape[h]=2
            b=np.arange(2).reshape(shape)
            st=st*((a^b)==m0)*math.sqrt(2)
        elif tag=='rung':
            r=records[(gid,'rung')][rindex[gid]];rindex[gid]+=1
            st=apply(st,np.linalg.matrix_power(Z,r[4])@rz(((-1)**r[3])*group['theta']),hosts[gid])
        elif tag=='mx':
            m=records[(gid,'fold')][0][3];h=hosts.pop(gid)
            st=np.tensordot(np.array([1,(-1)**m]),st,axes=(0,h))
            hosts={k:v-(v>h) for k,v in hosts.items()}
    if hosts:return 'unfinished_host'
    xf=[0]*n;zf=[0]*n
    for gid,g in enumerate(gates):
        if g[0]=='h':xf[g[1]],zf[g[1]]=zf[g[1]],xf[g[1]]
        elif g[0]=='cx':xf[g[2]]^=xf[g[1]];zf[g[1]]^=zf[g[2]]
        elif cliff(g[2]):
            if round(g[2]/(math.pi/2))%2:zf[g[1]]^=xf[g[1]]
        if gid in gadgets:zf[g[1]]^=e.resolved[gadgets[gid].label]
    for q in range(n):
        if zf[q]:ideal=apply(ideal,Z,q)
        if xf[q]:ideal=apply(ideal,X,q)
    a=st.reshape(-1);b=ideal.reshape(-1)
    overlap=abs(np.vdot(a,b))/(np.linalg.norm(a)*np.linalg.norm(b))
    e.check(abs(overlap-1)<1e-9,'LOGICAL_OPERATOR_MISMATCH',overlap=float(overlap),xframe=xf,zframe=zf)
    return dict(overlap=float(overlap))


def circuits():
    p=math.pi
    return [
        (1,[]),(1,[('h',0)]),(2,[('h',0),('h',1)]),
        (1,[('rz',0,p/2)]),(1,[('rz',0,-p/2)]),
        (1,[('rz',0,p/4)]),(1,[('rz',0,-p/4)]),
        (4,[('rz',1,.3)]),(4,[('h',1),('rz',1,p/8),('h',1)]),
        (4,[('rz',1,.3),('h',1),('rz',1,.5)]),
        (4,[('rz',1,.3),('rz',1,-.5),('rz',1,.7)]),
        (4,[('rz',1,.3),('h',1),('rz',1,p/4)]),
        (4,[('rz',1,.3),('h',1),('rz',1,p/2),('rz',1,.7)]),
        (4,[('rz',0,.3),('cx',0,1),('h',1),('rz',1,.5)]),
        (4,[('rz',1,.3),('cx',0,1),('h',0),('rz',0,.5)]),
        (4,[('rz',0,.3),('rz',1,.5),('h',0),('h',1),('cx',0,1),('rz',1,.7)]),
        (2,[('cx',0,1),('cx',1,0),('h',0),('cx',0,1)]),
        (4,[('cx',0,3),('cx',1,2),('cx',0,2),('cx',1,3)]),
        (4,[('rz',q,.17+.12*q) for q in range(4)]+[('cx',0,3),('cx',1,2),('h',2),('rz',2,.73)]),
        (4,[('rz',0,.3),('rz',1,.7)]+[('h',1),('rz',1,.9)]*4),
        (4,[('rz',0,.3),('h',0),('rz',0,.7),('h',0),('rz',0,.9)]),
        (4,[('h',0),('cx',0,1),('cx',1,2),('cx',2,3),('rz',3,.3),('cx',0,3)]),
        (4,[('rz',0,p/2-5e-7),('h',0),('rz',0,5e-7)]),
        (4,[('rz',0,-p/2-5e-7),('h',0),('rz',0,p/2+5e-7)]),
    ]


def cases(extended=False):
    for ci,(n,gates) in enumerate(circuits()):
        for mode,extra,cap,d,profile,seed in itertools.product(
                ('base','dedicated','hybrid'),(0,1),(None,1),(3,13),('factory','fractional'),(0,7)):
            yield dict(family='A',nq=n,gates=gates,mode=mode,extra=extra,cap=cap,d=d,
                       profile=profile,seed=seed,replay=n<=4,midpoints=bool(seed))
    for mode in ('dedicated','hybrid'):
        for failed in range(4):
            for m0,m,xs in itertools.product((0,1),(0,1),itertools.product((0,1),repeat=failed+1)):
                bits=[m0]
                for i,x in enumerate(xs):bits.extend([m0^(i<failed),x])
                bits.append(m)
                yield dict(family='B',nq=4,gates=[('rz',1,.173)],mode=mode,extra=1,cap=None,d=13,
                    profile='fractional',seed=0,script=bits,replay=True,midpoints=True,
                    expected_rungs=failed+1,expected_label=m^(sum(xs)%2))
        for theta in (math.pi/4,-math.pi/4,math.pi/8,-math.pi/8,math.pi/16):
            length=round(math.log2((math.pi/2)/abs(theta)))
            for m0,m,x in itertools.product((0,1),repeat=3):
                bits=[m0]+[v for _ in range(length) for v in (1^m0,x)]+[m]
                yield dict(family='C',nq=4,gates=[('rz',1,theta)],mode=mode,extra=1,cap=None,d=3,
                    profile='staggered',seed=0,script=bits,replay=True,midpoints=True,
                    expected_rungs=length,expected_label=m^((length*x)%2),expected_tail=1)
    for ci in range(24 if not extended else 96):
        rng=random.Random(9321+ci)
        n=(2,3,4,6,8)[ci%5];gates=[]
        for _ in range(8+ci%13):
            kind=rng.choice(('h','rz','rz','cx'));q=rng.randrange(n)
            if kind=='cx':
                t=rng.choice([x for x in range(n) if x!=q]);gates.append((kind,q,t))
            elif kind=='h':gates.append((kind,q))
            else:gates.append((kind,q,rng.choice((.173,-.39,math.pi/8,math.pi/4,.71))))
        for mode,cap,profile in itertools.product(('base','dedicated','hybrid'),(None,0,1),('factory','staggered')):
            yield dict(family='D',nq=n,gates=gates,mode=mode,extra=(ci%3)*2,cap=cap,d=(3,13)[ci%2],
                       profile=profile,seed=ci,replay=n<=4,midpoints=ci%2==0)
    for n,mode,profile,seed in itertools.product((4,8,12),('base','dedicated','hybrid'),('long','factory'),(0,1)):
        gates=[]
        for layer in range(3):
            gates += [('rz',q,.193+.017*q) for q in range(n)]
            gates += [('cx',q,(q+1)%n) for q in range(n)]
            gates += [('h',q) for q in range(n)]
        yield dict(family='E',nq=n,gates=gates,mode=mode,extra=n//2,cap=None,d=13,
                   profile=profile,seed=seed,replay=False,midpoints=True)
    for mode,seed in itertools.product(('base','dedicated','hybrid'),range(8)):
        yield dict(family='F',nq=4,gates=[('rz',1,.173),('h',1),('rz',1,.391)],mode=mode,
            extra=2,cap=0,d=13,profile='factory',seed=seed,replay=True,midpoints=False,parity=True)

    for bits,fa,fb in itertools.product(itertools.product((0,1),repeat=6),(0,2),(0,1)):
        ma,xa,la,mb,xb,lb=bits
        yield dict(family='G',nq=4,gates=[('rz',1,.173),('h',1),('rz',1,.391)],
            mode='hybrid',extra=4,cap=None,d=13,profile='fractional',seed=0,replay=True,midpoints=True,
            plans={0:dict(m0=ma,x=xa,label=la,parity=0,failures=fa),
                   2:dict(m0=mb,x=xb,label=lb,parity=la,failures=fb)})


def create(spec):
    e=Checked(spec['nq'],spec['gates'],d=spec['d'],seed=spec['seed'],parallel=spec['mode']!='base',
              host_strategy=spec['mode'] if spec['mode']!='base' else 'hybrid',
              extra_slots=spec['extra'],host_cap=spec['cap'],record_events=True)
    e.insert_midpoints=spec.get('midpoints',False)
    e.script=spec.get('script')
    e.plans=spec.get('plans',{})
    profile=spec['profile']
    if profile=='fractional':e._prep_sample=lambda:6/spec['d'];e._prep_expected=lambda:6/spec['d']
    elif profile=='staggered':
        pattern=itertools.cycle((6,18,10,30,6,8,22))
        e._prep_sample=lambda:next(pattern)/spec['d'];e._prep_expected=lambda:14/spec['d']
    elif profile=='long':e._prep_sample=lambda:217.0;e._prep_expected=lambda:217.0
    return e


def run_case(spec, max_steps=100000):
    e=create(spec);exc=None;logical=None
    try:
        e.run(max_steps=max_steps,max_cycles=20000)
        audit(e,spec)
        logical=replay(e,spec)
        if 'expected_rungs' in spec:
            e.check(len(e.gadgets)==1,'EXPECTED_HOST_COUNT',actual=len(e.gadgets))
            e.check(sum(r[2]=='rung' for r in e.meas_record)==spec['expected_rungs'],
                    'SCRIPT_RUNG_COUNT',actual=e.meas_record)
            if e.gadgets:
                e.check(e.resolved.get(e.gadgets[0].label)==spec['expected_label'],'SCRIPT_LABEL')
            e.check(e.script_pos==len(e.script),'UNUSED_SCRIPT_BITS',consumed=e.script_pos,total=len(e.script))
            e.check(sum(g['tag']=='tail' for g in e.groups.values())==spec.get('expected_tail',0),'TAIL_COUNT')
        if spec.get('plans'):
            for gid,plan in spec['plans'].items():
                gad=next((g for g in e.gadgets if g.gid==gid),None)
                e.check(gad is not None,'PLANNED_RELOCATION_MISSING',gid=gid)
                if gad is not None:
                    e.check(e.resolved.get(gad.label)==plan['label'],'PLANNED_LABEL',gid=gid)
                    count=sum(r[1]==gid and r[2]=='rung' for r in e.meas_record)
                    e.check(count==1+plan['failures'],'PLANNED_RUNG_COUNT',gid=gid,count=count)
        if spec.get('parity'):
            ref=dict(spec,mode='base',cap=0,parity=False)
            b=create(ref);b.run(max_steps=max_steps,max_cycles=20000)
            e.check(e.events==b.events and near(e.t,b.t),'CAP_ZERO_PARITY')
    except Exception:
        exc=traceback.format_exc()
    return dict(status='error' if exc else ('fail' if e.issues else 'pass'),
                issues=e.issues,exception=exc,cycles=e.t,logical_replay=logical,
                measurements=serial(e.meas_record),frame_log=serial(e.frame_log),
                events=serial(e.events),groups=serial(list(e.groups.values())),
                calls=serial(e.calls),stats=serial(e.stats),resolved=serial(e.resolved),
                gadgets=[dict(gid=g.gid,host=coord(g.host),theta=g.theta,rung=g.rung,phase=g.phase,
                              m0=g.m0,label=g.label,crit=list(g.crit),z_vertical=g.z_vertical) for g in e.gadgets])


def fixture(index):
    e=Checked(4,[('rz',1,.173)],parallel=True,extra_slots=1,record_events=True)
    e._prep_sample=lambda:2.0;e._prep_expected=lambda:2.0
    if index<4:
        e.run();spec=dict(nq=4,gates=[('rz',1,.173)],replay=True)
        audit(e,spec);e.check(not e.issues,'NEGATIVE_CONTROL_BASELINE',issues=list(e.issues))
        baseline=list(e.issues)
        if index==0:
            group=next(g for g in e.groups.values() if g['tag']=='rung')
            group['tiles'][group['tiles'].index(group['resource'])]=(99,99)
            code='INJECTION_PARTICIPANTS'
        elif index==1:
            group=next(g for g in e.groups.values() if g['tag']=='open');group['end']+=.25
            code='OPERATION_DURATION'
        elif index==2:
            label=e.gadgets[0].label;e.resolved[label]^=1;code='RESOLVED_LABEL'
        else:
            e.meas_record[-1]=(e.meas_record[-1][0],*e.meas_record[-1][1:4],1^e.meas_record[-1][4]);code='FOLD_XOR'
        audit(e,spec)
        caught=any(x['code']==code for x in e.issues)
        return dict(status='pass' if caught and not baseline else 'fail',issues=[] if caught and not baseline else e.issues,
                    caught=code if caught else None)
    if index in (4,5):
        e=Checked(6,[('rz',1,.173)],parallel=True,extra_slots=1,record_events=True)
        host,zv=next((h,z) for h in sorted(e.slot_tiles,key=coord) for z in (False,True) if sum(c is None for a,c in e._host_candidates(h,z))>=2)
        src=e.gates[0];gad=mod.HostGadget(0,src,host,.173,0,frozenset(),'general')
        host.push(gad);e.active_hosts.add(host);e.gadgets.append(gad)
        gad.phase='ladder';gad.m0=0
        candidates=e._host_candidates(host,zv)
        direct=[(a,c) for a,c in candidates if c is None]
        if len(direct)<2:raise AssertionError('fixture requires two Z-side candidates')
        gad.z_vertical=zv
        e.t=1
        for i,(a,c) in enumerate(direct[:2]):
            a.push(gad);e._busy(a,1,2+i,'prep',-1);gad.preparing.append((a,None))
        e.t=4 if index==4 else 2
        e.current=dict(owner=gad,coins=[],start=e.t,theta=gad.theta)
        e._inject_rung(gad)
        group=next(g for g in e.groups.values() if g['tag']=='rung')
        e.check(group['resource']==coord(direct[0][0]),'FIRST_FINISHER_POLICY',actual=group['resource'],expected=coord(direct[0][0]))
    elif index==6:
        for zv in (False,True):
            h=sorted(e.slot_tiles,key=coord)[0]
            candidates=e._host_candidates(h,zv)
            for a,c in candidates:
                e.check(a is not h and a not in e.slot_tiles,'CANDIDATE_HOST_OR_SLOT')
                if c is None:e.check(adj(coord(a),coord(h)) and ((a.col==h.col)==zv),'CANDIDATE_Z_AXIS')
                else:e.check(adj(coord(c),coord(h)) and adj(coord(c),coord(a)) and ((c.col==h.col)!=zv),'CANDIDATE_L_AXIS')
    elif index==7:
        e._compute_mst(0);tree=e.msts[100]
        e.check(all(adj(a,b) for a,b in tree),'MST_NONLOCAL')
        h=sorted(e.slot_tiles,key=coord)[0]
        e.check(any(coord(h) in edge for edge in tree),'IDLE_SLOT_NOT_ROUTABLE')
        e.active_hosts.add(h);e._compute_mst(1)
        e.check(not any(coord(h) in edge for edge in e.msts[101]),'ACTIVE_HOST_IN_MST')
    elif index in (8,9,10):
        e=Checked(2,[('cx',0,1)],parallel=False,record_events=True)
        g=e.gates[0];q=e.data[0];a=next(t for t in e.tiles.values() if t.kind=='anc' and adj(coord(t),coord(q)))
        a.push(g);orientation=q.rotated
        if index==8:q.set_busy(0,3)
        if index==9:a.set_busy(0,3)
        if index==10:a.queue.insert(0,(object(),None))
        ret=e._rotate(q,a,g)
        e.check(ret==0 and not e.events and q.rotated==orientation,'ROTATION_GUARD')
    elif index==11:
        a=next(t for t in e.tiles.values() if t.kind=='anc' and t not in e.slot_tiles);g=e.gates[0];other=object()
        corner=next(t for t in e.tiles.values() if t.kind=='anc' and t is not a)
        a.push(g);e._busy(a,0,10,'prep',-1);g.preparing.append((a,corner));corner.push(other);corner.push(g,a)
        corner.set_busy(0,20);before=list(corner.busy);e.t=4
        e._clear_preparing(g,g.preparing)
        e.check(corner.busy==before and corner.top() is other,'CORNER_DISCARD_DAMAGE')
    elif index==12:
        e=Checked(4,[('rz',0,.3),('rz',1,.5)]+[('h',1),('rz',1,.7)]*3,
                  parallel=True,host_strategy='hybrid',extra_slots=1,record_events=True)
        e.step()
        opened={g.gid for g in e.gadgets}
        e.check(1 in opened and 0 not in opened,'PRIORITY_AT_ARRIVAL',opened=list(opened))
    elif index==13:
        e=Checked(4,[('rz',0,.3),('rz',1,.5),('h',1),('rz',1,.7),('h',1),('rz',1,.9)],
                  parallel=True,host_strategy='hybrid',extra_slots=1,host_cap=1,record_events=True)
        e.step()
        e.check(not e.gadgets or e.gadgets[0].gid==1,'CAP_SCARCITY_PRIORITY',opened=[g.gid for g in e.gadgets])
    elif index==14:
        for t in (6/13,10/13,12/13,1.0+6/13):e._push_time(t)
        e.check(all(t in e._in_heap for t in (6/13,10/13,12/13,1.0+6/13)),'FRACTIONAL_WAKEUP')
    elif index==15:
        e=Checked(4,[('rz',1,.3),('h',1),('rz',1,.5)],parallel=True,extra_slots=1,record_events=True)
        e._prep_sample=lambda:2.0;e._prep_expected=lambda:2.0
        orig=e._crit_known
        def known(g):
            k,eff=orig(g)
            return (False,eff) if g.crit and e.t<350 else (k,eff)
        e._crit_known=known
        e.run(max_steps=100000,max_cycles=20000)
        e.check(e.stats.get('spec_releases',0)>0,'STALL_RELEASE_NOT_EXERCISED')
        audit(e,dict(nq=4,gates=[('rz',1,.3),('h',1),('rz',1,.5)]))
    elif index==16:
        e=Checked(4,[('cx',0,3)],parallel=True,extra_slots=0,record_events=True)
        e.msts={0:set()}
        got=e._connect(e.gates[0],e.data[0],e.data[3])
        e.check(got is None and e.stats.get('route_defer',0)>0,'ROUTE_DEFERRAL')
    elif index==17:
        e=Checked(2,[('cx',0,1)],parallel=True,extra_slots=0,record_events=True)
        g=e.gates[0];got=e._connect(g,e.data[0],e.data[1]);key=tuple(sorted((coord(e.data[0]),coord(e.data[1]))))
        if got is None:raise AssertionError('fixture route missing')
        e._release_path(g,key)
        e.check(key not in e.paths and all(t.top() is not g for t in got[1][1:-1]),'REROUTE_CLAIM_RELEASE')
    elif index==18:
        try:mod.Engine(1,[],host_strategy='unsupported')
        except ValueError:pass
        else:e.check(False,'INVALID_STRATEGY_ACCEPTED')
    elif index==19:
        t=mod.Tile(0,0,'anc');t.set_busy(4,8);t.set_free_after(2)
        e.check(t.busy==[(0.0,0.0)],'FUTURE_INTERVAL_TRUNCATION')
        t.set_busy(2,8);t.set_free_after(5)
        e.check(t.busy[-1]==(2,5) and t.total_busy(3,9)==2,'BUSY_INTEGRAL')
    elif index==20:
        g=e.gates[0];e._process_prep(e.data[1],g,g.theta,True,10,g.preparing)
        e.check(not g.preparing and 10 in e._in_heap,'PREP_BEFORE_INFORMATION')
    elif index==21:
        e.force_coins([0,1]);e.check([e._coin(),e._coin()]==[0,1],'COIN_OVERRIDE')
        try:e._coin()
        except StopIteration:pass
        else:e.check(False,'COIN_OVERRIDE_EXHAUSTION')
    elif index==22:
        h=sorted(e.slot_tiles,key=coord)[0];g=mod.HostGadget(0,e.gates[0],h,math.pi/2,0,frozenset(),'general')
        h.push(g);e.gadgets.append(g);e.active_hosts.add(h);g.phase='tail'
        for t in e.tiles.values():
            if t.kind=='anc' and adj(coord(t),coord(h)):t.push(object());t.set_busy(0,10)
        e._process_gadget(g)
        e.check(g.phase=='tail' and not e.events and e.stats['stall_steps']==1,'TAIL_WORKSPACE_WAIT')
    elif index==23:
        e=Checked(1,[('rz',0,.3)],record_events=True)
        try:e.run(max_steps=0)
        except RuntimeError:pass
        else:e.check(False,'STEP_BUDGET')
    elif index==24:
        e=Checked(1,[('rz',0,.3)],record_events=True)
        e._prep_sample=lambda:10.0;e._prep_expected=lambda:10.0
        try:e.run(max_cycles=1)
        except RuntimeError:pass
        else:e.check(False,'TIME_BUDGET')
    elif index==25:
        e=Checked(1,[('h',0)],record_events=True)
        e._heap.clear();e._in_heap.clear()
        try:e.step()
        except RuntimeError:pass
        else:e.check(False,'EVENT_STARVATION')
    elif index==26:
        a,t=mod.simulate(2,[('h',0),('cx',0,1)],seed=4,parallel=False,record_events=True)
        b=mod.Engine(2,[('h',0),('cx',0,1)],seed=4,parallel=False,record_events=False);u=b.run()
        e.check(near(t,u) and b.events is None,'RECORDING_CHANGES_SCHEDULE')
    elif index==27:
        e=Checked(4,[('rz',0,.3)],parallel=True,extra_slots=1,record_events=True)
        for t in e.slot_tiles:t.set_busy(0,10)
        e.step()
        e.check(not e.gadgets,'BUSY_SLOT_HOSTED')
    elif index==28:
        e=Checked(4,[('rz',1,.3)],parallel=True,extra_slots=1,record_events=True)
        e._prep_sample=lambda:2.0;e._prep_expected=lambda:2.0
        e.step();g=e.gadgets[0]
        g.phase='ladder';g.m0=0;g.bit=0;g.stall_steps=1999
        e._crit_known=lambda gad:(False,{999})
        e.t=2;e._process_gadget(g)
        e.check(e.stats['starved_flags']==1,'STALL_DIAGNOSTIC')
    elif index in (29,30,31):
        e=Checked(4,[('rz',1,.173)],parallel=True,extra_slots=1,record_events=True)
        e._prep_sample=lambda:2.0;e._prep_expected=lambda:2.0
        schedule=e._schedule_meas
        if index in (29,30):
            kind='fold' if index==29 else 'rung'
            def altered(end,gad,k):return schedule(e.t if k==kind else end,gad,k)
            e._schedule_meas=altered
            code='MEASUREMENT_ZERO_DELAY'
        else:
            def altered(end,gad,k):
                schedule(end,gad,k)
                if k=='rung':gad.bit=0;e._push_time(e.t+.25)
            e._schedule_meas=altered
            code='EARLY_RUNG_BIT'
        for _ in range(200):
            if e.step() or any(x['code']==code for x in e.issues):break
        caught=any(x['code']==code for x in e.issues)
        return dict(status='pass' if caught else 'fail',issues=[] if caught else [dict(code='UNDETECTED_MUTATION')],caught=code if caught else None)
    elif index in (32,33):
        e=Checked(6,[('rz',3,.173)],parallel=True,host_strategy='dedicated',extra_slots=6,record_events=True)
        if index==32:
            h,zv=next((h,z) for h in sorted(e.slot_tiles,key=coord) for z in (False,True)
                      if any(c is None for a,c in e._host_candidates(h,z)) and any(c is not None for a,c in e._host_candidates(h,z)))
            owner=mod.HostGadget(0,e.gates[0],h,.173,0,frozenset(),'general')
            owner.phase='ladder';owner.m0=0;owner.z_vertical=zv
            h.push(owner);e.active_hosts.add(h);e.gadgets.append(owner)
            cands=e._host_candidates(h,zv)
        else:
            owner=e.gates[0];cands=e._single_qubit_candidates(e.data[3],True)
        direct=next((a,c) for a,c in cands if c is None)
        bent=next((a,c) for a,c in cands if c is not None and a is not direct[0] and c is not direct[0])
        for (a,c),end in ((direct,5),(bent,2)):
            a.push(owner);e._busy(a,0,end,'prep',-1);owner.preparing.append((a,c))
            if c is not None:c.push(object());c.push(owner,a);c.set_busy(0,8)
        e.t=5
        if index==32:e._inject_rung(owner)
        else:e._execute_rz(owner)
        e.check(any(g['tag'] in ('inject','rung') and g.get('resource')==coord(direct[0]) for g in e.groups.values()),
                'USABLE_WINNER_SKIPPED')
    return dict(status='fail' if e.issues else 'pass',issues=e.issues,events=serial(e.events))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='pbc_schedule_results.zip')
    parser.add_argument('--only',default='')
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--extended',action='store_true')
    parser.add_argument('--coverage',action='store_true')
    args=parser.parse_args()
    coverage=None
    if args.coverage:
        try:
            import coverage as cv
            coverage=cv.Coverage(branch=True,include=[str(Path(mod.__file__).resolve())],data_file=None)
            coverage.start()
        except ImportError:
            parser.error('--coverage requires the coverage package')
    selected=set(args.only.split(',')) if args.only else None
    summary=dict(engine_sha256=hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest(),
                 python=sys.version,passed=0,failed=0,errors=0,cases=[],issue_counts={},
                 replay_counts={},coverage=None)
    counts=collections.Counter();replays=collections.Counter();t0=time.monotonic()
    output=Path(args.output).resolve();output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        jobs=[('U%03d'%i,None,i) for i in range(34)]
        jobs += [('T%05d'%i,s,None) for i,s in enumerate(cases(args.extended))]
        processed=0
        for cid,spec,unit in jobs:
            if selected and cid not in selected and (spec or {}).get('family','U') not in selected:continue
            if args.limit and processed>=args.limit:break
            try:result=fixture(unit) if unit is not None else run_case(spec)
            except Exception:result=dict(status='error',issues=[],exception=traceback.format_exc())
            result['id']=cid;result['input']=spec if spec else dict(fixture=unit)
            z.writestr('cases/'+cid+'.json',json.dumps(serial(result),separators=(',',':')))
            status=result['status'];summary[dict(pass_='passed',fail='failed',error='errors').get(status,'passed')]+=1
            codes=sorted({i['code'] for i in result.get('issues',[])})
            counts.update(codes)
            replay=result.get('logical_replay');replays['checked' if isinstance(replay,dict) else str(replay)]+=1
            summary['cases'].append(dict(id=cid,status=status,codes=codes))
            processed+=1
            if processed%100==0:print('%d cases: %d pass, %d fail, %d error'%(processed,summary['passed'],summary['failed'],summary['errors']),flush=True)
        if coverage:
            coverage.stop()
            tmp=output.with_suffix('.coverage.json')
            coverage.json_report(outfile=str(tmp))
            data=json.loads(tmp.read_text());tmp.unlink()
            z.writestr('coverage.json',json.dumps(data))
            summary['coverage']=data['totals']
        summary['seconds']=time.monotonic()-t0
        summary['issue_counts']=dict(counts);summary['replay_counts']=dict(replays)
        z.writestr('summary.json',json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k not in ('cases','python')},indent=2))
    print(str(output))
    return int(summary['failed']+summary['errors']>0)


if __name__=='__main__':
    sys.exit(main())
