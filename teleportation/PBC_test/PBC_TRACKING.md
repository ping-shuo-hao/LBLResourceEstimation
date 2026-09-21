# `PBC_tracking.py` — symbolic Pauli-frame tracking for PBC

Compile-time pass that annotates every operation of a Pauli-Based Computation
program with the classical post-processing rules of `nonblocking_rus_pbc_rules.md`.
It is the PBC counterpart of [Gate_tracking.py](../GateModel/Design/Gate_tracking.py), which does
the same job for the gate model.

Nothing here is simulated. The pass answers *"what does each outcome mean, and
what has to be known before it can be interpreted?"* — the scheduler and the
decoder consume the answer.

---

## 1. The question it solves

In the non-blocking Rz gadget, a rotation about Pauli `P_i` is executed by
merging the data with an ancilla, running a repeat-until-success cascade on the
ancilla, and reading the ancilla out. Two things are then true that a naive
simulator gets wrong:

**(a) A rung's success test is not "did the coin come up heads".** It is

```
rung k succeeds  iff  s_k XOR c_i == 0
c_i = b_i XOR static_i XOR parity{ M_j : j in f_i }
```

`s_k` is the rung's own measurement, `b_i` the merge bit — but `c_i` also
depends on `f_i`, the set of *earlier gadgets whose Pauli residue anticommutes
with `P_i`*. Until every one of those has been read out, the gadget cannot tell
success from failure. It must idle, holding its patch.

**(b) The gadget leaves a Pauli behind that is never applied.** After readout,

```
M_i = m_i XOR x_1 XOR ... XOR x_K          (every X readout: ancilla + resources)
F   <- P_i^{M_i} . F
```

`F` is the Pauli frame, `physical = F . ideal`. `M_i` is generally unknown when
later operations execute, so `F` has to be carried *symbolically* as a
GF(2)-linear function of the pending labels.

Neither `f_i` nor `M_i` is available from the circuit alone — both require
propagating residues through every Clifford in between. That propagation is
what this file does.

Concretely it enables three things:

- a **scheduler** can see which gadgets will stall and on what
  (`pbc_sched.simulate(frames=True)` uses exactly this);
- a **decoder** can turn each raw outcome into the logical one;
- **admission control** becomes possible: because `f_i` is known at compile
  time, the scheduler can decline to launch a gadget whose dependencies are
  outstanding, instead of launching it and blocking the routing fabric.

---

## 2. How it works

### State

One dictionary, `residue: label -> Pw`. Entry `j` holds gadget `j`'s Pauli
`P_j`, conjugated forward through every Clifford emitted since gadget `j` ran.
That is the whole state; the frame is `F = prod_j residue[j]^{M_j}`.

`Pw` (from [pbc_compile.py](pbc_compile.py)) is a Pauli word as two
bitmasks plus a phase exponent mod 4:

```
operator = i^e * prod_q X_q^{x_q} Z_q^{z_q}
```

so `Y = i·XZ`. The phase is not decoration — see `static` below.

### The pass

Walk the compiled PBC program in order. Three cases:

| op kind | action |
|---|---|
| `clifford` | `residue[j] <- C · residue[j] · C†` for every pending `j` |
| `rot` | emit a label; `f_i` = residues that anticommute with `P_i`; `residue[i] = P_i` |
| `meas` | `g` = residues that anticommute with `Q`; no new label |

Two details carry all the subtlety:

**Anticommutation** is the symplectic product, `Pw.anticommutes`:

```
popcount(z1 & x2) XOR popcount(x1 & z2)
```

**Direction of conjugation.** The frame moves as `C R C†`, because
`C·(F·ideal) = (C F C†)·(C·ideal)`. The transpiler's `Tableau.prepend` computes
the *other* direction, `C† P C`. The two differ by a sign on `Y`, so they are
kept in separate functions — `conj_forward` here, `Tableau.prepend` there — and
each is checked against brute-force matrices independently. Conflating them was
the source of a real bug (`SX Z SX† = −Y`, not `+Y`).

### Why phases are tracked

`static_i` is the constant term of the criterion. Lattice surgery measures the
**canonical +word**; if the operator compiled to *minus* that word, the observed
bit is flipped:

```
static_i = 0 if P_i equals its canonical Hermitian word, 1 if it is minus it
```

This is not a corner case. In `vqe_su2_12`, `static = 1` on **68 of 96**
gadgets — the very first one, `op=1`, is `P=ZIIIIIIIIIII, static=1, f={M1}`.
Without phase tracking every one of those criteria would be silently wrong, and
the error is invisible to any check that compares states up to global phase.

---

## 3. Input

`annotate(src, omega=1)` and `describe(src, omega=1, limit=None)` accept:

| form | example |
|---|---|
| circuit name under `data/circuits/mqt/Clifford+Rz/` | `annotate("qft_10")` |
| path to a QASM file | `annotate("path/to/c.qasm")` |
| a `GateNode` list | `annotate([GateNode("rz", (0,), 0.31), ...])` |
| an already-compiled program | `annotate(compile_pbc(nodes, omega=1))` |

Gate set: `h s sdg sx sxdg x y z cx cz swap rz(θ) t tdg m_z`. Anything else
raises. A Clifford-angle `rz(kπ/2)` is folded into the tableau as `S^k`
(nothing / `s` / `z` / `sdg`), not blindly as `s`.

`omega` is the PBC weight limit, passed through to `compile_pbc`; it is ignored
if `src` is already a `PbcProgram`. Everything in the Task 2 work uses `ω = 1`.

---

## 4. Output

### Programmatic

`annotate` returns a `TrackResult`:

| field | meaning |
|---|---|
| `n` | logical qubits |
| `anns` | `{op index: RotAnn \| MeasAnn \| CliffAnn}`, one per PBC op |
| `n_labels` | number of gadgets |
| `label_op` | `label -> index of the op that created it` |
| `residue_final` | `label -> residue word at end of program` |
| `dependents` | `label -> [op indices whose criterion/correction waits on it]` |
| `.rot` / `.meas` | the annotations of that kind, in order |
| `.waits()` | summary dict: gadget count, how many have a criterion, max/mean \|f\| |

The three annotation types:

```python
RotAnn(op, pauli, theta, label, static, f, kind='rot')
    # c   = b XOR static XOR parity(f)
    # rung k succeeds iff s_k XOR c == 0
    # M   = m XOR x_1 XOR ... XOR x_K
    # frame gains P^M

MeasAnn(op, pauli, static, g, kind='meas')
    # ideal = raw XOR static XOR parity(g)

CliffAnn(op, name, qubits, updates, kind='clifford')
    # updates: label -> (residue before, residue after)
```

`pauli` is the **canonical** word as a string, e.g. `'IIIIIIIIXI'`; its sign
lives in `static`. `f` and `g` are `frozenset`s of **0-based** label ids.

Real values from `annotate("qft_10")`:

```
rot[3]:  {'op': 6, 'pauli': 'IIIIIIIIXI', 'theta': 1.5646604,
          'label': 3, 'static': 0, 'f': [1, 2], 'kind': 'rot'}
meas[0]: {'op': 198, 'pauli': 'IIIIIIIIIZ', 'static': 0, 'g': [], 'kind': 'meas'}
CliffAnn: op=1  h (9,)  updates={0: ('IIIIIIIIIX', 'IIIIIIIIIZ')}

waits():        {'gadgets': 99, 'with_criterion': 44,
                 'max_criterion_size': 16, 'mean_criterion_size': 3.15}
label_op[1]:    3
residue_final[1]: 'IIIIIIIIXZ'
dependents[1]:  [6, 13, 23, 37, 55, 77, 103, 133, ...]   (10 ops wait on it)
```

So gadget `label=3` (the fourth rotation) rotates about `X` on qubit 8, and
cannot decide any rung until labels 1 and 2 have been read out.

### Human-readable

`describe(src)` prints one block per op. **Note the display convention:** the
report shows `M{label+1}`, so the 0-based `label=1` above prints as `M2`.

```
PBC frame tracking: n=10, 208 ops, 99 gadgets, omega=1
[   0] ROT   P=IIIIIIIIIX  theta=+1.567728   -> gadget M1
           merge     measure P (x) Z_a -> b
           criterion c = b XOR parity{}
           rung k    succeeds iff s_k XOR c == 0
           readout   M1 = m XOR x_1 XOR ... XOR x_K
           residue   P^M1   (never applied)
[   1] CLIF  h q9
           conjugates M1: IIIIIIIIIX->IIIIIIIIIZ
[   2] CLIF  cx q9,q8
[   3] ROT   P=IIIIIIIIZI  theta=-0.785398   -> gadget M2
           merge     measure P (x) Z_a -> b
           criterion c = b XOR parity{}
           rung k    succeeds iff s_k XOR c == 0
...
[ 198] MEAS  P=IIIIIIIIIZ
           ideal = raw XOR parity{}

  final residue M1: IIIIIIIIIZ
  ...
  final residue M99: ZIIIIIIIII

  gadgets 99, with a non-empty criterion 44, criterion size max 16 mean 3.15
```

A `static = 1` op prints its constant explicitly. The first two ops of
`vqe_su2_12` are both such cases:

```
[   0] ROT   P=YIIIIIIIIIII  theta=+3.418042   -> gadget M1
           criterion c = b XOR 1 XOR parity{}
[   1] ROT   P=ZIIIIIIIIIII  theta=+6.759203   -> gadget M2
           criterion c = b XOR 1 XOR parity{M1}
```

```bash
.venv/bin/python -m teleportation.PBC_test.PBC_tracking           # small demo
.venv/bin/python -m teleportation.PBC_test.PBC_tracking qft_10    # real circuit
```

---

## 5. How it is verified

[test_PBC_tracking.py](test_PBC_tracking.py), four levels:

| test | what it checks | result |
|---|---|---|
| A | `Tableau` images vs brute-force matrix `C† P C`, **including sign** | 1800 checks, 0 mismatches |
| B | `conj_forward` vs brute-force `C R C†`, including sign | 400 checks, 0 mismatches |
| C | end-to-end: execute the annotated protocol on a state vector — real merges, real RUS rungs with sampled outcomes, real readouts — and check `physical = F · ideal` after **every** op | 4 (n, ω) settings, 0 invariant breaks |
| D | negative controls: drop `f`, drop `x_k`, drop `g` | each breaks the invariant whenever the dropped rule had anything to say |

C is the test that matters: a wrong `f_i` terminates a cascade on the wrong
rung, a wrong `M_i` puts the wrong Pauli in `F`, and a wrong `g` desynchronises
the two states — all show up as a broken invariant. The negative controls are
scored only over trials where the dropped rule was non-trivial, since dropping
a rule that says nothing cannot break anything.

```bash
.venv/bin/python -m teleportation.PBC_test.test_PBC_tracking      # ~3 min
```

---

## 6. How the scheduler uses it

`pbc_sched.simulate(frames=True, frame_cap=4)` calls `annotate` once, then gates
each rung's decision on `crit_ready(op)` — every label in `f_i` read out, plus
one reaction time. Measured consequences (details in
[SUMMARY.md](SUMMARY.md) §6):

- **Cheap at reaction = 1.** Headline speedup moves ×1.24–1.95 → ×1.20–1.94.
  Criterion sets are large but their labels are old and already resolved.
- **Only the ancilla arm ever stalls** — zero stalls in the standard arm, in
  every circuit, because holding the data patch forces the dependency to
  resolve first.
- **`frame_cap` is not optional.** Without admission control the scheme
  deadlocks at reaction ≥ 8: stalled ancillas take the fabric from the very
  gadget whose label they are waiting on. Caps 1/2/4 were deadlock-free over
  540 configurations; 8, 16 and unlimited were not.
- **The advantage grows with reaction latency**, up to ×5.6 at R = 16.

---

## 7. Known gaps

- `f_i` is computed exactly, but the **speculative path** of the rule sheet §3
  is not implemented: running the cascade under a guessed criterion and
  repairing with one `Rz(±2θ)` on the ancilla would remove the stalls and the
  deadlock entirely.
- Deadlock-freedom at `frame_cap ≤ 4` is **empirical over the tested grid**,
  not proved.
- Measurements are assumed to have no timing effect (their correction is pure
  classical post-processing), per rule sheet §5.
