# PBC tracking comparison cases

These six deterministic cases isolate the frame tracker's main rules. Inputs
are in [`cases.py`](cases.py), immediately followed by the complete expected
structured answers. All label ids in those answers are 0-based; the readable
report uses `M1`, `M2`, and so on.

| case | essential expected answer |
|---|---|
| `commuting` | both rotation criteria and the measurement dependency are empty |
| `anticommuting` | second rotation has `f=[0]`; final X measurement has `g=[1]` |
| `sx_direction` | `SX` moves residue `Z` to canonical `Y`; next rotation has `f=[0]`; final measurement has `g=[0,1]` |
| `static_signs` | the two rotations and measurement all have `static=1` |
| `cx_spread` | `CX(0,1)` moves `XI -> XX`; the `IZ` rotation has `f=[0]` |
| `mixed_three_qubit` | 13 mixed operations produce five gadgets; criteria are `[]`, `[]`, `[0]`, `[2]`, `[1,2]`; signed final measurement has `g=[0,2]` |

There is also a separate phase-sensitive check for the information hidden by
canonical word rendering:

```text
SX Z SX† = -Y = i^3 XZ
expected Pw: z=1, x=1, e=3; canonical word=Y; sign/static bit=1
```

Run the comparison from the repository root:

```bash
.venv/bin/python -m teleportation.PBC_test.tracking_cases.run_cases
```

Each case prints the live `describe()` block, the expected structured answer,
and `PASS` or `FAIL`. For a quiet regression run:

```bash
.venv/bin/python -m unittest teleportation.PBC_test.tracking_cases.test_cases
```
