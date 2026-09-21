shared layout: {'route_pad': 3, 'factory_rows': 2, 'factory_sides': ('bottom', 'top', 'left', 'right')}

tuned schedulers: {"standard": {"priority": "critical", "y_strategy": "prefetch", "y_pool": 4, "y_fac_frac": 0.15, "anc_policy": "corridor_mid"}, "ancilla": {"priority": "critical", "y_strategy": "factory", "y_pool": 4, "y_fac_frac": 0.1, "anc_policy": "corridor_fac"}}

lambda=0.2, seeds=24

| circuit | n | ops (w2 / rz) | floor std | standard | floor anc | ancilla | speedup | std vs floor | anc vs floor | fused |
|---|---|---|---|---|---|---|---|---|---|---|
| qaoa_10 | 10 | 186 (104/72) | 198 | 254 | 145 | 148 | **×1.71** | +28% | +2% | 70/72 |
| qaoa_16 | 16 | 390 (228/146) | 255 | 318 | 208 | 215 | **×1.48** | +25% | +3% | 146/146 |
| qft_10 | 10 | 199 (90/99) | 233 | 310 | 182 | 186 | **×1.66** | +33% | +2% | 96/99 |
| qft_16 | 16 | 511 (240/255) | 509 | 618 | 434 | 437 | **×1.41** | +21% | +1% | 249/255 |
| hhl_7 | 7 | 155 (76/72) | 261 | 354 | 173 | 176 | **×2.01** | +35% | +1% | 70/72 |
| hhl_12 | 12 | 509 (255/242) | 635 | 848 | 461 | 466 | **×1.82** | +34% | +1% | 199/242 |
| vqe_su2_12 | 12 | 141 (33/96) | 86 | 139 | 52 | 59 | **×2.37** | +62% | +13% | 92/96 |
| draper_qft_adder_12 | 12 | 219 (102/105) | 229 | 322 | 162 | 166 | **×1.94** | +41% | +2% | 104/105 |
| half_adder_15 | 15 | 345 (167/163) | 372 | 501 | 239 | 239 | **×2.09** | +35% | +0% | 160/163 |
| **geometric mean** | | | | | | | **×1.81** | | | |

### lambda sweep (search set)

| lambda | standard | ancilla | speedup |
|---|---|---|---|
| 0.02 | 312 | 176 | ×1.77 |
| 0.05 | 312 | 162 | ×1.92 |
| 0.1 | 311 | 162 | ×1.93 |
| 0.2 | 313 | 161 | ×1.94 |
| 0.5 | 313 | 161 | ×1.94 |
