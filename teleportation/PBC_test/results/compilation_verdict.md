config litinski: {'priority': 'critical', 'y_strategy': 'prefetch', 'y_pool': 2, 'y_fac_frac': 0.15, 'anc_policy': 'between', 'route_pad': 3, 'factory_rows': 2, 'factory_sides': ('bottom', 'top', 'left', 'right')}

config puremagic: {'priority': 'program', 'y_strategy': 'factory', 'y_pool': 2, 'y_fac_frac': 0.15, 'anc_policy': 'demand', 'route_pad': 3, 'factory_rows': 2, 'factory_sides': ('bottom', 'top', 'left', 'right')}

| circuit | tasks C | tasks PM | depth C | depth PM | speedup | patches C | patches PM | volume ratio | \|Y> C | \|Y> PM |
|---|---|---|---|---|---|---|---|---|---|---|
| qaoa_10 | 186 | 274 | 255 | 700 | **×2.74** | 165 | 165 | ×2.74 | 104 | 88 |
| qaoa_16 | 390 | 530 | 320 | 1294 | **×4.04** | 225 | 225 | ×4.04 | 228 | 140 |
| qft_10 | 199 | 226 | 310 | 669 | **×2.16** | 165 | 165 | ×2.16 | 90 | 27 |
| qft_16 | 511 | 556 | 622 | 1493 | **×2.40** | 225 | 225 | ×2.40 | 240 | 45 |
| hhl_7 | 155 | 217 | 353 | 632 | **×1.79** | 121 | 121 | ×1.79 | 76 | 66 |
| hhl_12 | 509 | 635 | 851 | 1716 | **×2.02** | 165 | 165 | ×2.02 | 255 | 136 |
| vqe_su2_12 | 141 | 146 | 140 | 163 | **×1.17** | 165 | 165 | ×1.17 | 33 | 5 |
| draper_qft_adder_12 | 219 | 258 | 322 | 766 | **×2.38** | 165 | 165 | ×2.38 | 102 | 39 |
| half_adder_15 | 345 | 429 | 499 | 1041 | **×2.09** | 225 | 225 | ×2.09 | 167 | 84 |
| **geometric mean** | | | | | **×2.20** | | | ×2.20 | | |
