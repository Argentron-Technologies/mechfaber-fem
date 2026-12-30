# Validation benchmarks

Engine: `mechfaber-fem 0.28.0`. Made by `validation/run.py`; every figure below is from that run.

Each case is solved at three element sizes. The error is against the published or closed-form target;
a case passes when its finest mesh is within the acceptance threshold. Units: mm, N, MPa.

| Case | Quantity | Target | Coarse | Medium | Fine | Fine error | Accept | Result |
|---|---|---|---|---|---|---|---|---|
| LE1 elliptic membrane | sigma_yy at D (MPa) | 92.7 | 91.87 (-0.9%) | 91.89 (-0.9%) | 91.78 (-1.0%) | -0.99% | 2.0% | pass |
| LE10 thick plate | sigma_yy at D (MPa) | -5.38 | -5.651 (-5.0%) | -5.449 (-1.3%) | -5.403 (-0.4%) | -0.42% | 2.0% | pass |
| Plate with a hole, Kt | sigma_yy at the rim (MPa) | 313.3 | 314.7 (+0.5%) | 314.5 (+0.4%) | 314.3 (+0.3%) | +0.33% | 3.0% | pass |
| Notched flat bar, Kt | sigma_yy at the notch root (MPa) | 301.8 | 303 (+0.4%) | 302.7 (+0.3%) | 302.6 (+0.3%) | +0.27% | 3.0% | pass |
| Thick cylinder under pressure | hoop stress at the bore (MPa) | 166.7 | 166.7 (+0.0%) | 166.7 (+0.0%) | 166.7 (-0.0%) | -0.00% | 2.0% | pass |
| Thick cylinder under pressure | radial stress at the bore (MPa) | -100 | -100.1 (-0.1%) | -99.99 (+0.0%) | -100 (-0.0%) | -0.02% | 2.0% | pass |
| Thick cylinder under pressure | axial stress at the bore (MPa) | 20 | 19.97 (-0.1%) | 20.02 (+0.1%) | 19.99 (-0.0%) | -0.04% | 2.0% | pass |
| Thick cylinder under pressure | hoop stress at the outside (MPa) | 66.67 | 66.23 (-0.7%) | 66.29 (-0.6%) | 66.55 (-0.2%) | -0.17% | 2.0% | pass |
| Thick cylinder under pressure | radial displacement of the bore (mm) | 0.0454 | 0.04539 (-0.0%) | 0.0454 (+0.0%) | 0.0454 (+0.0%) | +0.01% | 2.0% | pass |
| Bar heated 50 K | free: end displacement (mm) | 0.06 | 0.06 (-0.0%) | 0.06 (-0.0%) | 0.06 (-0.0%) | -0.00% | 1.0% | pass |
| Bar heated 50 K | held at both ends: axial stress (MPa) | -126 | -126 (+0.0%) | -126 (+0.0%) | -126 (+0.0%) | +0.00% | 1.0% | pass |

## Meshes and sources

- **LE1 elliptic membrane** (7.6 s). NAFEMS, The Standard NAFEMS Benchmarks, LE1. 400 mm: 12144 elements, 200 mm: 12875 elements, 100 mm: 16199 elements.
- **LE10 thick plate** (3.3 s). NAFEMS, The Standard NAFEMS Benchmarks, LE10. 400 mm: 2852 elements, 250 mm: 3685 elements, 150 mm: 8263 elements.
- **Plate with a hole, Kt** (13.0 s). Peterson's Stress Concentration Factors, chart 4.1 (Howland): Ktn = 3 - 3.14 d/W + 3.667 (d/W)^2 - 1.527 (d/W)^3. 4 mm: 26539 elements, 2 mm: 34655 elements, 1 mm: 74283 elements.
- **Notched flat bar, Kt** (12.9 s). Peterson's Stress Concentration Factors, chart 2.3: Ktn = 3.065 - 3.472 q + 1.009 q^2 + 0.405 q^3, q = 2r/D. 4 mm: 28269 elements, 2 mm: 35769 elements, 1 mm: 75713 elements.
- **Thick cylinder under pressure** (9.3 s). Lame's solution, plane strain (Timoshenko & Goodier, Theory of Elasticity, art. 28). 10 mm: 3902 elements, 5 mm: 9991 elements, 2.5 mm: 52627 elements.
- **Bar heated 50 K** (7.5 s). Free thermal expansion and its restraint (Timoshenko & Goodier, Theory of Elasticity, ch. 14). 10 mm: 5836 elements, 5 mm: 10727 elements, 2.5 mm: 23493 elements.
