# Status (updated 2026-11-09)

Only results actually computed are listed. Nothing is extrapolated for unrun cases.

## Cases (54 = 6 geometries x 3 facies x 3 oils)
| geometry | state |
|---|---|
| stag_circle | 7 of 9 valid: low_quality {light PVI 20.7, medium PVI 6.8, heavy plugged PVI 13.3}; medium {medium PVI 8.9 valid; light PVI 3.9 and heavy PVI 3.6 stopped early on purpose}; high_quality medium plugged PVI 19.4. Not run: high_quality light and heavy. Run with the old coupling (before v28.1). |
| circular | 9 queued on the user's GPU with v28.1 (status at 2026-11-09): running: light_medium (PVI 3.5), medium_medium (PVI 2.9), heavy_low, heavy_medium; **numerical blow-up**: medium_low (step 60.5k), light_low (357k), light_high (85k), medium_high (304k); waiting: heavy_high. None of these is a result yet. |
| elliptical | CPU run in progress (light_low PVI 1.44, light_medium PVI 0.79 at 2026-11-08); 7 not started |
| angular | medium_low blew up at PVI 0.30 (old code); others not run |
| stag_square, elongated_angular | not run |

## Known problems
1. **Numerical instability in random-packing geometries (circular, angular).** Reproduced on CPU. Signature: x-alternating (2dx-like) velocity mode in the inlet columns x=0..5, growing exponentially (u 0.007 -> 0.15 within ~1500 steps), together with a growing particle reaction force. v28.1 (implicit two-body coupling, `LBM_EXPLICIT_COUPLING=1` restores the old update) delayed it (step 44k -> 60-66k) but did **not** cure it. Hypothesis (untested): gather of fluid velocity is not the adjoint of the smoothed force scatter, so the particle-fluid-particle loop is not self-adjoint. Planned test: gather with the adjoint of the scatter kernel (v28.2) vs. a run without reaction force, from scratch on CPU (~2 h each). The v28.2 patch was lost in a container restart and must be rewritten.
2. Heavy oil uses feed fraction 0.3, the others 0.8 (0.8 gave NaN for heavy). Cross-oil ranking is not physically conclusive.
3. Thermodynamic parameters are uncalibrated; the "valid range" cut is heuristic.
4. Parcel weight W=5; convergence in W not yet tested.
5. Results of v28 (old coupling) and v28.1 are not directly comparable until checked.
