# Status (updated 2026-11-09)

Only results actually computed are listed. Nothing is extrapolated for unrun cases.

## Cases (54 = 6 geometries x 3 facies x 3 oils)
| geometry | state |
|---|---|
| stag_circle | 7 of 9 valid: low_quality {light PVI 20.7, medium PVI 6.8, heavy plugged PVI 13.3}; medium {medium PVI 8.9 valid; light PVI 3.9 and heavy PVI 3.6 stopped early on purpose}; high_quality medium plugged PVI 19.4. Not run: high_quality light and heavy. Run with the old coupling (before v28.1). |
| circular (v28.1, user's GPU, 2026-11-09) | **medium facies OK**: light_medium PVI 5.0 (K/K0 0.730), medium_medium PVI 5.0 (K/K0 0.435), heavy_medium running (PVI 4.26, K/K0 0.723). **All 6 low_quality / high_quality cases ended in numerical blow-up (no result)**: medium_low step 60.5k (PVI 0.07), light_low 357k (0.50), light_high 85k (0.88), heavy_low 285k (0.40), medium_high 304k (2.75, K/K0 0.60 before), heavy_high 186k (1.85, K/K0 0.50 before). |
| elliptical | CPU run in progress (light_low PVI 1.44, light_medium PVI 0.79 at 2026-11-08); 7 not started |
| angular | medium_low blew up at PVI 0.30 (old code); others not run |
| stag_square, elongated_angular | not run |

## Known problems
0. Circular blow-up pattern (from the logs): the 3 medium-facies runs are clean (small K/K0 upticks of +0.007/+0.012 in medium_medium at PVI 2.9 and 3.5, not yet checked), while every low_quality/high_quality run died. Two kinds of failure: (a) low_quality and light_high: K/K0 rises above 1 (1.02-1.05) in the last 100-200 steps before the blow-up, i.e. a growing flow oscillation (as reproduced on CPU); (b) medium_high and heavy_high: K/K0 falls to 0.5-0.6, then the flow field is lost with 0-1 particles left; the precursor is not visible at 100-step logging (rerun with LBM_DEBUG=1 needed). Whether (a) and (b) share a cause is unknown.
1. **Numerical instability in random-packing geometries (circular, angular).** Reproduced on CPU. Signature: x-alternating (2dx-like) velocity mode in the inlet columns x=0..5, growing exponentially (u 0.007 -> 0.15 within ~1500 steps), together with a growing particle reaction force. v28.1 (implicit two-body coupling, `LBM_EXPLICIT_COUPLING=1` restores the old update) delayed it (step 44k -> 60-66k) but did **not** cure it. Hypothesis (untested): gather of fluid velocity is not the adjoint of the smoothed force scatter, so the particle-fluid-particle loop is not self-adjoint. Planned test: gather with the adjoint of the scatter kernel (v28.2) vs. a run without reaction force, from scratch on CPU (~2 h each). The v28.2 patch was lost in a container restart and must be rewritten.
2. Heavy oil uses feed fraction 0.3, the others 0.8 (0.8 gave NaN for heavy). Cross-oil ranking is not physically conclusive.
3. Thermodynamic parameters are uncalibrated; the "valid range" cut is heuristic.
4. Parcel weight W=5; convergence in W not yet tested.
5. Results of v28 (old coupling) and v28.1 are not directly comparable until checked.
