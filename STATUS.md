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

## Update 2026-11-09 (elliptical campaign)
- Accepted: circular/medium facies light (K/K0 0.730 @PVI 5), medium (0.435 @5), heavy partial (0.723 @4.27, feed fraction 0.3); elliptical light low_quality (0.890 @PVI 2) and high_quality (0.906 @PVI 2).
- Partial only: elliptical medium oil, low_quality PVI 0.85, medium facies PVI 0.21.
- Numerical blow-ups (no result used): circular 6, elliptical 1, angular 1. Root cause still unknown (hypothesis: gather not adjoint of scatter); diagnostic test not yet run.
- Docs: docs/Presentation_en_v7.pptx, docs/Report_update_fa.docx/.pdf; data in results/, scripts in analysis/.

## Update 2026-11-18 (v29: final geometry set, depressurisation scenario, blow-up fix)
- Final case matrix (fixed): 8 geometries (stag_circle, circular, elliptical, random_circular; porosity ~0.24 and ~0.40) x light / heavy oil = 16 runs to PVI 5. Geometries: geometries_v29/geometry_library_v29.npz (approved 2026-11-17).
- Scenario LBM_DEPRESS "1.0,0.05,300,0.5": P = AOP + 300 psi until PVI 1 (pore space filled once), uniform drop over 0.05 PVI to P_bubble + 0.5 (AOP - P_bubble) (light 3500 psi, heavy 2400 psi), then constant. Feed precipitated fraction follows the same first-order kinetics with the time spent below the AOP. K0 is taken at the end of the clean fill phase.
- AOP test (stag_circle phi40, light + heavy): found and fixed 'ghost' precipitation above the AOP (round-off excess); after the fix 0 events above the AOP.
- Blow-up in random packings: reproduced (medium oil, v27 circular low_quality, NaN at step 67,200; stable with LBM_NO_REACTION=1). Cause: particle-fluid coupling - x-Nyquist mode in the inlet columns. Fix: (1) adjoint velocity gather (G = CIC o P^T), (2) Guo-consistent reaction force (half force in the velocity). Verified on CPU with 4x and 8x parcel load to step 105k (old failure 67k). GPU kernel changed identically but NOT executed here (no GPU).
- Short verification of the scenario on all 8 geometries (hold shortened to 0.003 PVI, 26k steps): births above AOP = 0 in all, mass error ~1e-13 %, no blow-up. Damage in this short window is negligible (expected: tau_p = 600 s vs ~6 s of laboratory time per window PVI).
- Known: the low-porosity random geometries need 30-45k warm-up steps (slow flow relaxation); K0 drifts ~0.1 % in short tests (removed by the K0 reset at PVI 1 in real runs).
- Estimated steps for 5 PVI: stag40 0.8M, stag24 1.4M, circular40 0.8M, circular24 3.2M, elliptical40 1.3M, elliptical24 2.5M, random40 1.1M (random24 pending) per oil.
