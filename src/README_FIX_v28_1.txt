v28.1 (this package): two-way particle-fluid coupling made implicit (exact two-body momentum exchange).
Why: circular / angular grains blew up at PVI < 0.3 (FDI < 0.2 %) because the explicit reaction force became unstable when the parcel mass in an inlet cell was comparable to the fluid mass of the cell (mu = m_parcels/(rho dx^3) ~ 1).
Tested (CPU, medium oil, low_quality): circular passed step 45,100 (old code blew up at 44,000), angular passed step 39,700+ (old code blew up at 35,600). NOT yet tested: other facies/oils, other shapes, runs to plugging, GPU.
Switch back to the old behaviour for comparison:  set LBM_EXPLICIT_COUPLING=1
Diagnostics: LBM_DEBUG=1 prints nyq_rms (should stay flat) and mu_max.
Runs made with v28 (stag_circle etc.) used the old coupling; mu was probably small there, but this has NOT been checked.
