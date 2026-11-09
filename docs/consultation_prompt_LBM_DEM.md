# Consultation brief: LBM-DEM model of asphaltene deposition — oil ranking is reversed and damage is tiny

I am a PhD student (petroleum engineering). Below is the full problem statement, what has been implemented, what the full runs produced, the problems found, and the options I am considering. I need advice on the modelling decisions (marked **QUESTIONS** at the end). Please be critical, and say clearly where you are unsure.

## 1. Goal

Pore-scale (2D) study of asphaltene-induced formation damage with a two-way coupled lattice Boltzmann (LBM) / discrete element (DEM) model. The manuscript (to be presented at a conference) claims two damage regimes in FDI vs PPR:
- FDI = (1 − k_t/k_0)·100, PPR = (φ_0 − φ_t)/φ_0·100.
- Regime I up to PPR ≈ 9.5 % (FDI ≈ 20 % at the boundary); Regime II beyond it, FDI ≈ 94 % at PPR ≈ 14.7 %.

The study design: 3 facies (low / medium / high quality) × 3 oils (light / medium / heavy) × 6 grain-geometry families (4 random packings, 2 staggered lattices) = 54 runs, each to 1 pore volume injected (PVI).

**Hard requirements from me:** (a) thermodynamically and physically plausible numbers (an oil with a stable asphaltene system must not be the most damaging); (b) no arbitrary scaling factors that distort natural geometry or physics; (c) honest reporting of what is verified.

## 2. Model as implemented (v27)

**Domain.** 300 × 150 lattice cells, dx = 1.5 µm, D2Q9, two-relaxation-time (TRT) collision (tau = 1), driven by a constant body force F_body = 1.5e-4 (lattice units), periodic in y, flow in x. Permeability from the steady flux: K = ν Q / (F_body · N_cells). Geometry: approved digital rocks (min throat ≥ 4 cells, ≥ 3 disjoint inlet-outlet channels in random packings). Porosity 0.41 / 0.485 / 0.559 for low / medium / high quality; K_0 = 9.0 / 11.2 / 16.3 D.

**Fluid.** Per-oil density and viscosity enter via the unit converter (rho_physical = oil density, nu = mu/rho).

**Dissolved asphaltene field C (wt %).** Conservative donor-cell advection on the LBM velocity, inlet columns reset to the feed value, open outlet. Fixed recently: the LBM velocity is not discretely divergence-free (rms div u ≈ 10 % of |u|), which made a uniform field drift (local C reached 19–24 wt % for a 0.8 wt % feed). I now subtract C·div(u_face) (advective form) and book the resulting numerical mass into the ledger. Full runs confirm max C = feed value and mass-balance error 0.00 %.

**Thermodynamics (per cell).**
- Local pressure P = P_bubble + p_gauge·1e7 (each oil evaluated at its own bubble point).
- Flory–Huggins envelope: chi = V_asph (Δδ² − Δδ²_AOP)/(R T), S = 1 − exp(−max(chi, 0)), S = 0 above the asphaltene onset pressure (AOP). Oil solubility parameter varies with density.
- Colloidal instability index CII = (Sat + Asph)/(Aro + Res); unstable fraction f_stab = logistic(5·(CII − 0.8)).
- Nucleation probability per cell per step:
  rate = C_NUC · f_stab · mass_norm · S · (C/5) · (1 + 1e6·|dS/dP|), with C_NUC = 5e-3 and mass_norm = (150 nm / d_mean)³ so that the nucleated MASS rate does not depend on the arbitrary particle size of the oil.
- New: only the excess over equilibrium may precipitate: multiply by clip((C − C_eq)/(C_feed − C_eq), 0, 1), C_eq = C_feed(1 − f_stab·S).
- A nucleation event creates ONE particle in the cell; diameter ~ lognormal (sigma 0.35) with median ≈ d_mean·0.5·(0.7…1.3), i.e. roughly 60 / 70 / 80 nm for light / medium / heavy; mass = sphere mass (density 1150 kg/m³), limited by the dissolved mass present.
- **Hard cap on suspended particles: MAX_ACTIVE_PARTICLES = 15000** (nucleation stops while the count is at the cap).

**DEM.** Particles advected by the LBM velocity, Brownian/drag/DLVO/JKR adhesion, Hertz contacts. Particles attach to rock (primary) or to deposits (secondary); deposit is stored as a sub-cell volume fraction delta_deposit (mass/density/dx³); a cell becomes solid only when delta reaches 1. Erosion by shear (tau_critical = 5e-3, v_detach = 0.02, erosion rate 0.15 per step). Particles exert a reaction force on the fluid (two-way coupling).

**Hydraulic effect of sub-cell deposits.** Ladd/Noble–Torczynski-type partial bounce-back with weight computed from dh = min(1, delta · HYDRO_VOL_BOOST), HYDRO_VOL_BOOST = 5 (a numerical amplification, introduced in an earlier version).

**Oil set (representative, assumed — not measured):**

| | Light | Medium | Heavy |
|---|---|---|---|
| density (kg/m³) | 760 | 850 | 950 |
| viscosity (mPa·s) | 0.5 | 4.25 | 20 |
| P_bubble / AOP (psi) | 2600 / 4400 | 2200 / 3600 | 1800 / 3000 |
| asphaltene (wt %) | 0.8 | 2.5 | 4.8 |
| SARA (sat/aro/res) | 75 / 18 / 6.2 | 55 / 28 / 14.5 | 30 / 40 / 25.2 |
| CII | 3.13 | 1.35 | 0.53 |
| f_stab | 1.00 | 0.94 | 0.21 |
| precipitable index (wt % · f_stab · S) | 0.30 | 0.67 | 0.22 |
| d_mean (nm) | 120 | 150 | 180 |
| surface energy γ (J/m²) / E* (Pa) / Hamaker A (J) | 0.015 / 1.5e7 / 4e-21 | 0.03 / 1e7 / 6e-21 | 0.05 / 6e6 / 9e-21 |

By thermodynamics, the expected ranking of precipitated load is medium > light > heavy (heavy has the most asphaltene but is the most stable).

## 3. Results of the full runs (circular grains, 9 cases, PVI = 1, CPU, ~43 h total)

Mass-balance error 0.00 % in every run; max dissolved C equals the feed in every run; no warnings.

| Facies | Oil | FDI at PVI 1 | PPR at PVI 1 | Deposited / injected mass |
|---|---|---|---|---|
| low | light | 2.25 % | 0.027 % | ≈ 5.2 % |
| low | medium | 2.42 % | 0.035 % | ≈ 1.9 % |
| low | heavy | 3.55 % | 0.051 % | ≈ 1.3 % |
| medium | light / medium / heavy | 0.23 / 0.39 / 0.49 % | 0.006 / 0.010 / 0.013 % | – |
| high | light / medium / heavy | 0.22 / 0.37 / 0.37 % | 0.006 / 0.010 / 0.010 % | – |

Other observations:
- Deposited volume fraction of the whole domain is only 1e-4 to 2e-4; in the low-quality case only 0–1 cells become fully solid.
- FDI/PPR ≈ 70–82 in every run; the manuscript has ≈ 2 (20 % FDI at 9.5 % PPR).
- Suspended particle count hits the 15000 cap at PVI ≈ 0.016 (medium), 0.018 (light) and 0.116 (heavy) and stays there for > 90 % of the run.
- Final suspended mass (low quality): light 3.3e-15 kg, medium 5.7e-15 kg, heavy 9.7e-15 kg — the ratio heavy/light ≈ 3.0 is close to (d_mean ratio)³ = 3.4.
- Mean dissolved C at the end: 0.741 of 0.8, 2.42 of 2.5, 4.70 of 4.8 wt % — far from the equilibrium level C_eq (a large fraction of the precipitable asphaltene is never precipitated).
- A short run (PVI ≈ 0.024, before the cap was reached) gave the thermodynamically correct order: medium (0.07 %) > light (0.04 %) > heavy (0.03 %).

## 4. Diagnosis (my interpretation — please challenge it)

1. **The particle-count cap controls the physics.** One numerical particle per nucleation event plus a cap of 15000 means the precipitate mass in the system is limited to about the asphaltene mass of one cell of oil (15000 × ~1e-19 kg ≈ 2e-15 kg), while even 10 % precipitation of the dissolved asphaltene in the domain would need ~3e5 particles. Once the cap is reached, the precipitated mass flux is set by particle removal rate × particle mass (∝ d³), not by thermodynamics. That is why heavy oil (largest d_mean) ends up most damaging, although its precipitable index is the lowest. The `mass_norm` correction only works while the cap is not binding.
2. **Permeability loss is disproportionate to deposited mass** (FDI/PPR ≈ 70). Candidate causes: (a) HYDRO_VOL_BOOST = 5 amplifying sub-cell deposits and the non-linear partial bounce-back weight; (b) the reaction force of 15000 suspended particles on the flow. I have not separated these.
3. Damage is nowhere near the manuscript's Regime II; no cell blockage and no throat closure occurs.
4. Adhesion parameters (γ, E*, Hamaker constant) increase from light to heavy oil, independently of the CII-based thermodynamics, which may add to heavy-oil deposition even after the nucleation problem is fixed.

## 5. Options I am considering

**A. Parcel (macro-particle) method.** Each numerical particle represents W real aggregates; give every parcel the same mass quantum for all oils (so the number of parcels follows the nucleated mass), keep the aggregate diameter for the dynamics, and size W so that the cap no longer binds. Pros: standard DEM practice, mass flux follows thermodynamics, geometry untouched. Cons: a parcel then represents many particles but interacts as one body of diameter d (drag/adhesion/contact treatment is an approximation); the result will depend on the chosen W, so a convergence study in W is needed; damage may rise sharply.

**B. Raise the cap (e.g. to 3e5–1e6) on GPU.** Pros: no new modelling. Cons: very slow/expensive, particle–particle neighbour search scales badly, still ties the result to a count.

**C. Replace discrete nucleation by a continuum deposition source.** Dissolved-to-deposit mass transfer via a first-order kinetic/adsorption term near walls, with DEM only for the larger aggregates. Pros: mass-consistent and cheap. Cons: loses the particle-scale mechanisms that the paper is about.

**D. Remove or justify HYDRO_VOL_BOOST** (set to 1 or derive it from the sub-cell geometry, e.g. a sub-grid permeability model or a Brinkman term), and quantify how much of the FDI comes from deposits and how much from the suspended particles' reaction force.

**E. Harmonise adhesion parameters with CII** so that more stable (resin-rich) oil does not automatically get the strongest adhesion without justification.

## 6. QUESTIONS

1. Is the cap-limited-mass diagnosis convincing, and is option A (parcels with a constant mass quantum) a defensible fix for a thesis/paper? How should W be chosen and how should the dependence on W be tested?
2. Is it legitimate that a particle's drag/adhesion/contact are computed with the carrier diameter while it represents W aggregates? Any known pitfalls (e.g. in CFD-DEM parcel methods)?
3. How should the hydraulic effect of sub-cell deposits be modelled without ad-hoc boost factors (sub-grid permeability? Brinkman penalisation with a Kozeny–Carman closure? grey lattice Boltzmann)? Is a ×5 factor ever justified?
4. The kinetics of asphaltene precipitation/aggregation at the pore scale are very slow compared to the flow residence time in a 450 × 225 µm domain. Is it reasonable to expect FDI of tens of percent within 1 PVI at all? Should the study run to many PVI, or use an accelerated (time-scaled) kinetics with explicit disclosure?
5. Is the CII-based stable fraction combined with the Flory–Huggins envelope a defensible way to rank the three oils, and is the equilibrium bound C_eq = C_feed(1 − f_stab·S) thermodynamically sensible?
6. Are heavy-oil adhesion parameters (γ = 0.05 J/m², E* = 6 MPa, A = 9e-21 J) plausible relative to light oil, and how would you pick them from the literature?
7. What is the best way to report the manuscript's two-regime result given that the present model reproduces neither regime? Which validations (analytical or experimental, e.g. microfluidic) would you consider minimal?

*Software facts: Python, NumPy/CuPy; the GPU path has not yet been tested on the target RTX 5080. All oil/SARA/AOP/viscosity/adhesion parameters are assumed representative values; none have been calibrated against experimental data.*
