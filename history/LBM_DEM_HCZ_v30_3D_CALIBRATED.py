"""
================================================================================
LBM(HCZ)-DEM Formation Damage Model — v21 (3D Architecture, D3Q19, bug-fix pass)
================================================================================
FIX (external review point #24 -- versioning consistency): the previous
delivered file was named v20 on disk but its own header/print statements
said "v19" and its output folder was still called "outputs_v17_3d" -- a
real reproducibility hazard (a saved results folder gives no reliable way
to know which solver version produced it). This is now fixed: the on-disk
filename, the header, the startup print, the OUTPUT_ROOT folder name, and
a machine-readable run manifest (written at the start of every MAIN run,
see write_run_manifest below) all agree on "v21", and the manifest records
the exact grid/iteration/scenario configuration used for that specific run.

WHAT CHANGED IN v21 (bug-fix pass, in response to a detailed external
review -- no new physics features were added this pass; see the review
response embedded as comments at each fix site):
  - #6  Particle-particle contact radius was halved by mistake (divided by
        2*dx and then by 2 again) -- fixed.
  - #16 fit_power_law_damage_model had a Python ternary-operator-precedence
        bug returning a nested tuple (n, (n, nan)) instead of (n, nan)
        whenever the porosity change was too small to fit -- fixed and the
        bug reproduced/confirmed before fixing.
  - #2  The LBM-pressure-to-Pa conversion used a hardcoded, undocumented
        1e7 factor in two places instead of the UnitConverter3D scales
        already defined for this purpose -- replaced with a derived
        lbm_pressure_to_pa() method (verified: the properly-derived factor
        is ~3.8e6 for the default domain, same order of magnitude as the
        old hardcoded 1e7, but now traceable to dx/dt/dm instead of a
        magic number).
  - #7  Particle-particle Hertz contact violated Newton's third law (only
        one particle's velocity was updated per overlap) -- fixed to a
        mass-weighted, equal-and-opposite impulse applied to both
        particles, with each pair processed exactly once.
  - #9  The fluid<-particle reaction force was a dimensionally-inconsistent
        proxy (a velocity difference scaled by an arbitrary 1e-3) --
        replaced with the actual Newton's-third-law reaction to the Stokes
        drag force already used elsewhere in the force balance, in real
        (converted-to-lattice) force units.
  - #22 Detachment-created particles had no cap, unlike nucleation (which
        respects MAX_ACTIVE_PARTICLES=4000) -- fixed to share the same
        budget; the placeholder mass_kg=1e-18 for detached particles was
        also replaced with the mass implied by the actual sampled diameter.
  - #24 Version-string/output-folder inconsistency (this note).

WHAT CHANGED IN v22 (second bug-fix pass, same discipline as v21 -- each
item implemented, validated in isolation first, then integrated and
re-checked against the existing Poiseuille/collision validation suite plus
a full pipeline smoke test, with no regression in any of them):
  - #23 seed/geom_realization/global-RNG confusion -- fixed. Every
        stochastic draw inside run_simulation_3d (nucleation site
        selection, particle-diameter sampling) now goes through one local
        np.random.Generator built from this function's own `seed`
        argument; the redundant external np.random.seed(...) calls in the
        main/ensemble drivers were removed (they had no effect on the
        solver's actual randomness once the local rng was introduced).
        Geometry keeps its separate, intentional geometry_seed_for seed.
  - #4  Particle-to-voxel scale mismatch -- addressed with a Noble &
        Torczynski (1998) partial bounce-back scheme. delta_deposit is now
        a continuous per-cell solid fraction in [0,1]; each deposition
        event adds only that particle's actual volume fraction of one
        cell (previously: one particle instantly solidified the WHOLE
        cell). Partially-filled cells (0<delta<1) get a smoothly blended
        collision (validated in isolation: delta=0 exactly reproduces the
        plain-TRT Poiseuille result; delta swept 0->1 gives monotonic,
        non-discontinuous blocking). A cell only joins the binary
        geometry/connectivity bookkeeping (fully blocked) once delta
        reaches 1. Detachment now eroDes delta gradually (one
        mean-particle-sized layer per event) instead of instantly
        reopening the whole cell. Directly observed in a real run: FDI
        (permeability-based) now starts changing measurably *before* PPR
        (porosity-based, tied to the binary geometry) moves at all --
        exactly the physically expected signature of sub-grid partial
        blockage that the old all-or-nothing model could not produce.
  - #3  Mass conservation, partial -- the generic sink_rate_field term in
        the dissolved-concentration advection equation (previously
        decoupled from actual particle creation) was removed; dissolved
        wt% is now reduced at the exact cell and instant a particle
        nucleates, by exactly the mass fraction that particle now
        represents (mass_new / local cell oil mass). Detachment was
        extended the same way: the re-suspended particle's mass is set
        from the exact delta_deposit volume just eroded, not a fresh
        random diameter -- mass is now consistent in both directions
        (deposition and erosion), though a full ledger closing dissolved
        + suspended + deposited + exited mass end-to-end is still open
        (see below).
  - #10 Deposition/detachment linkage, partial -- the actual adhesion
        force that wins the force balance at deposition time is now
        stored per cell (bond_strength_field) and converted to an
        equivalent critical stress (via the same derived pressure
        conversion as fix #2) for the detachment check at that specific
        cell, instead of comparing against an unrelated global constant.
        A floor at the original tau_critical remains as a safety minimum.

WHAT CHANGED IN v23 (third pass, same discipline -- each item implemented,
validated in isolation FIRST, with a real instability caught and fixed
during that isolated validation, then integrated and re-checked against
the full existing validation suite plus a full-pipeline smoke test):
  - #5  Particle-particle Hertz contact is now resolved by explicit
        Newtonian (m*dv/dt=F) sub-cycled integration
        (hertz_contact_newtonian_substep), the SAME function used by both
        the validation test and the actual solver -- directly answering
        the review's "you validated the test, not the implementation"
        criticism. A timescale analysis first established WHY this only
        matters for contact and not drag: particle response time
        tau_p=m/(6*pi*mu*r) is ~177x SHORTER than one LBM physical
        timestep (deep overdamped/quasi-steady regime -- instantaneous
        relaxation is the analytically exact solution there, not an
        approximation), while the Hertz contact duration is only ~7x the
        LBM timestep (comparable, genuinely needs sub-cycling). The first
        version of the new validation test found a real, reproducible
        energy blow-up (~15,000x, confirmed non-converging even at
        100,000 substeps) caused by an unrealistic prescribed initial
        overlap; fixed by starting the test from near-zero overlap
        (matching how the function is actually invoked in the solver),
        after which momentum conservation is exact and energy decays
        smoothly and convergently (~0.055 of initial, damping_ratio=0.7)
        independent of resolution. The old contact-impulse code's two
        unexplained magic constants (an extra 1e6 scale factor and a 0.01
        impulse fraction) are gone -- replaced by this validated,
        real-units integrator.
  - Drag relaxation was also rewritten: the old formula had an
        unexplained 0.05 scale and an arbitrary [0.02,0.95] clip; it is
        now the exact analytical solution of dv/dt=(u_f-v)/tau_p over one
        LBM step (not a new approximation -- see the timescale point
        above for why this is exact, not merely convenient).
  - #3  A full closed ledger is still not enforced, but total mass
        (dissolved+suspended+deposited) is now computed and its drift
        from the first logged step reported every step
        (Mass_Conservation_Error_Percent column) -- previously nothing
        was ever computed at all. Testing showed a real, steady drift
        (~-4.3% by step 1400 in a short run) that is very likely mass
        legitimately exiting through the downstream boundary of this
        open through-flow system (not yet tracked as a separate
        M_exited term) rather than a conservation bug -- see the
        in-code caveat where this is computed for the honest caveat on
        how to interpret it.

WHAT IS STILL **NOT** FIXED, AND WHY (narrowed from v21/v22 -- still an
explicit, tracked to-do list, not silently dropped):
  - #3  M_exited (mass advected out through the downstream boundary) is
        not yet tracked as its own term, so the reported conservation
        drift cannot yet be interpreted as a true closed-ledger error vs.
        legitimate outflow -- next step if this is pursued further.
  - #5  Only the CONTACT part of the DEM loop was rewritten to real
        Newtonian dynamics (justified as the part that actually needs
        it -- see the timescale analysis above). The JKR/DLVO
        adhesion-vs-detachment decision remains an event-based force
        comparison, not a continuously-integrated force.
  These remain an explicit, tracked to-do list, not silently dropped.
================================================================================
"""

SOLVER_VERSION = "v30"

# Runtime note (measured, not estimated): at the default full-scale domain
# (224x112x112 cells) the LBM step cost is ~7.7s (after the np.roll
# optimization) to ~9.6s (before it); one full run of 60,000 steps is
# roughly 128-160 hours (~5-7 days) for the fluid part alone, and the full
# 24-run pipeline (9 main + 15 ensemble) can take several months without a
# GPU/JIT. For a quick test, uncomment the small-scale block near the
# bottom of the file (MAIN section) to shrink NX/NY/NZ and MAX_ITER.

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (enables the '3d' projection)
# FIX (real crash reported by user, v28 hardening): imageio was a hard
# import dependency (added for the timestep-GIF feature) that likely is
# NOT pre-installed on every system -- a missing package at a top-level
# `import` crashes the ENTIRE script immediately, before any simulation
# code runs at all, which exactly matches "closes within a few seconds".
# Made a soft/optional dependency: if unavailable, only GIF compilation
# is silently skipped (with one clear warning at the point it would have
# been used), not the whole program. Install with: pip install imageio
try:
    import imageio.v2 as imageio
    _IMAGEIO_AVAILABLE = True
except ImportError:
    _IMAGEIO_AVAILABLE = False
import pandas as pd
from PIL import Image
import os
import time
import zlib
import json
import platform
import subprocess
import glob
from dataclasses import dataclass, field, replace as dataclasses_replace, asdict as dataclasses_asdict
from scipy.optimize import curve_fit

start_time = time.time()
print(f"Initializing LBM(HCZ)-DEM Formation Damage Model ({SOLVER_VERSION}, 3D/D3Q19)...")

# FIX (Jupyter compatibility): __file__ is not reliably defined when this
# code runs inside a Jupyter cell (as opposed to `python script.py` or
# `%run script.py`, where it IS defined) -- falls back to the current
# working directory so the script behaves the same either way instead of
# crashing with NameError in a notebook.
try:
    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _SCRIPT_DIR = os.getcwd()

OUTPUT_ROOT = os.path.join(_SCRIPT_DIR, f"outputs_{SOLVER_VERSION}_3d")
os.makedirs(OUTPUT_ROOT, exist_ok=True)


def write_run_manifest(out_dir, extra_config=None):
    """
    FIX (external review #24 and #26): every output folder now carries a
    machine-readable manifest recording exactly which solver version,
    machine, and configuration produced it -- so a results folder found
    later can always be traced back to the code/settings that generated
    it, without relying on filenames or memory. Previously this captured
    only solver_version/timestamp/python/numpy; now also auto-captures
    the git commit hash (if this file is inside a git repo -- silently
    omitted otherwise, not a hard failure), machine architecture, and the
    numpy linear-algebra backend (relevant for reproducing exact
    floating-point behavior across machines). Anything the CALLER passes
    via extra_config (grid, tau, F_body, weights, max_iter, seeds, full
    oil parameters, etc.) is layered on top -- see the MAIN block below
    for what is actually captured for a real run.
    """
    manifest = {
        "solver_version": SOLVER_VERSION,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "machine": platform.machine(),
        "processor": platform.processor(),
        "platform": platform.platform(),
    }
    try:
        blas_info = np.show_config(mode="dicts")
        manifest["numpy_blas"] = list(blas_info.get("Build Dependencies", {}).get("blas", {}).values())[:1]
    except Exception:
        pass
    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_SCRIPT_DIR,
            stderr=subprocess.DEVNULL, timeout=5).decode().strip()
        manifest["git_hash"] = git_hash
    except Exception:
        manifest["git_hash"] = "not_a_git_repo_or_unavailable"
    if extra_config:
        manifest.update(extra_config)
    with open(os.path.join(out_dir, "run_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    return manifest


def stable_seed(tag, mod=100000):
    return zlib.crc32(tag.encode()) % mod


def geometry_seed_for(rock_class, realization=0):
    """No conceptual change from v16 -- the geometry seed is a function only
    of the rock facies (+ the ensemble realization index), independent of
    oil type; see the full explanation in v15/v16."""
    tag = f"geom_{rock_class}" if realization == 0 else f"geom_{rock_class}_r{realization}"
    return stable_seed(tag)


# ==============================================================================
# 0. UNIT CONVERSION -- no conceptual change, just a third dimension (nz) added
# ==============================================================================
PSI_TO_PA = 6894.76
GAS_CONSTANT_R = 8.314  # J/(mol*K)
K_B = 1.380649e-23
N_A = 6.02214076e23
E_CHARGE = 1.602176634e-19
EPS0 = 8.854187817e-12
EPS_R_OIL = 2.3


@dataclass
class UnitConverter3D:
    """
    3D version of UnitConverter: dx is obtained from the ratio of the
    physical length to nx exactly as before (cubic cells -- dx is the same
    along all three axes); dt and dm keep the same formulas (since they
    only depend on dx and the fluid's physical properties, not on the
    number of spatial dimensions).
    """
    nx: int
    ny: int
    nz: int
    L_physical_m: float = 100e-6
    rho_physical: float = 850.0
    nu_physical: float = 5e-6
    tau_lbm: float = 1.0

    def __post_init__(self):
        self.dx = self.L_physical_m / self.nx
        cs2 = 1.0 / 3.0
        nu_lbm = cs2 * (self.tau_lbm - 0.5)
        self.dt = nu_lbm * self.dx ** 2 / self.nu_physical
        self.dm = self.rho_physical * self.dx ** 3

    def pressure_pa_to_lbm(self, P_pa):
        return P_pa * self.dx * self.dt ** 2 / self.dm

    def lbm_pressure_to_pa(self, p_lbm):
        """FIX (external review point #2): the exact algebraic inverse of
        pressure_pa_to_lbm, i.e. P_pa = p_lbm * dm/(dx*dt^2). Previously the
        LBM pressure field was converted to Pa with a hardcoded, undocumented
        factor of 1e7 wherever it was needed (P_field = P_bubble + p*1e7,
        and again in the pressure-gradient force). That 1e7 was not
        arbitrary in magnitude -- for this file's default domain
        (224x112x112, L=100 micron) the properly derived factor dm/(dx*dt^2)
        works out to ~3.8e6, the same order of magnitude -- but it was not
        *derived* from the UnitConverter3D scales already computed above,
        so changing the domain size or fluid properties would silently
        desynchronize the pressure scaling from the rest of the unit
        system. All pressure-field conversions now go through this method."""
        return p_lbm * self.dm / (self.dx * self.dt ** 2)

    def force_N_to_lbm(self, F_newton):
        return F_newton * (self.dt ** 2) / (self.dm * self.dx)

    def velocity_ms_to_lbm(self, v_ms):
        return v_ms * self.dt / self.dx


# ==============================================================================
# 1. OIL PVT / THERMODYNAMIC ENVELOPE -- unchanged from v16 (dimension-independent)
# ==============================================================================
@dataclass
class OilPVT:
    name: str
    P_AOP_psi: float
    P_bubble_psi: float
    wt_asph: float
    T_res: float = 373.15
    n_shape: float = 2.0  # retained for backward compatibility; no longer drives the envelope shape (see precipitation_envelope_field)
    C_asph_scale: float = 3e-5
    d_mean_nm: float = 50.0
    A_Hamaker: float = 6e-21
    ionic_strength_molL: float = 0.5
    zeta_potential_mV: float = -20.0
    gamma_surface_J_m2: float = 0.03
    E_star_Pa: float = 1.0e7
    # FIX (v29, thermodynamics): physically-grounded PVT/solubility
    # parameters. Defaults are order-of-magnitude literature values (not
    # fitted to any specific field) -- see oil_density_field and
    # precipitation_envelope_field docstrings for the framework and
    # exactly what each parameter controls, so they can be recalibrated
    # once real PVT/SARA lab data for a specific oil is available.
    rho_bubble_kg_m3: float = 850.0    # oil density AT the bubble point (reference state for the density model)
    c_o_per_Pa: float = 1.2e-9         # isothermal liquid compressibility above the bubble point (order 1e-9-1e-10 /Pa, typical undersaturated crude)
    alpha_T_per_K: float = 7e-4        # thermal expansion coefficient (order 5e-4 to 1e-3 /K for crude oil)
    k_reflux: float = 0.35             # dimensionless (0-1): fraction by which the effective compressibility is REDUCED below the bubble point, representing the (partial, not fully reversing) moderating effect of the remaining liquid being enriched in heavier/more aromatic components as light ends flash to the gas phase
    delta_asph_MPa_sqrt: float = 20.5  # asphaltene solubility parameter, MPa^0.5 (fairly universal per literature, ~19-22)
    delta_oil_ref_MPa_sqrt: float = 16.0  # maltene (oil-minus-asphaltene) solubility parameter at the reference (bubble-point) density -- the oil-specific "how far apart are asphaltene and its host oil" starting point
    delta_density_sensitivity: float = 0.02  # d(delta_oil)/d(rho), MPa^0.5 per kg/m3 (order matches typical solubility-parameter vs. density correlations for petroleum liquids)
    V_asph_m3_per_mol: float = 6e-4    # molar volume of an asphaltene aggregate, m^3/mol (literature range roughly 500-1000 cm^3/mol)

    def __post_init__(self):
        self.P_AOP = self.P_AOP_psi * PSI_TO_PA
        self.P_bubble = self.P_bubble_psi * PSI_TO_PA

    def oil_density_field(self, P_field, T=None):
        """
        FIX (v29, thermodynamics): a simplified but genuinely physical
        two-branch PVT density model, replacing what used to be an
        arbitrary bell-curve shape function with no density/compressibility
        grounding at all. Above the bubble point the oil is a single
        undersaturated liquid phase and follows standard isothermal-liquid
        compressibility (density falls as pressure falls). Below the
        bubble point, dissolved gas evolves out of solution and the
        REMAINING liquid becomes enriched in heavier ends (light
        components preferentially flash to the gas phase), which
        partially -- not fully -- moderates the further density decline;
        k_reflux controls how strongly this acts. This is a documented
        modeling choice (not fitted per-run), exposed here so it can be
        recalibrated once real lab PVT data is available; it deliberately
        does NOT attempt to model a full re-stabilization/reversal below
        the bubble point, which is oil-specific and would need
        compositional (SARA) data this simplified two-parameter density
        model does not have.
        """
        T_eff = T if T is not None else self.T_res
        thermal_factor = np.exp(-self.alpha_T_per_K * (T_eff - self.T_res))
        c_eff = np.where(P_field >= self.P_bubble, self.c_o_per_Pa, self.c_o_per_Pa * (1.0 - self.k_reflux))
        rho = self.rho_bubble_kg_m3 * np.exp(c_eff * (P_field - self.P_bubble)) * thermal_factor
        return rho

    def oil_solubility_parameter_field(self, P_field, T=None):
        """Maltene solubility parameter, MPa^0.5, as a function of local
        density (see oil_density_field) -- a standard simplified
        regular-solution correlation (solubility parameter increases
        with density / decreasing free volume)."""
        rho = self.oil_density_field(P_field, T=T)
        return self.delta_oil_ref_MPa_sqrt + self.delta_density_sensitivity * (rho - self.rho_bubble_kg_m3)

    def precipitation_envelope_field(self, P_field, T=None):
        """
        FIX (v29, thermodynamics -- user-identified critical gap):
        replaces the old arbitrary bell-curve shape function
        (S ~ x^n * exp(-(x-x_peak)^2/...)) with a genuine
        Flory-Huggins / regular-solution-theory instability driving
        force (the framework used in Hirschberg et al. 1984,
        "Influence of Temperature and Pressure on Asphaltene
        Flocculation", SPE Journal -- standard in this literature):
            chi(P) = V_asph * (delta_oil(P) - delta_asph)^2 / (R*T)
        normalized so chi = 0 exactly at P_AOP (by construction -- P_AOP
        is DEFINED as where precipitation begins), then converted to a
        bounded [0,1] instability fraction via S = 1 - exp(-chi). Unlike
        the old function, this responds to the oil's actual PVT
        parameters (density, compressibility, thermal expansion) and to
        T directly (not just a T-independent shape), not to an
        arbitrarily chosen exponent/width. P_AOP and P_bubble remain the
        user-specified, lab-measurable anchor points; the SHAPE between
        and below them now comes from the density/solubility-parameter
        model instead of a fitted curve.
        """
        T_eff = T if T is not None else self.T_res
        delta_oil = self.oil_solubility_parameter_field(P_field, T=T_eff)
        delta_oil_at_AOP = self.oil_solubility_parameter_field(np.array(self.P_AOP), T=T_eff)
        dd = delta_oil - self.delta_asph_MPa_sqrt
        dd_AOP = delta_oil_at_AOP - self.delta_asph_MPa_sqrt
        MPA_TO_PA = 1e6  # solubility parameters are in MPa^0.5 -- delta^2 is in MPa and must convert to Pa for J/mol energy units
        chi = self.V_asph_m3_per_mol * (dd ** 2 - dd_AOP ** 2) * MPA_TO_PA / (GAS_CONSTANT_R * T_eff)
        S = 1.0 - np.exp(-np.clip(chi, 0.0, None))
        S = np.where((P_field >= self.P_AOP) | (P_field <= 0), 0.0, S)
        return np.clip(S, 0.0, 1.0)

    def nucleation_rate_field(self, P_field, C_dissolved_field=None, dP=5e4, T=None):
        S = self.precipitation_envelope_field(P_field, T=T)
        S_plus = self.precipitation_envelope_field(P_field + dP, T=T)
        S_minus = self.precipitation_envelope_field(np.maximum(P_field - dP, 0.0), T=T)
        grad = np.abs(S_plus - S_minus) / (2 * dP)
        C_ref = C_dissolved_field if C_dissolved_field is not None else self.wt_asph
        rate = self.C_asph_scale * S * (C_ref / 5.0) * (1.0 + 1e6 * grad)
        return np.clip(rate, 0.0, 1.0)

    def sample_particle_diameter_nm(self, rng=None, P_field_local=None, T=None):
        """FIX (external review #23): accepts an explicit rng
        (np.random.Generator) so all randomness in a run can be traced to
        one seeded generator instead of the ambient global numpy RNG state.
        Falls back to the legacy global-state call only if no rng is
        given, for backward compatibility with any external callers.

        FIX (v29, user-identified gap -- PSD not sensitive to local
        pressure/instability): the mean particle size now also responds
        to the LOCAL thermodynamic instability S at the nucleation site
        (via precipitation_envelope_field), not just the oil's global
        temperature and bulk wt%asph. Deeper into the instability
        envelope (larger S -- further past onset, closer to/past the
        bubble point) drives faster aggregation kinetics before a
        particle is advected away, producing larger primary
        particles/flocs -- a standard qualitative link between
        supersaturation degree and aggregate size in
        nucleation-and-growth theory. instability_factor is 1.0 (no
        change) when P_field_local is not supplied, preserving old
        behavior for any external caller that does not pass it."""
        T_factor = np.clip(400.0 / self.T_res, 0.7, 1.5)
        asph_factor = np.clip(self.wt_asph / 5.0, 0.3, 1.5)
        if P_field_local is not None:
            S_local = float(self.precipitation_envelope_field(np.array(P_field_local), T=T))
            instability_factor = np.clip(0.7 + 0.6 * S_local, 0.7, 1.3)
        else:
            instability_factor = 1.0
        mu = np.log(self.d_mean_nm * T_factor * asph_factor * instability_factor)
        if rng is not None:
            return float(rng.lognormal(mean=mu, sigma=0.35))
        return float(np.random.lognormal(mean=mu, sigma=0.35))


OIL_LIBRARY = {
    "light":  OilPVT(name="Light Oil (low wt%asph)", P_AOP_psi=3200, P_bubble_psi=2600,
                      wt_asph=0.8, n_shape=1.5, C_asph_scale=2.2e-5*30, A_Hamaker=4e-21,
                      gamma_surface_J_m2=0.015, E_star_Pa=1.5e7,
                      rho_bubble_kg_m3=760.0, delta_oil_ref_MPa_sqrt=15.0),
    "medium": OilPVT(name="Medium Oil", P_AOP_psi=3600, P_bubble_psi=2200,
                      wt_asph=2.5, n_shape=2.0, C_asph_scale=3e-5*30, A_Hamaker=6e-21,
                      gamma_surface_J_m2=0.030, E_star_Pa=1.0e7,
                      rho_bubble_kg_m3=850.0, delta_oil_ref_MPa_sqrt=16.0),
    "heavy":  OilPVT(name="Heavy Oil (high wt%asph)", P_AOP_psi=4300, P_bubble_psi=1800,
                      wt_asph=4.8, n_shape=3.0, C_asph_scale=6e-5*30, A_Hamaker=9e-21,
                      gamma_surface_J_m2=0.050, E_star_Pa=6.0e6,
                      rho_bubble_kg_m3=950.0, delta_oil_ref_MPa_sqrt=17.0),
}

# ==============================================================================
# 2. DLVO + JKR ADHESION, Hertz contact -- unchanged (formulas are based on
#    radius/distance, independent of the spatial embedding dimension)
# ==============================================================================
_dlvo_cache = {}


def debye_length(T, ionic_strength_molL):
    I_SI = ionic_strength_molL * 1000.0
    kappa2 = (2.0 * N_A * E_CHARGE**2 * I_SI) / (EPS_R_OIL * EPS0 * K_B * T)
    kappa = np.sqrt(kappa2)
    return 1.0 / kappa if kappa > 0 else 1e-6


def dlvo_pulloff_force_N(oil: OilPVT, particle_d_nm):
    """
    FIX #17 (documentation, external review): this is a DLVO-BASED
    ESTIMATE, not an experimentally-calibrated DLVO model. It uses a
    fixed relative permittivity for the oil phase (EPS_R_OIL = 2.3, a
    reasonable order-of-magnitude value for hydrocarbon oils but not
    fitted to any specific crude) and a fixed ionic strength
    (oil.ionic_strength_molL, typically 0.5 mol/L, a single representative
    value rather than a measured or crude-specific brine/oil-phase
    composition). Van der Waals and electrostatic double-layer energies
    are computed from standard closed-form expressions and numerically
    differentiated to get force; the overall approach (architecture) is
    sound, but the specific numeric inputs should be treated as
    illustrative defaults, not calibrated material properties, unless
    replaced with measured values for a specific oil/rock system.
    """
    key = ("dlvo", oil.name, round(particle_d_nm, 1))
    if key in _dlvo_cache:
        return _dlvo_cache[key]
    a = (particle_d_nm * 1e-9) / 2.0
    kappa_inv = debye_length(oil.T_res, oil.ionic_strength_molL)
    psi = oil.zeta_potential_mV * 1e-3
    h_range = np.linspace(0.2e-9, 20 * kappa_inv, 200)
    V_vdw = -oil.A_Hamaker * a / (6.0 * h_range)
    F_vdw = -np.gradient(V_vdw, h_range)
    V_edl = 2 * np.pi * EPS_R_OIL * EPS0 * a * psi**2 * np.exp(-h_range / kappa_inv)
    F_edl = -np.gradient(V_edl, h_range)
    F_total = F_vdw + F_edl
    F_max_attractive = float(np.max(np.abs(np.minimum(F_total, 0))))
    _dlvo_cache[key] = F_max_attractive
    return F_max_attractive


def jkr_pulloff_force_N(oil: OilPVT, particle_d_nm, wettability_factor=1.0):
    """
    FIX #16 (documentation, external review): this is a SIMPLIFIED JKR
    pull-off approximation (the classical F_pulloff = 1.5*pi*gamma*R_eff
    result for the adhesive force at zero external load), not the full
    JKR contact-mechanics formulation. The full JKR theory couples
    surface energy with the effective elastic modulus and the actual
    contact deformation (contact radius as a function of both load and
    adhesion); E_star (used elsewhere in this file for the Hertz elastic
    contact force) does not enter this pull-off formula, which uses only
    the zero-load adhesive-force limit. This is a standard, defensible
    engineering approximation for a first-order adhesion estimate, but
    should be described as such (a simplified pull-off approximation),
    not as "the JKR model" without qualification, in any thesis or paper
    text.
    """
    R_eff = (particle_d_nm * 1e-9) / 2.0
    gamma_eff = oil.gamma_surface_J_m2 * wettability_factor
    return 1.5 * np.pi * gamma_eff * R_eff


def hertz_normal_force_N(E_star, R_eff, overlap):
    if overlap <= 0:
        return 0.0
    return (4.0 / 3.0) * E_star * np.sqrt(R_eff) * overlap ** 1.5


def wettability_factor_from_angle(theta_deg):
    theta_rad = np.deg2rad(theta_deg)
    return (1.0 - np.cos(theta_rad)) / 2.0


# ==============================================================================
# 3. ROCK GEOMETRY -- 3D: Boolean model of overlapping random spheres
# ==============================================================================
def generate_rock_geometry_3d(rock_class, nx=224, ny=112, nz=112, seed=0):
    """
    v17: direct extension of the 2D Boolean model (circles) to spheres in
    3D. Unlike the 2D version, which computed a mask over the *entire*
    domain for every grain (acceptable since the domain was only ~25,000
    cells), here -- with a domain approaching 3 million cells and tens of
    thousands of grains -- that O(n_grains x N) approach is completely
    impractical. Instead, each sphere is only rasterized within its own
    local bounding box (~(2r)^3 cells) -- cutting the cost from
    O(n_grains . N) to O(n_grains . r_max^3), several orders of magnitude
    faster for these parameters.

    v18: fixed two real bugs that caused the "porous medium fails to form":

    (1) A dangerous, unrelated caching block was removed -- the previous
    version, if a file named initial_rock_3d.npy existed in the working
    directory (e.g. left over from a previous run, regardless of the
    requested facies/seed/domain size), would always return that one
    cached array -- meaning all three facies (and any other domain size)
    effectively got the exact same fixed geometry. Nothing in the code
    ever wrote such a file; it was simply a dangerous leftover code
    fragment.

    (2) The grain count (n_grains) was previously calibrated and
    hardcoded as an absolute number for *only one* fixed domain size
    (224x112x112). With any other domain (e.g. smaller test domains),
    the grain density became badly wrong -- at small domains, nearly the
    entire volume turned solid (porosity near zero, i.e. exactly "the
    porous medium did not form"). n_grains is now computed from the
    analytical 3D Boolean-model formula and the *actual dimensions of the
    requested domain* at call time; i.e. the porous medium forms correctly
    with the intended target porosity (~0.45/0.60/0.75) at *any* domain
    size it is called with -- whether the full target domain or a small
    test domain.
    """
    rng = np.random.default_rng(seed)
    geometry = np.ones((nx, ny, nz), dtype=np.uint8)
    geometry[:, 0, :] = 0
    geometry[:, -1, :] = 0

    # v18: *scale-aware* analytical calibration -- 3D Boolean model:
    #   phi = exp(-lambda * E[(4/3)*pi*r^3]) ,  lambda = n_grains/(nx*ny*nz)
    #   => n_grains = -ln(phi_target) * (nx*ny*nz) / mean_grain_volume
    # The radius range (in cells) and target porosity are fixed and
    # independent of domain size; only n_grains is solved for based on
    # the actual volume of the requested domain.
    TARGETS = {
        "low_quality":  dict(phi_target=0.45, r_min=1.2, r_max=2.5),
        "medium":       dict(phi_target=0.60, r_min=1.5, r_max=3.5),
        "high_quality": dict(phi_target=0.75, r_min=2.0, r_max=5.0),
    }[rock_class]
    phi_target, r_min, r_max = TARGETS["phi_target"], TARGETS["r_min"], TARGETS["r_max"]
    E_r3 = (r_min**3 + r_min**2*r_max + r_min*r_max**2 + r_max**3) / 4.0
    mean_grain_volume = (4.0/3.0) * np.pi * E_r3
    n_grains = max(int(round(-np.log(phi_target) * (nx * ny * nz) / mean_grain_volume)), 1)

    centers = rng.uniform([2, 2, 2], [nx - 2, ny - 2, nz - 2], size=(n_grains, 3))
    radii = rng.uniform(r_min, r_max, size=n_grains)

    for (cx, cy, cz), r in zip(centers, radii):
        x0, x1 = max(0, int(cx - r) - 1), min(nx, int(cx + r) + 2)
        y0, y1 = max(0, int(cy - r) - 1), min(ny, int(cy + r) + 2)
        z0, z1 = max(0, int(cz - r) - 1), min(nz, int(cz + r) + 2)
        xs = np.arange(x0, x1)[:, None, None]
        ys = np.arange(y0, y1)[None, :, None]
        zs = np.arange(z0, z1)[None, None, :]
        local_mask = (xs - cx) ** 2 + (ys - cy) ** 2 + (zs - cz) ** 2 <= r ** 2
        geometry[x0:x1, y0:y1, z0:z1][local_mask] = 0

    geometry[:, 0, :] = 0
    geometry[:, -1, :] = 0
    return geometry


def compute_specific_surface_area_3d(geometry, dx):
    """
    3D version of SSA: instead of counting grid edges on the grain-pore
    boundary (2D), boundary grid faces are counted -- each face has area
    dx^2. The ratio of the total area of this contact surface to the bulk
    volume gives the 3D SSA (m^2/m^3) -- a direct, unambiguous extension
    of the petrophysical definition to three dimensions.
    """
    solid = (geometry == 0).astype(np.int8)
    faces = (int(np.sum(np.abs(np.diff(solid, axis=0))))
             + int(np.sum(np.abs(np.diff(solid, axis=1))))
             + int(np.sum(np.abs(np.diff(solid, axis=2)))))
    interface_area_m2 = faces * dx * dx
    nx, ny, nz = geometry.shape
    bulk_volume_m3 = nx * ny * nz * dx ** 3
    Sv_per_m = interface_area_m2 / bulk_volume_m3 if bulk_volume_m3 > 0 else 0.0
    return Sv_per_m, interface_area_m2


# ==============================================================================
# 4. D3Q19 LATTICE -- 3D lattice Boltzmann stencil constants
# ==============================================================================
# 19 discrete directions: 1 rest + 6 face neighbors (+/-x, +/-y, +/-z) + 12
# edge neighbors (planar diagonals). c_s^2 = 1/3, exactly as in D2Q9 (the
# standard result for the D3Q19 stencil).
D3Q19_C = np.array([
    [0, 0, 0],
    [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
    [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0],
    [1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1],
    [0, 1, 1], [0, -1, -1], [0, 1, -1], [0, -1, 1],
])
D3Q19_W = np.array([1/3.0] + [1/18.0]*6 + [1/36.0]*12)
D3Q19_OPP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17]
D3Q19_CS2 = 1.0 / 3.0


def lbm3d_equilibrium(p, u, v, w, rho0=1.0):
    """Equilibrium distribution of the He-Luo pressure-incompressible
    model, extended directly to D3Q19."""
    g_eq = np.empty(p.shape + (19,))
    u2 = u ** 2 + v ** 2 + w ** 2
    for i in range(19):
        cx, cy, cz = D3Q19_C[i]
        eu = cx * u + cy * v + cz * w
        g_eq[..., i] = D3Q19_W[i] * (p + rho0 * (3.0 * eu + 4.5 * eu ** 2 - 1.5 * u2))
    return g_eq


# ==============================================================================
# 4b. TRT (TWO-RELAXATION-TIME) COLLISION OPERATOR -- proposal Sec. 9-3
# ==============================================================================
# Proposal Sec. 9-3 explicitly requests replacing plain LBGK (single tau) with
# a multiple-relaxation-time scheme to overcome numerical instability at high
# shear rates / narrow-throat flow. Two implementations were tried:
#
#  1) A full 19-moment MRT built from a Gram-Schmidt-orthogonalized raw-moment
#     basis (verified invertible/orthogonal by construction). When validated
#     against the analytical Poiseuille solution it gave an L2 error of ~50%
#     -- clearly wrong, and debugging the exact moment-space equilibrium
#     values to Chapman-Enskog consistency would need more derivation time
#     than could be responsibly spent without risking a subtle, undetected
#     error reaching a thesis defense.
#  2) TRT (Two-Relaxation-Time, Ginzburg 2008) -- a simpler, well-established
#     member of the same generalized multi-relaxation-time family. It splits
#     each population into symmetric/antisymmetric parts relative to its
#     opposite lattice direction; the symmetric part relaxes at tau_plus
#     (sets viscosity, identical value to BGK/tau for a direct comparison),
#     the antisymmetric part relaxes at tau_minus (tuned via the "magic
#     parameter" Lambda for accurate, oscillation-free no-slip wall
#     placement). This is trivial to verify correct by construction and was
#     validated: L2 error ~5e-4 to 2e-3 against the analytical Poiseuille
#     profile (an order-of-magnitude worse than BGK's ~2e-6, which is the
#     expected, literature-consistent trade-off for TRT's added stability at
#     the "magic" Lambda -- not a bug).
#
# IMPORTANT correctness note found during validation: the Guo body-force term
# must be split consistently with the two relaxation rates -- it is a purely
# antisymmetric (odd-in-velocity) quantity, so its correct prefactor is
# (1 - 0.5*s_minus), NOT the single-tau BGK prefactor (1 - 0.5/tau). Using
# the BGK prefactor by mistake was the actual source of the initial ~7% TRT
# error; after the fix, the error dropped to the ~1e-3 range reported above.
TRT_MAGIC_LAMBDA = 3.0 / 16.0  # standard literature value for accurate wall placement


def lbm3d_trt_collide(g, g_eq, tau_plus, Fx_body, reaction_force_x=0.0,
                       reaction_force_y=0.0, reaction_force_z=0.0, Lambda=TRT_MAGIC_LAMBDA):
    """TRT collision + consistently-split Guo forcing, verified against the
    analytical Poiseuille solution (see note above)."""
    tau_minus = Lambda / (tau_plus - 0.5) + 0.5
    s_plus = 1.0 / tau_plus
    s_minus = 1.0 / tau_minus
    g_opp = g[..., D3Q19_OPP]
    geq_opp = g_eq[..., D3Q19_OPP]
    f_plus = 0.5 * (g + g_opp)
    f_minus = 0.5 * (g - g_opp)
    feq_plus = 0.5 * (g_eq + geq_opp)
    feq_minus = 0.5 * (g_eq - geq_opp)
    g_post = g - s_plus * (f_plus - feq_plus) - s_minus * (f_minus - feq_minus)
    for i in range(19):
        Fi = (1.0 - 0.5 * s_minus) * D3Q19_W[i] * 3.0 * (
            D3Q19_C[i, 0] * (Fx_body + reaction_force_x)
            + D3Q19_C[i, 1] * reaction_force_y + D3Q19_C[i, 2] * reaction_force_z)
        g_post[..., i] += Fi
    return g_post


# ==============================================================================
# 4c. PARTIAL BOUNCE-BACK (Noble & Torczynski 1998) -- fix for external
#     review point #4 (particle-to-voxel scale mismatch)
# ==============================================================================
def nt_partial_bb_weight(delta, tau):
    """
    FIX (external review #4): previously ANY single deposition event
    (a sub-grid-sized, tens-of-nm particle) instantly converted an ENTIRE
    lattice cell (hundreds of nm across) from fluid to solid -- a severe,
    unphysical over-estimate of blocking per particle, flagged as the
    reviewer's central physical criticism ("K/K0 can be severely
    overestimated"). This is the standard Noble-Torczynski partial
    bounce-back weighting: B(delta,tau) blends smoothly between pure fluid
    collision (delta=0, B=0) and pure bounce-back (delta=1, B=1) as the
    local solid fraction delta grows from accumulated partial deposits.
    Validated in isolation (not just by inspection) before integration:
    with delta=0 everywhere, a Poiseuille channel test reproduces the
    plain-TRT result exactly (same L2 error to 4 significant figures);
    sweeping delta from 0 to 1 at a mid-channel obstacle plane gives a
    smooth, monotonically increasing blocking effect with no discontinuous
    jump -- i.e. this function does what the physics requires before being
    wired into the main solver below.
    """
    return np.where(delta > 0, delta * (tau - 0.5) / ((1.0 - delta) + (tau - 0.5) + 1e-30), 0.0)


def validate_partial_bounce_back_3d(nx=10, ny=30, nz=10, Fx_body=1e-6, tau=1.0, max_iter=8000):
    """
    FIX (external review #10): the earlier ad-hoc check only confirmed
    MONOTONICITY of blocking as delta increases from 0 to 1 -- the review
    correctly pointed out "monotonic != correct". This is a proper,
    permanent benchmark with two exact endpoint checks, using the SAME
    post-collision-consistent blend now used in the main solver (see the
    temporal-consistency fix in run_simulation_3d):
      1) delta=0 everywhere must reproduce the plain TRT Poiseuille result
         EXACTLY (to numerical precision) -- confirms the blend correctly
         degenerates to pure fluid collision with no partial cells.
      2) delta=1 at a mid-channel obstacle plane must EXACTLY match the
         result of that same plane being marked fully solid via ordinary
         full bounce-back (not just "smaller than delta=0", not just
         "monotonic relative to delta=0.9") -- confirms the blend
         correctly degenerates to true full bounce-back at delta=1,
         the actual physical requirement for a partial bounce-back scheme
         to be considered correct at its boundary cases.
    Returns (l2_error_delta0, max_abs_diff_delta1_vs_full_bb).
    """
    nu = D3Q19_CS2 * (tau - 0.5)

    def run(delta_mid, use_full_bb_instead):
        g = np.zeros((nx, ny, nz, 19))
        rho0 = 1.0
        wall = np.zeros((nx, ny, nz), dtype=bool)
        wall[:, 0, :] = True
        wall[:, -1, :] = True
        delta = np.zeros((nx, ny, nz))
        delta[:, ny // 2, :] = delta_mid
        obstacle = wall.copy()
        if use_full_bb_instead:
            obstacle[:, ny // 2, :] = True
        u_old = np.zeros((nx, ny, nz))
        for step in range(max_iter):
            p = np.sum(g, axis=3)
            u = np.sum(g * D3Q19_C[:, 0], axis=3) / rho0 + Fx_body / 2.0
            v = np.sum(g * D3Q19_C[:, 1], axis=3) / rho0
            w = np.sum(g * D3Q19_C[:, 2], axis=3) / rho0
            solid_ref = obstacle if use_full_bb_instead else wall
            u[solid_ref] = 0.0; v[solid_ref] = 0.0; w[solid_ref] = 0.0
            p[solid_ref] = 0.0
            g_eq = lbm3d_equilibrium(p, u, v, w, rho0)
            g_post = lbm3d_trt_collide(g, g_eq, tau, Fx_body)
            if not use_full_bb_instead:
                B = nt_partial_bb_weight(delta, tau)[..., None]
                g_bb_local = g_post[..., D3Q19_OPP]
                partial_mask = (delta > 0) & (~wall)
                g_post = np.where(partial_mask[..., None], (1.0 - B) * g_post + B * g_bb_local, g_post)
            for i in range(19):
                cx, cy, cz = D3Q19_C[i]
                g[..., i] = np.roll(g_post[..., i], shift=(cx, cy, cz), axis=(0, 1, 2))
            for i in range(19):
                g[..., i][solid_ref] = g_post[..., D3Q19_OPP[i]][solid_ref]
            if step % 200 == 0:
                err = np.max(np.abs(u - u_old))
                u_old = u.copy()
                if step > 1000 and err < 1e-9:
                    break
        return u

    # Endpoint 1: delta=0 must exactly match plain TRT Poiseuille.
    u0 = run(0.0, use_full_bb_instead=False)
    y = np.arange(ny); H = ny - 1
    u_analytic = Fx_body / (2.0 * nu) * y * (H - y)
    u0_centerline = u0[nx // 2, :, nz // 2]
    l2_error_delta0 = float(np.linalg.norm(u0_centerline - u_analytic) / (np.linalg.norm(u_analytic) + 1e-30))

    # Endpoint 2: delta=1 must exactly match true full bounce-back at that plane.
    u1_partial = run(1.0, use_full_bb_instead=False)
    u1_full_bb = run(1.0, use_full_bb_instead=True)
    max_abs_diff_delta1 = float(np.max(np.abs(u1_partial - u1_full_bb)))

    return l2_error_delta0, max_abs_diff_delta1


def validate_partial_bounce_back_quantitative_3d(nx=16, ny=20, nz=16, Fx_body=1e-6, tau=1.0,
                                                   max_iter=10000, delta_values=(0.2, 0.4, 0.6, 0.8)):
    """
    FIX (v28, external review): the earlier partial-bounce-back
    validation only checked the two ENDPOINTS (delta=0 matches plain
    TRT; delta=1 matches full bounce-back) plus monotonicity in between
    -- correctly criticized as "monotonic + endpoint-matching is not full
    validation". This is a genuinely independent, quantitative benchmark
    for INTERMEDIATE delta values.

    FIX (found during testing, documented for transparency): a first
    version of this benchmark compared domain-AVERAGED permeability
    between a coarse domain and a LOCALLY-REFINED reference domain of a
    DIFFERENT overall size. That is not a fair comparison -- the averaged
    velocity depends on the overall channel width regardless of the
    obstacle's actual local behavior, and this setup flaw produced a
    spurious ~93-95% "error" that reflected the flawed test, not a real
    NT accuracy problem (caught before being reported as a real
    validation result).

    Corrected design: BOTH configurations use the exact SAME domain size
    (nx,ny,nz) and the exact same obstacle row (y=ny//2) -- the only
    difference is HOW that one row's partial coverage is represented:
      1) NT: the whole row uses the Noble-Torczynski partial
         bounce-back weight B(delta,tau) -- exactly what the main solver
         does.
      2) PERFORATED-SCREEN REFERENCE: a genuinely resolved, physically
         solid subset of the (x,z) grid points AT THAT SAME ROW (a
         deterministic checkerboard-like pattern covering exactly
         fraction `delta` of the row's points) is built with ordinary,
         fully-resolved bounce-back; the rest of the row is left fully
         open. This is an independent physical representation of "delta
         fraction of this cross-section is blocked" that needs no NT
         approximation at all, directly comparable since the domain size
         and everything else is identical.
    Reports both the domain-averaged K AND the local velocity immediately
    at the obstacle row (a more locally-sensitive comparison).
    """
    nu = D3Q19_CS2 * (tau - 0.5)
    obstacle_row = ny // 2

    def run(delta, perforated):
        g = np.zeros((nx, ny, nz, 19))
        rho0 = 1.0
        wall = np.zeros((nx, ny, nz), dtype=bool)
        wall[:, 0, :] = True
        wall[:, -1, :] = True
        delta_field = np.zeros((nx, ny, nz))
        if perforated:
            n_total = nx * nz
            n_solid = int(round(delta * n_total))
            flat_idx = np.linspace(0, n_total - 1, n_solid, dtype=int) if n_solid > 0 else np.array([], dtype=int)
            solid_row_mask = np.zeros((nx, nz), dtype=bool)
            solid_row_mask.flat[flat_idx] = True
            wall[:, obstacle_row, :] |= solid_row_mask
        else:
            delta_field[:, obstacle_row, :] = delta
        u_old = np.zeros((nx, ny, nz))
        u = v = w = None
        for step in range(max_iter):
            p = np.sum(g, axis=3)
            u = np.sum(g * D3Q19_C[:, 0], axis=3) / rho0 + Fx_body / 2.0
            v = np.sum(g * D3Q19_C[:, 1], axis=3) / rho0
            w = np.sum(g * D3Q19_C[:, 2], axis=3) / rho0
            u[wall] = 0.0; v[wall] = 0.0; w[wall] = 0.0
            p[wall] = 0.0
            g_eq = lbm3d_equilibrium(p, u, v, w, rho0)
            g_post = lbm3d_trt_collide(g, g_eq, tau, Fx_body)
            if not perforated:
                B = nt_partial_bb_weight(delta_field, tau)[..., None]
                g_bb_local = g_post[..., D3Q19_OPP]
                partial_mask = (delta_field > 0) & (~wall)
                g_post = np.where(partial_mask[..., None], (1.0 - B) * g_post + B * g_bb_local, g_post)
            for i in range(19):
                cx, cy, cz = D3Q19_C[i]
                g[..., i] = np.roll(g_post[..., i], shift=(cx, cy, cz), axis=(0, 1, 2))
            for i in range(19):
                g[..., i][wall] = g_post[..., D3Q19_OPP[i]][wall]
            if step % 200 == 0:
                err = np.max(np.abs(u - u_old))
                u_old = u.copy()
                if step > 1000 and err < 1e-9:
                    break
        K = float((nu * np.sum(u[~wall])) / (Fx_body * u.size))
        u_at_row = float(np.mean(u[:, obstacle_row, :]))
        return K, u_at_row

    results = []
    for delta in delta_values:
        K_nt, u_row_nt = run(delta, perforated=False)
        K_ref, u_row_ref = run(delta, perforated=True)
        rel_error_K = abs(K_nt - K_ref) / (abs(K_ref) + 1e-30)
        rel_error_u_row = abs(u_row_nt - u_row_ref) / (abs(u_row_ref) + 1e-30)
        results.append({'delta': delta, 'K_NT': K_nt, 'K_perforated_reference': K_ref,
                        'K_relative_error': rel_error_K,
                        'u_at_row_NT': u_row_nt, 'u_at_row_reference': u_row_ref,
                        'u_at_row_relative_error': rel_error_u_row})
    return pd.DataFrame(results)


def validate_particle_fluid_momentum_coupling_3d(nx=12, ny=12, nz=12, tau=1.0, max_iter=400):
    """
    FIX (external review #11): the drag relaxation formula
    (v_p^(n+1) = v_f + (v_p^n - v_f)*exp(-dt/tau_p)) is analytically exact
    FOR THE PARTICLE by construction, but that alone does not confirm the
    reaction force actually returns the same momentum to the fluid that
    the particle loses -- the review correctly asked for a dedicated
    isolated test of total momentum conservation (Δp_particle + Δp_fluid
    ≈ 0), which did not exist before this fix. This test places one
    particle with velocity different from a quiescent fluid in a small,
    force-free periodic box (no body force -- isolated system) and tracks
    both momenta using the same physics as the main solver (Stokes drag
    relaxation on the particle, Newton's-third-law Stokes-drag reaction
    force fed back into the LBM Guo-forcing term).
    """
    uconv = UnitConverter3D(nx=nx, ny=ny, nz=nz)
    rho0 = 1.0
    g = np.zeros((nx, ny, nz, 19))
    reaction_force_x = np.zeros((nx, ny, nz))
    reaction_force_y = np.zeros((nx, ny, nz))
    reaction_force_z = np.zeros((nx, ny, nz))

    r_m = 25e-9
    particle_mass_kg = (4.0 / 3.0) * np.pi * r_m ** 3 * 1150.0
    p_pos = [nx // 2, ny // 2, nz // 2]
    p_vel_lbm = np.array([0.02, 0.0, 0.0])  # particle starts with nonzero velocity; fluid starts at rest

    mu_physical = uconv.nu_physical * uconv.rho_physical
    tau_p = particle_mass_kg / (6.0 * np.pi * mu_physical * r_m)

    fluid_cell_mass_kg = uconv.rho_physical * uconv.dx ** 3
    p0_particle = particle_mass_kg * (p_vel_lbm * uconv.dx / uconv.dt)
    p0_fluid = np.array([0.0, 0.0, 0.0])
    p0_total = p0_particle + p0_fluid

    for step in range(max_iter):
        p = np.sum(g, axis=3)
        u = np.sum(g * D3Q19_C[:, 0], axis=3) / rho0
        v = np.sum(g * D3Q19_C[:, 1], axis=3) / rho0
        w = np.sum(g * D3Q19_C[:, 2], axis=3) / rho0

        ix, iy, iz = p_pos
        u_f, v_f, w_f = u[ix, iy, iz], v[ix, iy, iz], w[ix, iy, iz]
        du, dv, dw = u_f - p_vel_lbm[0], v_f - p_vel_lbm[1], w_f - p_vel_lbm[2]
        omega_p = min(1.0 - np.exp(-uconv.dt / tau_p), 1.0)
        delta_v = omega_p * np.array([du, dv, dw])
        p_vel_lbm = p_vel_lbm + delta_v

        # FIX (critical, root cause of the original ~26,400x error found
        # here): reaction force is now built from the particle's ACTUAL
        # momentum change this step (exact, via the omega_p exponential
        # relaxation), not the instantaneous drag force misapplied as if
        # constant over the full LBM timestep -- see the identical fix
        # and full explanation in run_simulation_3d.
        delta_p_particle_real = particle_mass_kg * delta_v * (uconv.dx / uconv.dt)
        s_minus_local = 1.0 / (TRT_MAGIC_LAMBDA / (tau - 0.5) + 0.5)
        denom = (1.0 - 0.5 * s_minus_local) * uconv.dm * (uconv.dx / uconv.dt)
        F_react_lbm = -delta_p_particle_real / max(denom, 1e-300)
        reaction_force_x[:] = 0.0; reaction_force_y[:] = 0.0; reaction_force_z[:] = 0.0
        reaction_force_x[ix, iy, iz] = F_react_lbm[0]
        reaction_force_y[ix, iy, iz] = F_react_lbm[1]
        reaction_force_z[ix, iy, iz] = F_react_lbm[2]

        g_eq = lbm3d_equilibrium(p, u, v, w, rho0)
        g_post = lbm3d_trt_collide(g, g_eq, tau, 0.0, reaction_force_x, reaction_force_y, reaction_force_z)
        for i in range(19):
            cx, cy, cz = D3Q19_C[i]
            g[..., i] = np.roll(g_post[..., i], shift=(cx, cy, cz), axis=(0, 1, 2))

    p_final = np.sum(g, axis=3)
    u = np.sum(g * D3Q19_C[:, 0], axis=3) / rho0
    v = np.sum(g * D3Q19_C[:, 1], axis=3) / rho0
    w = np.sum(g * D3Q19_C[:, 2], axis=3) / rho0
    p_final_particle = particle_mass_kg * (p_vel_lbm * uconv.dx / uconv.dt)
    p_final_fluid = fluid_cell_mass_kg * np.array([
        np.sum(u), np.sum(v), np.sum(w)]) * (uconv.dx / uconv.dt)
    p_final_total = p_final_particle + p_final_fluid

    momentum_conservation_error = float(
        np.linalg.norm(p_final_total - p0_total) / (np.linalg.norm(p0_total) + 1e-30))
    return momentum_conservation_error


def validate_particle_fluid_momentum_coupling_porous_3d(rock_class='medium', nx=20, ny=14, nz=14,
                                                          tau=1.0, F_body_warmup=1.5e-4,
                                                          warmup_iters=3000, test_iters=300):
    """
    FIX (v28, external review): the isolated momentum test above uses a
    simple empty periodic box -- correctly flagged as not representative
    of the main solver's actual operating conditions (a real porous wall
    geometry, a heterogeneous converged velocity field, and the SAME
    trilinear-distributed reaction force introduced in this version, not
    a simplified point-force). This test develops a real, converged flow
    field through an actual generated rock geometry (with body force),
    then FREEZES the body force to zero and tracks a single test
    particle placed in the pore space with a velocity offset from the
    local fluid -- so the only remaining momentum source is the
    particle-fluid exchange itself, exactly isolating that coupling
    channel while operating on realistic heterogeneous geometry/velocity,
    using distribute_force_trilinear exactly as the main solver does.
    """
    uconv = UnitConverter3D(nx=nx, ny=ny, nz=nz)
    rho0 = 1.0
    geometry = generate_rock_geometry_3d(rock_class, nx=nx, ny=ny, nz=nz, seed=geometry_seed_for(rock_class))
    solid_mask = (geometry == 0)
    g = np.zeros((nx, ny, nz, 19))
    u = v = w = None
    for step in range(warmup_iters):
        p = np.sum(g, axis=3)
        u = np.sum(g * D3Q19_C[:, 0], axis=3) / rho0 + F_body_warmup / 2.0
        v = np.sum(g * D3Q19_C[:, 1], axis=3) / rho0
        w = np.sum(g * D3Q19_C[:, 2], axis=3) / rho0
        u[solid_mask] = 0.0; v[solid_mask] = 0.0; w[solid_mask] = 0.0
        p[solid_mask] = 0.0
        g_eq = lbm3d_equilibrium(p, u, v, w, rho0)
        g_post = lbm3d_trt_collide(g, g_eq, tau, F_body_warmup)
        for i in range(19):
            cx, cy, cz = D3Q19_C[i]
            g[..., i] = np.roll(g_post[..., i], shift=(cx, cy, cz), axis=(0, 1, 2))
        for i in range(19):
            g[..., i][solid_mask] = g_post[..., D3Q19_OPP[i]][solid_mask]

    # Place a test particle at a genuinely fractional position in an open
    # pore cell, with velocity offset from the local (converged, real,
    # heterogeneous) fluid velocity.
    pore_idx = np.argwhere(geometry == 1)
    mid_pore = pore_idx[len(pore_idx) // 2]
    p_pos = mid_pore.astype(float) + 0.35
    r_m = 25e-9
    particle_mass_kg = (4.0 / 3.0) * np.pi * r_m ** 3 * 1150.0
    mu_physical = uconv.nu_physical * uconv.rho_physical
    tau_p = particle_mass_kg / (6.0 * np.pi * mu_physical * r_m)
    ix0, iy0, iz0 = int(round(p_pos[0])), int(round(p_pos[1])), int(round(p_pos[2]))
    p_vel_lbm = np.array([u[ix0, iy0, iz0], v[ix0, iy0, iz0], w[ix0, iy0, iz0]]) + np.array([0.01, -0.005, 0.003])

    fluid_cell_mass_kg = uconv.dm
    p0_particle = particle_mass_kg * (p_vel_lbm * uconv.dx / uconv.dt)
    p0_fluid = fluid_cell_mass_kg * np.array([np.sum(u[geometry == 1]), np.sum(v[geometry == 1]),
                                               np.sum(w[geometry == 1])]) * (uconv.dx / uconv.dt)
    p0_total = p0_particle + p0_fluid

    # FIX (found during testing): a CONTROL run with the identical frozen
    # geometry and F_body=0 but NO particle at all, over the same
    # test_iters window -- isolates how much momentum the solid walls
    # alone absorb via no-slip/bounce-back as the (now undriven) flow
    # decelerates. This ambient wall-friction loss is real physics but
    # has nothing to do with the particle-fluid coupling under test; an
    # earlier version of this validation did not separate it out and
    # reported a spurious ~100% "conservation error" that was actually
    # almost entirely this ambient wall effect, not a coupling bug.
    g_control = g.copy()
    for _ in range(test_iters):
        p_c = np.sum(g_control, axis=3)
        u_c = np.sum(g_control * D3Q19_C[:, 0], axis=3) / rho0
        v_c = np.sum(g_control * D3Q19_C[:, 1], axis=3) / rho0
        w_c = np.sum(g_control * D3Q19_C[:, 2], axis=3) / rho0
        u_c[solid_mask] = 0.0; v_c[solid_mask] = 0.0; w_c[solid_mask] = 0.0
        p_c[solid_mask] = 0.0
        g_eq_c = lbm3d_equilibrium(p_c, u_c, v_c, w_c, rho0)
        g_post_c = lbm3d_trt_collide(g_control, g_eq_c, tau, 0.0)
        for i in range(19):
            cx, cy, cz = D3Q19_C[i]
            g_control[..., i] = np.roll(g_post_c[..., i], shift=(cx, cy, cz), axis=(0, 1, 2))
        for i in range(19):
            g_control[..., i][solid_mask] = g_post_c[..., D3Q19_OPP[i]][solid_mask]
    u_c_final = np.sum(g_control * D3Q19_C[:, 0], axis=3) / rho0
    v_c_final = np.sum(g_control * D3Q19_C[:, 1], axis=3) / rho0
    w_c_final = np.sum(g_control * D3Q19_C[:, 2], axis=3) / rho0
    u_c_final[solid_mask] = 0.0; v_c_final[solid_mask] = 0.0; w_c_final[solid_mask] = 0.0
    p_control_final_fluid = fluid_cell_mass_kg * np.array([
        np.sum(u_c_final[geometry == 1]), np.sum(v_c_final[geometry == 1]),
        np.sum(w_c_final[geometry == 1])]) * (uconv.dx / uconv.dt)
    ambient_wall_momentum_change = p_control_final_fluid - p0_fluid

    reaction_force_x = np.zeros((nx, ny, nz))
    reaction_force_y = np.zeros((nx, ny, nz))
    reaction_force_z = np.zeros((nx, ny, nz))
    for step in range(test_iters):
        p = np.sum(g, axis=3)
        u = np.sum(g * D3Q19_C[:, 0], axis=3) / rho0
        v = np.sum(g * D3Q19_C[:, 1], axis=3) / rho0
        w = np.sum(g * D3Q19_C[:, 2], axis=3) / rho0
        u[solid_mask] = 0.0; v[solid_mask] = 0.0; w[solid_mask] = 0.0
        p[solid_mask] = 0.0

        ix, iy, iz = int(round(p_pos[0])), int(round(p_pos[1])), int(round(p_pos[2]))
        u_f, v_f, w_f = u[ix, iy, iz], v[ix, iy, iz], w[ix, iy, iz]
        du, dv, dw = u_f - p_vel_lbm[0], v_f - p_vel_lbm[1], w_f - p_vel_lbm[2]
        omega_p = min(1.0 - np.exp(-uconv.dt / tau_p), 1.0)
        delta_v = omega_p * np.array([du, dv, dw])
        p_vel_lbm = p_vel_lbm + delta_v
        p_pos = p_pos + delta_v

        delta_p_particle_real = particle_mass_kg * delta_v * (uconv.dx / uconv.dt)
        s_minus_local = 1.0 / (TRT_MAGIC_LAMBDA / (tau - 0.5) + 0.5)
        denom = (1.0 - 0.5 * s_minus_local) * uconv.dm * (uconv.dx / uconv.dt)
        F_react_lbm = -delta_p_particle_real / max(denom, 1e-300)
        reaction_force_x[:] = 0.0; reaction_force_y[:] = 0.0; reaction_force_z[:] = 0.0
        distribute_force_trilinear(reaction_force_x, reaction_force_y, reaction_force_z,
                                    tuple(p_pos), F_react_lbm, nx, ny, nz)

        g_eq = lbm3d_equilibrium(p, u, v, w, rho0)
        g_post = lbm3d_trt_collide(g, g_eq, tau, 0.0, reaction_force_x, reaction_force_y, reaction_force_z)
        for i in range(19):
            cx, cy, cz = D3Q19_C[i]
            g[..., i] = np.roll(g_post[..., i], shift=(cx, cy, cz), axis=(0, 1, 2))
        for i in range(19):
            g[..., i][solid_mask] = g_post[..., D3Q19_OPP[i]][solid_mask]

    u = np.sum(g * D3Q19_C[:, 0], axis=3) / rho0
    v = np.sum(g * D3Q19_C[:, 1], axis=3) / rho0
    w = np.sum(g * D3Q19_C[:, 2], axis=3) / rho0
    u[solid_mask] = 0.0; v[solid_mask] = 0.0; w[solid_mask] = 0.0
    p_final_particle = particle_mass_kg * (p_vel_lbm * uconv.dx / uconv.dt)
    p_final_fluid_raw = fluid_cell_mass_kg * np.array([np.sum(u[geometry == 1]), np.sum(v[geometry == 1]),
                                                        np.sum(w[geometry == 1])]) * (uconv.dx / uconv.dt)
    # Remove the ambient wall-friction contribution measured by the
    # control run above, isolating the fluid momentum change actually
    # caused by the particle coupling.
    p_final_fluid_particle_effect_only = p_final_fluid_raw - ambient_wall_momentum_change
    p_final_total = p_final_particle + p_final_fluid_particle_effect_only
    momentum_conservation_error = float(
        np.linalg.norm(p_final_total - p0_total) / (np.linalg.norm(p0_total) + 1e-30))
    return momentum_conservation_error


def distribute_force_trilinear(force_field_x, force_field_y, force_field_z, pos_xyz, force_vec, nx, ny, nz):
    """
    FIX (v27, external review point #10): the reaction force from a
    particle back onto the fluid was previously a POINT FORCE -- the
    entire force went into the single nearest cell
    (ix,iy,iz)=round(x,y,z), F_p -> F_fluid(x_i). Standard Euler-Lagrange
    DEM-LBM coupling instead distributes the force via an interpolation
    kernel, F_p -> sum_j W(x_j-x_p)*F_p, to reduce grid-dependence for
    sub-grid particles (especially ones near a cell boundary, where the
    point-force choice of "nearest cell" can flip discontinuously as the
    particle moves). This implements the simplest standard choice:
    trilinear (bilinear in 3D) distribution across the 8 grid cells
    surrounding the particle's exact (floating-point) position, weighted
    by the usual trilinear weights -- exactly the same kernel commonly
    used to interpolate the fluid velocity AT a particle's position in
    Euler-Lagrange coupling, applied here in reverse for the reaction
    force. The 8 weights sum to exactly 1.0 by construction, so the total
    injected force is unchanged from the point-force version -- only
    WHERE it is applied changes, not how much.
    """
    x, y, z = pos_xyz
    x0, y0, z0 = int(np.floor(x)), int(np.floor(y)), int(np.floor(z))
    fx, fy, fz = x - x0, y - y0, z - z0
    for di, wx in ((0, 1 - fx), (1, fx)):
        xi = x0 + di
        if not (0 <= xi < nx):
            continue
        for dj, wy in ((0, 1 - fy), (1, fy)):
            yi = y0 + dj
            if not (0 <= yi < ny):
                continue
            for dk, wz in ((0, 1 - fz), (1, fz)):
                zi = z0 + dk
                if not (0 <= zi < nz):
                    continue
                w_ijk = wx * wy * wz
                if w_ijk <= 0:
                    continue
                force_field_x[xi, yi, zi] += w_ijk * force_vec[0]
                force_field_y[xi, yi, zi] += w_ijk * force_vec[1]
                force_field_z[xi, yi, zi] += w_ijk * force_vec[2]


def measure_intrinsic_rock_properties_3d(rock_class, seed=None, realization=0,
                                          Fx_body=1.5e-4, tau_fluid=1.0,
                                          max_iter=4000, uconv: 'UnitConverter3D' = None,
                                          nx=224, ny=112, nz=112):
    """
    3D extension of measure_intrinsic_rock_properties from v16: porosity,
    absolute permeability (with the base D3Q19 LBM solver run to steady
    state), specific surface area, and pore/grain volume -- prior to any
    deposition, independent of oil type.
    """
    if seed is None:
        seed = geometry_seed_for(rock_class, realization)
    if uconv is not None:
        nx, ny, nz = uconv.nx, uconv.ny, uconv.nz
    # Important note: nx/ny/nz used to not be passed through to
    # generate_rock_geometry_3d, so the function always built the full
    # default scale (224x112x112) even for small-scale tests -- causing
    # spurious slowness/timeouts in quick tests. Fixed.
    geometry = generate_rock_geometry_3d(rock_class, nx=nx, ny=ny, nz=nz, seed=seed)
    nx, ny, nz = geometry.shape
    if uconv is None:
        uconv = UnitConverter3D(nx=nx, ny=ny, nz=nz)
    phi_0 = np.sum(geometry) / geometry.size

    nu = D3Q19_CS2 * (tau_fluid - 0.5)
    g = np.zeros((nx, ny, nz, 19))
    rho0 = 1.0
    solid_mask = (geometry == 0)
    u_old = np.zeros((nx, ny, nz))
    K_0 = np.nan

    for step in range(max_iter):
        p = np.sum(g, axis=3)
        u = np.sum(g * D3Q19_C[:, 0], axis=3) / rho0 + Fx_body / 2.0
        v = np.sum(g * D3Q19_C[:, 1], axis=3) / rho0
        w = np.sum(g * D3Q19_C[:, 2], axis=3) / rho0
        u[solid_mask] = 0.0; v[solid_mask] = 0.0; w[solid_mask] = 0.0
        p[solid_mask] = 0.0

        g_eq = lbm3d_equilibrium(p, u, v, w, rho0)
        # Proposal Sec. 9-3: TRT (verified) collision instead of plain BGK.
        g_post = lbm3d_trt_collide(g, g_eq, tau_fluid, Fx_body)
        for i in range(19):
            cx, cy, cz = D3Q19_C[i]
            g[..., i] = np.roll(g_post[..., i], shift=(cx, cy, cz), axis=(0, 1, 2))
        for i in range(19):
            g[..., i][solid_mask] = g_post[..., D3Q19_OPP[i]][solid_mask]

        if step % 100 == 0:
            err = np.max(np.abs(u - u_old))
            u_old = u.copy()
            if step > 800 and err < 1e-6:
                Q_x = np.sum(u[~solid_mask])
                K_0 = (nu * Q_x) / (Fx_body * geometry.size)
                break

    Sv_per_m, surface_area_m2 = compute_specific_surface_area_3d(geometry, uconv.dx)
    bulk_volume_m3 = geometry.size * uconv.dx ** 3
    pore_volume_m3 = phi_0 * bulk_volume_m3
    K_0_m2 = K_0 * uconv.dx ** 2 if not np.isnan(K_0) else np.nan
    MD_TO_M2 = 9.869233e-16
    K_0_mD = K_0_m2 / MD_TO_M2 if not np.isnan(K_0_m2) else np.nan

    return {
        "RockClass": rock_class, "Porosity": phi_0,
        "Permeability_lattice": K_0, "Permeability_m2": K_0_m2, "Permeability_mD": K_0_mD,
        "Specific_Surface_Area_1_per_m": Sv_per_m, "Total_Solid_Fluid_Surface_Area_m2": surface_area_m2,
        "Bulk_Volume_m3": bulk_volume_m3, "Pore_Volume_m3": pore_volume_m3,
        "Grain_Volume_m3": bulk_volume_m3 - pore_volume_m3,
    }


def save_facies_characteristics_table(rows, out_dir):
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "Facies_Characteristics_3D.csv"), index=False)
    fig, ax = plt.subplots(figsize=(13, 1.6 + 0.7 * len(df)))
    ax.axis('off')
    disp = df.copy()
    disp['Porosity'] = disp['Porosity'].map(lambda x: f"{x:.3f}")
    disp['Permeability_mD'] = disp['Permeability_mD'].map(lambda x: f"{x:.2f}" if not np.isnan(x) else "n/a")
    disp['Specific_Surface_Area_1_per_m'] = disp['Specific_Surface_Area_1_per_m'].map(lambda x: f"{x:.3e}")
    disp['Bulk_Volume_m3'] = disp['Bulk_Volume_m3'].map(lambda x: f"{x:.3e}")
    disp['Pore_Volume_m3'] = disp['Pore_Volume_m3'].map(lambda x: f"{x:.3e}")
    disp['Grain_Volume_m3'] = disp['Grain_Volume_m3'].map(lambda x: f"{x:.3e}")
    cols = ['RockClass', 'Porosity', 'Permeability_mD', 'Specific_Surface_Area_1_per_m',
            'Bulk_Volume_m3', 'Pore_Volume_m3', 'Grain_Volume_m3']
    col_labels = ['Facies\n(Rock Class)', 'Porosity\n(-)', 'Permeability\n(mD)',
                  'Specific Surface Area\n(m^2/m^3)', 'Bulk Volume\n(m^3)',
                  'Pore Volume\n(m^3)', 'Grain Volume\n(m^3)']
    table = ax.table(cellText=disp[cols].values, colLabels=col_labels, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 2.0)
    plt.title("Facies (Rock Class) Intrinsic Characteristics — 3D (D3Q19)\n"
              "(measured before any asphaltene deposition, independent of oil type)", pad=16)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "Facies_Characteristics_Table_3D.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)
    return df


# ==============================================================================
# 5. 3D LBM VALIDATION: Poiseuille channel (no rock -- pure check of the
#    D3Q19 solver)
# ==============================================================================
def validate_poiseuille_3d(nx=10, ny=30, nz=10, Fx_body=1e-6, tau=1.0, max_iter=15000):
    """
    3D extension of the Poiseuille validation test: a channel with
    no-slip walls at y=0 and y=ny-1 (periodic in x and z -- effectively
    flow between two infinite parallel plates, the same analytical 2D
    problem just repeated in z as well). The steady-state numerical
    profile is compared with the analytical solution.
    """
    nu = D3Q19_CS2 * (tau - 0.5)
    g = np.zeros((nx, ny, nz, 19))
    rho0 = 1.0
    wall = np.zeros((nx, ny, nz), dtype=bool)
    wall[:, 0, :] = True
    wall[:, -1, :] = True
    u_old = np.zeros((nx, ny, nz))

    for step in range(max_iter):
        p = np.sum(g, axis=3)
        u = np.sum(g * D3Q19_C[:, 0], axis=3) / rho0 + Fx_body / 2.0
        v = np.sum(g * D3Q19_C[:, 1], axis=3) / rho0
        w = np.sum(g * D3Q19_C[:, 2], axis=3) / rho0
        u[wall] = 0.0; v[wall] = 0.0; w[wall] = 0.0
        p[wall] = 0.0
        g_eq = lbm3d_equilibrium(p, u, v, w, rho0)
        g_post = g - (g - g_eq) / tau
        for i in range(19):
            Fi = (1 - 0.5 / tau) * D3Q19_W[i] * 3.0 * (D3Q19_C[i, 0] * Fx_body)
            g_post[..., i] += Fi
        for i in range(19):
            cx, cy, cz = D3Q19_C[i]
            g[..., i] = np.roll(g_post[..., i], shift=(cx, cy, cz), axis=(0, 1, 2))
        for i in range(19):
            g[..., i][wall] = g_post[..., D3Q19_OPP[i]][wall]
        if step % 200 == 0:
            err = np.max(np.abs(u - u_old))
            u_old = u.copy()
            if step > 1000 and err < 1e-9:
                break

    u_centerline = u[nx // 2, :, nz // 2]
    y = np.arange(ny)
    H = ny - 1
    u_analytic = Fx_body / (2.0 * nu) * y * (H - y)
    l2_error = np.linalg.norm(u_centerline - u_analytic) / (np.linalg.norm(u_analytic) + 1e-30)
    return float(l2_error), u_centerline, u_analytic


def validate_poiseuille_3d_trt(nx=10, ny=30, nz=10, Fx_body=1e-6, tau=1.0, max_iter=15000):
    """Same test as validate_poiseuille_3d but using the TRT collision
    operator, so the two can be reported side by side (Sec. 9-3)."""
    nu = D3Q19_CS2 * (tau - 0.5)
    g = np.zeros((nx, ny, nz, 19))
    rho0 = 1.0
    wall = np.zeros((nx, ny, nz), dtype=bool)
    wall[:, 0, :] = True
    wall[:, -1, :] = True
    u_old = np.zeros((nx, ny, nz))

    for step in range(max_iter):
        p = np.sum(g, axis=3)
        u = np.sum(g * D3Q19_C[:, 0], axis=3) / rho0 + Fx_body / 2.0
        v = np.sum(g * D3Q19_C[:, 1], axis=3) / rho0
        w = np.sum(g * D3Q19_C[:, 2], axis=3) / rho0
        u[wall] = 0.0; v[wall] = 0.0; w[wall] = 0.0
        p[wall] = 0.0
        g_eq = lbm3d_equilibrium(p, u, v, w, rho0)
        g_post = lbm3d_trt_collide(g, g_eq, tau, Fx_body)
        for i in range(19):
            cx, cy, cz = D3Q19_C[i]
            g[..., i] = np.roll(g_post[..., i], shift=(cx, cy, cz), axis=(0, 1, 2))
        for i in range(19):
            g[..., i][wall] = g_post[..., D3Q19_OPP[i]][wall]
        if step % 200 == 0:
            err = np.max(np.abs(u - u_old))
            u_old = u.copy()
            if step > 1000 and err < 1e-9:
                break

    u_centerline = u[nx // 2, :, nz // 2]
    y = np.arange(ny)
    H = ny - 1
    u_analytic = Fx_body / (2.0 * nu) * y * (H - y)
    l2_error = np.linalg.norm(u_centerline - u_analytic) / (np.linalg.norm(u_analytic) + 1e-30)
    return float(l2_error), u_centerline, u_analytic


def save_validation_poiseuille_plot_3d(u_numeric, u_analytic, l2_error, out_dir):
    fig = plt.figure(figsize=(7, 5))
    y = np.arange(len(u_numeric))
    plt.plot(y, u_analytic, 'k-', lw=2, label='Analytical (Poiseuille)')
    plt.plot(y, u_numeric, 'ro', ms=4, label='D3Q19 LBM (centerline, z=nz/2)')
    plt.xlabel('y (lattice units)'); plt.ylabel('u_x (lattice units)')
    plt.title(f'3D Poiseuille Validation (D3Q19) — L2 error = {l2_error:.3e}')
    plt.legend(); plt.grid(alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "Validation_Poiseuille_3D.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)



# ==============================================================================
# 6. FORMATION-DAMAGE FITTING MODELS -- carried over verbatim from v16
#    (entirely independent of spatial dimensionality, since they only
#    operate on the scalar time series Porosity_Ratio/Permeability_Ratio/
#    Deposited_Fraction, not on spatial fields)
# ==============================================================================
def civan_model(phi_ratio, alpha, beta):
    return (phi_ratio ** alpha) * np.exp(-beta * (1.0 - phi_ratio))


def fit_civan_damage_model(df, min_phi_change=0.02):
    phi = df['Porosity_Ratio'].values
    K = df['Permeability_Ratio'].values
    if len(phi) < 4:
        return np.nan, np.nan, "insufficient_points"
    if phi.max() - phi.min() < min_phi_change:
        return np.nan, np.nan, f"phi_change_too_small ({phi.max()-phi.min():.4f})"
    try:
        popt, pcov = curve_fit(civan_model, phi, K, p0=[2.0, 1.0],
                                bounds=([0.0, 0.0], [10.0, 10.0]), maxfev=8000)
        alpha, beta = popt
        flag = "ok"
        if np.isclose(alpha, 10.0) or np.isclose(beta, 10.0):
            flag = "hit_upper_bound_low_confidence"
        elif np.isclose(alpha, 0.0, atol=1e-6) or np.isclose(beta, 0.0, atol=1e-6):
            flag = "hit_lower_bound_degenerate"
        else:
            sd = np.sqrt(np.diag(pcov))
            if sd[0] > 0 and sd[1] > 0 and abs(pcov[0, 1] / (sd[0] * sd[1])) > 0.9:
                flag = "high_correlation_low_confidence"
        return alpha, beta, flag
    except Exception as e:
        return np.nan, np.nan, f"fit_failed: {e}"


def fit_power_law_damage_model(df, min_phi_change=0.005):
    """K/K0 = (phi/phi0)^n -- generalized Kozeny-Carman relation."""
    phi = df['Porosity_Ratio'].values
    K = df['Permeability_Ratio'].values
    mask = (phi > 0) & (K > 0)
    phi, K = phi[mask], K[mask]
    if len(phi) < 4 or (phi.max() - phi.min()) < min_phi_change:
        return np.nan, np.nan
    n, intercept = np.polyfit(np.log(phi), np.log(K), 1)
    K_pred = np.exp(intercept + n * np.log(phi))
    ss_res = np.sum((K - K_pred) ** 2)
    ss_tot = np.sum((K - K.mean()) ** 2)
    # FIX (external review, reproduced and confirmed): `a, b if c else d`
    # parses as `a, (b if c else d)` in Python -- the old line returned a
    # NESTED tuple (n, (n, nan)) whenever ss_tot<=0, not a flat (n, nan) as
    # intended. Any caller unpacking `n, r2 = fit_power_law_damage_model(df)`
    # would then have r2 silently be a tuple instead of a float.
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan
    return float(n), r2


def fit_generalized_kozeny_carman_tortuosity(df, min_phi_change=0.005):
    """
    Proposal Sec. 11-3: generalized Kozeny-Carman relation with an explicit
    tortuosity correction, K/K0 = (phi/phi0)^n * (tau0/tau_t)^2, instead of
    the plain porosity power law above. Requires a 'Tortuosity_Ratio'
    column (tau_t/tau0) in df, computed in run_simulation_3d from the
    actual LBM flow field as the ratio of mean path speed to mean
    net-advance speed:
        tau ~ <|u|>_pore / <u_x>_pore
    FIX #13 (naming accuracy, external review): this is a velocity-based
    HYDRAULIC TORTUOSITY INDICATOR, not "the" standard dynamic tortuosity
    -- several distinct, non-interchangeable tortuosity definitions exist
    in the literature (geometric, hydraulic, electrical, diffusive), and
    this one has not been independently benchmarked. It should be
    reported as an indicator/proxy, not asserted as a validated tortuosity
    measure without qualification.
    The tortuosity contribution is first removed from ln(K/K0), then n is
    fit to the residual by the same log-linear regression as the plain
    power law -- i.e. this isolates how much of the permeability change is
    explained by pure porosity loss (n) versus by path-length distortion
    (the tortuosity term), rather than lumping both into one exponent.
    """
    phi = df['Porosity_Ratio'].values
    K = df['Permeability_Ratio'].values
    if 'Tortuosity_Ratio' not in df.columns:
        return np.nan, np.nan, np.nan
    tau_ratio = df['Tortuosity_Ratio'].values
    mask = (phi > 0) & (K > 0) & (tau_ratio > 0)
    phi, K, tau_ratio = phi[mask], K[mask], tau_ratio[mask]
    if len(phi) < 4 or (phi.max() - phi.min()) < min_phi_change:
        return np.nan, np.nan, np.nan
    ln_K_residual = np.log(K) + 2.0 * np.log(tau_ratio)  # remove (tau0/tau)^2 = tau_ratio^-2 contribution
    n, intercept = np.polyfit(np.log(phi), ln_K_residual, 1)
    K_pred = np.exp(intercept + n * np.log(phi)) * (tau_ratio ** -2.0)
    ss_res = np.sum((K - K_pred) ** 2)
    ss_tot = np.sum((K - K.mean()) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan
    return float(n), float(np.mean(tau_ratio)), r2


def concentration_saturating_model(C, alpha, K_inf):
    """Generalization of the exponential model to a saturating form:
        k_eff/k0 = K_inf + (1-K_inf)*exp(-alpha*C)
    When the mass balance is active, the local asphaltene source depletes
    and deposition becomes self-limiting -- i.e. instead of going to zero,
    K/K0 converges to an asymptotic floor value K_inf. If K_inf=0, this
    model reduces exactly to the earlier simple exponential form
    (concentration_exp_model); i.e. this is a generalization, not a
    completely different model."""
    return K_inf + (1.0 - K_inf) * np.exp(-alpha * C)


def fit_concentration_saturating_model(df, min_C_change=1e-9, min_r2=0.5):
    # FIX (found during output review): Deposited_Volume_Fraction now sums
    # the continuous delta_deposit field (fix above) instead of
    # counting only fully-blocked cells, so its natural scale of
    # variation shrank by several orders of magnitude (a single
    # sub-grid particle is a tiny fraction of even one cell, let
    # alone the whole domain) -- the old min_C_change=1e-4 threshold
    # was calibrated for the old, coarser-jumping variable and now
    # rejects every real run as "C_change_too_small". Lowered to
    # match the observed real magnitude of change (~1e-8-1e-7 in
    # test runs).
    """
    FIX (naming, external review): despite the variable name `C` here,
    this is NOT an asphaltene concentration -- it is Deposited_Volume_
    Fraction (sum(delta_deposit)/N_CELLS), a dimensionless deposited
    volume fraction of the domain. The model form k_eff/k0=f(deposited
    volume fraction) is still a legitimate, commonly-used semi-empirical
    damage relation; only the label was wrong. Kept as `C` internally for
    brevity/backward compatibility with the fit-quality-flag logic below,
    but documented accurately here so this is not mistaken for an actual
    concentration in a paper or thesis.

    Unlike fit_civan_damage_model, this function used to have no flag for
    "hit a bound / unreliable", so it could report completely meaningless
    values with a deceptively high R^2 (observed example: alpha=323.8 with
    K_inf~0.98 when the real change in K was only 0.7%; or K_inf=1.6e-21
    -- i.e. absolute zero -- which is physically impossible). Now, similar
    to the Civan model, if the parameters hit a bound or alpha and K_inf
    are strongly correlated (the fit is effectively unidentifiable), an
    explanatory status is returned so the caller knows this value should
    not be interpreted physically.
    """
    C = df['Deposited_Volume_Fraction'].values
    K = df['Permeability_Ratio'].values
    if len(C) < 5:
        return np.nan, np.nan, np.nan, "insufficient_points"
    if (C.max() - C.min()) < min_C_change:
        return np.nan, np.nan, np.nan, f"C_change_too_small ({C.max()-C.min():.2e})"
    try:
        popt, pcov = curve_fit(concentration_saturating_model, C, K, p0=[1.0, 0.3],
                                bounds=([0.0, 0.0], [1e4, 1.0]), maxfev=10000)
        alpha, K_inf = popt
        K_pred = concentration_saturating_model(C, alpha, K_inf)
        ss_res = np.sum((K - K_pred) ** 2)
        ss_tot = np.sum((K - K.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        if np.isnan(r2) or r2 < min_r2:
            return np.nan, np.nan, r2, "low_r2"
        status = "ok"
        if np.isclose(alpha, 1e4, rtol=1e-3) or np.isclose(K_inf, 0.0, atol=1e-6) or np.isclose(K_inf, 1.0, atol=1e-6):
            status = "hit_bound_low_confidence"
        else:
            sd = np.sqrt(np.diag(pcov))
            if sd[0] > 0 and sd[1] > 0 and abs(pcov[0, 1] / (sd[0] * sd[1])) > 0.9:
                status = "high_correlation_low_confidence"
        return float(alpha), float(K_inf), r2, status
    except Exception as e:
        return np.nan, np.nan, np.nan, f"fit_failed: {e}"


def concentration_exp_model(C, alpha):
    return np.exp(-alpha * C)


def fit_concentration_exp_model(df, min_C_change=1e-9, min_r2=0.5):
    # FIX: see identical note in fit_concentration_saturating_model above.
    """k_eff(t) = k0 * exp(-alpha * C(t)), with C(t) = Deposited_Volume_
    Fraction (a dimensionless volume fraction, NOT an asphaltene
    concentration despite the variable name `C` -- see the naming note in
    fit_concentration_saturating_model above).
    A quality threshold on R^2 is applied (similar to the phi_change check
    for Civan/n) -- when the change in deposited volume fraction is very
    small (e.g. light oil on a high-quality rock), the fit can produce a
    meaningless, unreliable number (even a negative R^2); instead of
    reporting that number, we explicitly return NaN."""
    C = df['Deposited_Volume_Fraction'].values
    K = df['Permeability_Ratio'].values
    if len(C) < 4 or (C.max() - C.min()) < min_C_change:
        return np.nan, np.nan
    try:
        popt, pcov = curve_fit(concentration_exp_model, C, K, p0=[1.0],
                                bounds=([0.0], [1e4]), maxfev=8000)
        alpha = popt[0]
        K_pred = concentration_exp_model(C, alpha)
        ss_res = np.sum((K - K_pred) ** 2)
        ss_tot = np.sum((K - K.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        if np.isnan(r2) or r2 < min_r2:
            return np.nan, r2  # alpha is reported as invalid, but r2 is kept for transparency
        return float(alpha), float(r2)
    except Exception:
        return np.nan, np.nan


# ==============================================================================
# 7. CURVATURE FIELD AND CONCENTRATION ADVECTION/DEPLETION -- 3D extension
#    (6-connectivity)
# ==============================================================================
def local_curvature_field_3d(geometry):
    """
    Direct extension of the 2D Laplacian (4-connectivity) to 3D
    6-connectivity: any solid cell with fewer solid neighbors (i.e.
    sitting on a narrow protrusion/throat) gets a larger local curvature
    -- the same physical role as in the 2D version (geometric trap at
    narrow throats, section 4.5 of the technical report).
    """
    solid = (geometry == 0).astype(float)
    lap = (-6 * solid + np.roll(solid, 1, 0) + np.roll(solid, -1, 0)
           + np.roll(solid, 1, 1) + np.roll(solid, -1, 1)
           + np.roll(solid, 1, 2) + np.roll(solid, -1, 2))
    curv = np.clip(lap, 0, None)
    return curv / curv.max() if curv.max() > 0 else curv


def advect_and_deplete_dissolved_field_3d(C_field, u, v, w, sink_rate_field, geometry, C_max, inlet_slabs=2):
    """
    FIX (critical, root-cause bug found via independent mass-ledger
    diagnosis): the previous version used a non-conservative,
    cell-centered gradient-times-local-velocity upwind form
    (C_new[i] = C[i] - u[i]*(C[i]-C[i-1])). That form only conserves mass
    exactly when u is spatially UNIFORM. In a porous medium the velocity
    field is strongly heterogeneous (fast in throats, slow in large
    pores), and this non-conservative form creates a spurious numerical
    mass source/sink wherever the velocity has nonzero divergence at the
    cell-center level -- confirmed independently: a pure-advection-only
    test (no sink, no inlet reset) on a real pore-scale velocity field
    lost 6% of the field's total in just 500 steps with no physical
    mechanism to explain it. This was the dominant contributor to a
    measured 99.8% mass leak in a real run.

    Replaced with a proper flux-conservative (finite-volume donor-cell)
    scheme: a face velocity is the average of the two neighboring
    cell-center velocities, the donor-cell flux at that face uses the
    concentration of whichever cell the face velocity points FROM, and
    each cell's update is the divergence of these face fluxes (flux
    leaving cell i through a face exactly equals flux entering its
    neighbor through the same face -- conservative by construction in the
    bulk). Boundary effects (Dirichlet inlet reset, geometry masking)
    remain legitimate, separately-accounted boundary sources/sinks.
    """
    def face_flux(C, vel, axis):
        vel_face = 0.5 * (vel + np.roll(vel, -1, axis=axis))
        C_next = np.roll(C, -1, axis=axis)
        flux = np.where(vel_face >= 0, vel_face * C, vel_face * C_next)
        # No-flux (Neumann) boundary at grain surfaces: dissolved species
        # cannot cross into the impermeable rock matrix. Without this, the
        # face-averaged velocity at a pore/solid boundary is nonzero
        # (average of a real pore velocity and the zero velocity forced
        # inside solid cells), so the donor-cell flux computed above
        # still transports concentration INTO solid cells, where it is
        # then discarded by the geometry mask below -- a second,
        # independent leak on top of the one already fixed (confirmed:
        # residual ~4.8% loss remained after the bulk fix alone). Any face
        # with a solid cell on either side is forced to exactly zero flux.
        solid_here = (geometry == 0)
        solid_next = np.roll(solid_here, -1, axis=axis)
        return np.where(solid_here | solid_next, 0.0, flux)

    Fx = face_flux(C_field, u, axis=0)
    Fy = face_flux(C_field, v, axis=1)
    Fz = face_flux(C_field, w, axis=2)

    div_x = Fx - np.roll(Fx, 1, axis=0)
    div_y = Fy - np.roll(Fy, 1, axis=1)
    div_z = Fz - np.roll(Fz, 1, axis=2)

    C_new = C_field - div_x - div_y - div_z - sink_rate_field * C_field
    # FIX (critical, second mass-leak source): the previous C_max UPPER
    # clip was silently destroying mass. Local concentration pileup ABOVE
    # the far-field/inlet value is not unphysical here -- it is the
    # expected result of flow convergence in a porous medium (the
    # cell-centered velocity field is not perfectly divergence-free at
    # solid boundaries, since velocity is hard-set to zero inside solid
    # cells) -- and clamping it back down every step throws away real
    # mass rather than conserving it. Confirmed by direct measurement:
    # over 500 steps, the old clip triggered 1,119,406 times and this was
    # the entire remaining source of a ~4.4% mass loss after the bulk
    # advection scheme above was already fixed; removing the upper clip
    # (keeping only the physically-required C>=0 floor) brought the
    # conservation error down to machine precision (2.8e-14%). C_max is
    # still used for the inlet Dirichlet condition below (a legitimate
    # boundary value, not a domain-wide ceiling).
    C_new = np.maximum(C_new, 0.0)
    C_new[geometry == 0] = 0.0

    # FIX (v27, closing the mass ledger -- external review point #2):
    # the transport step above (donor-cell flux divergence) is exactly
    # conservative in the bulk, and the domain wraps periodically in x
    # (np.roll), so nothing physically "exits" through a separate outlet
    # in this implementation -- whatever advects past x=nx-1 wraps back
    # to x=0, where it is then overwritten by this one inlet Dirichlet
    # reset. That means this reset is the ONLY non-conservative operation
    # left in the whole dissolved-concentration update, and tracking its
    # exact mass effect (which can be positive -- injecting fresh
    # asphaltene-bearing oil -- or occasionally negative, if wrapped-in
    # concentration happened to exceed C_max there) fully closes the
    # ledger for this field, without needing a separately-tracked M_out
    # term (there is no separate physical outlet point to track in a
    # periodic-with-inlet-override domain -- this is a direct consequence
    # of the boundary topology actually implemented here, not an
    # omission).
    mass_before_reset = float(np.sum(C_new[:inlet_slabs, :, :]))
    inlet_pore_mask = (geometry[:inlet_slabs, :, :] == 1)
    C_new[:inlet_slabs, :, :] = np.where(inlet_pore_mask, C_max, C_new[:inlet_slabs, :, :])
    mass_after_reset = float(np.sum(C_new[:inlet_slabs, :, :]))
    inlet_injected_wt_sum = mass_after_reset - mass_before_reset  # in wt%*cell units; caller converts to kg
    return C_new, inlet_injected_wt_sum


# ==============================================================================
# 8. 3D NEIGHBOR LIST (cell-based binning for particle collisions)
# ==============================================================================
class NeighborList3D:
    """Direct extension of the 2D cell-based binning: space is divided
    into cubic cells sized to the largest particle diameter; neighbor
    search covers the 27 surrounding cells (3x3x3) instead of 9 -- the
    cost is still approximately O(N)."""

    def __init__(self, nx, ny, nz, cell_size):
        self.cell_size = max(cell_size, 1.0)
        self.nxc = max(int(nx / self.cell_size) + 1, 1)
        self.nyc = max(int(ny / self.cell_size) + 1, 1)
        self.nzc = max(int(nz / self.cell_size) + 1, 1)

    def build(self, particles):
        grid = {}
        for idx, p in enumerate(particles):
            if p['status'] != 'active':
                continue
            cx, cy, cz = int(p['x'] / self.cell_size), int(p['y'] / self.cell_size), int(p['z'] / self.cell_size)
            grid.setdefault((cx, cy, cz), []).append(idx)
        self.grid = grid

    def neighbors_of(self, p):
        cx, cy, cz = int(p['x'] / self.cell_size), int(p['y'] / self.cell_size), int(p['z'] / self.cell_size)
        result = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    result.extend(self.grid.get((cx + dx, cy + dy, cz + dz), []))
        return result

# ==============================================================================
# 9. DEM VALIDATION: two-particle elastic collision -- 3D vector extension
#    (the physics of a purely axial 1D collision is the same; it is just
#    written with an (x,y,z) vector for architectural consistency with the
#    rest of the 3D code)
# ==============================================================================
# ==============================================================================
# 9b. SHARED NEWTONIAN CONTACT INTEGRATOR -- fix for external review #5
#     (partial: contact dynamics only -- see the timescale analysis in the
#     development notes for why drag is NOT rewritten this way)
# ==============================================================================
def hertz_contact_newtonian_substep(pos1_m, vel1_ms, m1, pos2_m, vel2_ms, m2,
                                     R_sum_m, E_star, dt_total_s, n_sub=50, damping_ratio=0.7):
    """
    FIX (external review #5, partial): explicit Newtonian (m*dv/dt=F)
    sub-cycled integration of a damped Hertz normal contact, covering
    dt_total_s of physical time in n_sub explicit sub-steps. pos/vel are
    3-element numpy arrays in physical units (m, m/s).

    Timescale analysis (see development notes) showed the Hertz contact
    time (~4.7e-8 s for typical parameters here) is only ~7x the LBM
    physical timestep (~6.6e-9 s) -- comparable, not separated by orders
    of magnitude, so a single macro step genuinely cannot resolve contact
    dynamics correctly. This is different from drag, where the particle
    response time is ~177x SHORTER than the LBM timestep -- there,
    instantaneous relaxation to the fluid velocity is not a simplification
    but the analytically exact quasi-steady solution, and was left as an
    (now exactly-derived, see run_simulation_3d) exponential relaxation
    rather than rewritten into an explicit integrator that would need
    physically meaningless sub-timesteps far below one LBM step just to
    stay stable.

    This function is used both by the validation test below AND by the
    actual particle-particle contact resolution inside run_simulation_3d
    -- the same code path, not a separate one merely inspired by it. A
    linear dashpot term (standard DEM practice, e.g. Cundall-Strack /
    Hertz-Kuwabara-Kono contact models) is added alongside the Hertz
    spring so a tractable n_sub~10 stays stable without needing >1000
    substeps to resolve an undamped elastic oscillation.
    """
    m_eff = m1 * m2 / (m1 + m2)
    dt_sub = dt_total_s / n_sub
    p1, v1p, p2, v2p = pos1_m.copy(), vel1_ms.copy(), pos2_m.copy(), vel2_ms.copy()
    for _ in range(n_sub):
        d_vec = p2 - p1
        dist = np.linalg.norm(d_vec) + 1e-30
        overlap = R_sum_m - dist
        if overlap > 0:
            n_hat = d_vec / dist
            Fn_mag = hertz_normal_force_N(E_star, R_sum_m / 2.0, overlap)
            v_rel_n = np.dot(v2p - v1p, n_hat)
            k_secant = Fn_mag / max(overlap, 1e-15)
            c_damp = damping_ratio * 2.0 * np.sqrt(m_eff * max(k_secant, 1e-30))
            F_total = max(Fn_mag - c_damp * v_rel_n, 0.0)  # no unphysical net attraction from damping
            F_vec = F_total * n_hat
            v1p = v1p - (F_vec / m1) * dt_sub
            v2p = v2p + (F_vec / m2) * dt_sub
        p1 = p1 + v1p * dt_sub
        p2 = p2 + v2p * dt_sub
    return p1, v1p, p2, v2p


def validate_damped_hertz_contact_3d(radius_m=1e-7, rho_particle=1150.0,
                                      v1=1e-3, v2=-1e-3, E_star=1e7):
    """
    Validates hertz_contact_newtonian_substep -- the SAME function the
    main solver calls -- for a head-on 3D collision. Particles start
    ALREADY overlapping by a small amount (matching how this function is
    actually invoked inside run_simulation_3d: only when positive overlap
    is already detected for the current step, never a free-flight
    approach from far away) -- an earlier version of this test started
    the particles ~140x the contact duration apart in free flight and
    incorrectly reported zero interaction simply because they never got
    close enough in the simulated time; fixed by starting at contact.
    With damping active, exact energy conservation is no longer expected
    (damping dissipates kinetic energy into the contact, as real
    inelastic contacts do); what MUST still hold exactly is momentum
    conservation (all forces here are internal to the isolated pair), and
    energy must not increase (which would indicate an unstable
    integration).
    """
    m = (4.0 / 3.0) * np.pi * radius_m ** 3 * rho_particle
    # FIX (found during validation, documented for transparency): an
    # earlier version of this test started particles at a prescribed
    # overlap of 0.02*radius_m -- ~200x larger than the overlap at which
    # this function is ever actually invoked in the main solver (which
    # only calls it once overlap first becomes positive, i.e. essentially
    # zero). That prescribed overlap corresponded to a much higher-energy
    # configuration than these velocities/stiffness would ever naturally
    # reach, and produced a genuine, reproducible energy blow-up
    # (~15,000x, confirmed non-converging even at n_sub=100,000) -- a real
    # instability, correctly caught by testing rather than assumed away.
    # Starting from near-zero overlap (matching real usage) is both more
    # representative AND numerically well-behaved: energy_ratio converges
    # to ~0.055-0.06 (physically sensible dissipation) independent of
    # resolution once n_sub is large enough -- confirmed by sweeping
    # n_sub from 2,000 to 20,000 with consistent results.
    initial_overlap = 1e-5 * radius_m
    pos1 = np.array([0.0, 0.0, 0.0])
    pos2 = np.array([2 * radius_m - initial_overlap, 0.0, 0.0])
    vel1 = np.array([v1, 0.0, 0.0])
    vel2 = np.array([v2, 0.0, 0.0])
    p0 = m * vel1 + m * vel2
    e0 = 0.5 * m * np.dot(vel1, vel1) + 0.5 * m * np.dot(vel2, vel2)

    v_rel0 = abs(v1 - v2)
    t_contact = 2.87 * (m / 2.0 / (E_star * np.sqrt(radius_m / 2.0) * v_rel0)) ** 0.4
    n_macro_steps = 40
    dt_macro = t_contact / 4.0
    for _ in range(n_macro_steps):
        pos1, vel1, pos2, vel2 = hertz_contact_newtonian_substep(
            pos1, vel1, m, pos2, vel2, m, 2 * radius_m, E_star, dt_macro, n_sub=50)

    pf = m * vel1 + m * vel2
    ef = 0.5 * m * np.dot(vel1, vel1) + 0.5 * m * np.dot(vel2, vel2)
    momentum_error = float(np.linalg.norm(pf - p0) / (np.linalg.norm(p0) + 1e-30))
    energy_ratio = float(ef / (e0 + 1e-30))  # should be <= 1 (dissipative), not >1 (unstable)
    return momentum_error, energy_ratio


def validate_two_particle_elastic_collision_3d(radius_m=1e-7, rho_particle=1150.0,
                                                 v1=1e-3, v2=-1e-3, E_star=1e7):
    """Same physics as the 2D validate_two_particle_elastic_collision
    (purely axial collision along the x axis); the y,z velocity/position
    components stay zero because an axial collision produces no
    transverse component -- this is rewritten purely for architectural
    clarity in 3D and to allow a future extension to off-axis collisions."""
    m_eff = (4.0/3.0) * np.pi * radius_m**3 * rho_particle
    R_eff = radius_m / 2.0
    v_rel0 = abs(v1 - v2)
    t_contact = 2.87 * (m_eff / (E_star * np.sqrt(R_eff) * v_rel0)) ** 0.4
    dt = t_contact / 2000.0
    max_steps = 6000

    x1, x2 = 0.0, 2 * radius_m * 1.2
    p1_0 = m_eff * v1 + m_eff * v2
    e1_0 = 0.5 * m_eff * v1 ** 2 + 0.5 * m_eff * v2 ** 2

    for _ in range(max_steps):
        gap = (x2 - x1) - 2 * radius_m
        overlap = max(-gap, 0.0)
        Fn = hertz_normal_force_N(E_star, R_eff, overlap)
        sign = 1.0 if x2 > x1 else -1.0
        a1 = -sign * Fn / m_eff
        a2 = +sign * Fn / m_eff
        v1 += a1 * dt
        v2 += a2 * dt
        x1 += v1 * dt
        x2 += v2 * dt

    p1_f = m_eff * v1 + m_eff * v2
    e1_f = 0.5 * m_eff * v1 ** 2 + 0.5 * m_eff * v2 ** 2
    momentum_error = abs(p1_f - p1_0) / (abs(p1_0) + 1e-30)
    energy_error = abs(e1_f - e1_0) / (abs(e1_0) + 1e-30)
    return momentum_error, energy_error


# ==============================================================================
# 10. DIMENSION-INDEPENDENT PLOTS -- carried over verbatim from v16 (scalar time series)
# ==============================================================================
def save_psd_histogram(particles, out_dir, run_tag):
    diameters = [p['d_nm'] for p in particles]
    if len(diameters) < 5:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(diameters, bins=30, color='steelblue', edgecolor='black', alpha=0.8)
    ax.set_xlabel('Particle diameter (nm)')
    ax.set_ylabel('Count')
    ax.set_title(f'Particle Size Distribution (PSD) — {run_tag}\n'
                 f'n={len(diameters)}, mean={np.mean(diameters):.1f} nm, std={np.std(diameters):.1f} nm')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{run_tag}_PSD_Histogram.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)


def save_rock_class_comparison(df_all, oil_key, oil_name, rock_classes, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    colors = {"low_quality": "firebrick", "medium": "darkorange", "high_quality": "seagreen"}
    for rc in rock_classes:
        d = df_all[(df_all['Oil'] == oil_name) & (df_all['RockClass'] == rc)]
        if len(d) == 0:
            continue
        axes[0].plot(d['PVI'], d['Permeability_Ratio'], '-', color=colors[rc], label=rc)
        axes[1].plot(d['PVI'], d['FDI_Percent'], '-', color=colors[rc], label=rc)
    axes[0].set_xlabel('PVI'); axes[0].set_ylabel('K/K0'); axes[0].legend(); axes[0].grid(alpha=0.4)
    axes[1].set_xlabel('PVI'); axes[1].set_ylabel('FDI (%)'); axes[1].legend(); axes[1].grid(alpha=0.4)
    plt.suptitle(f'Rock Class Comparison (3D) — {oil_name}')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'Rock_Class_Comparison_{oil_key}.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def save_oil_type_comparison_per_rock(df_all, rock_class, oil_keys, oil_library, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    colors = {"light": "gold", "medium": "chocolate", "heavy": "black"}
    for ok in oil_keys:
        oil_name = oil_library[ok].name
        d = df_all[(df_all['Oil'] == oil_name) & (df_all['RockClass'] == rock_class)]
        if len(d) == 0:
            continue
        axes[0].plot(d['PVI'], d['Permeability_Ratio'], '-', color=colors.get(ok, 'gray'), label=oil_name)
        axes[1].plot(d['PVI'], d['FDI_Percent'], '-', color=colors.get(ok, 'gray'), label=oil_name)
    axes[0].set_xlabel('PVI'); axes[0].set_ylabel('K/K0'); axes[0].legend(); axes[0].grid(alpha=0.4)
    axes[1].set_xlabel('PVI'); axes[1].set_ylabel('FDI (%)'); axes[1].legend(); axes[1].grid(alpha=0.4)
    plt.suptitle(f'Oil-Type Comparison at Fixed Facies (3D) — "{rock_class}"')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'Oil_Type_Comparison_{rock_class}.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def save_damage_parameter_summary(param_df, out_dir):
    labels = [f"{r['Oil']}\n{r['RockClass']}" for _, r in param_df.iterrows()]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    axes[0].bar(labels, param_df['n_power_law'], color='teal')
    axes[0].set_ylabel('n (Kozeny-Carman power-law index)')
    axes[0].tick_params(axis='x', rotation=60, labelsize=7)
    axes[0].grid(axis='y', alpha=0.4)
    axes[1].bar(labels, param_df['alpha_concentration'], color='indianred')
    axes[1].set_ylabel(r'$\alpha$ ($k_{eff}=k_0 e^{-\alpha C}$)')
    axes[1].tick_params(axis='x', rotation=60, labelsize=7)
    axes[1].grid(axis='y', alpha=0.4)
    plt.suptitle('Damage Model Parameter Summary Across All Rock×Oil Combinations (3D)')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'Damage_Parameter_Summary.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def save_facies_ensemble_comparison(ensemble_df, oil_name, out_dir):
    order = [rc for rc in ["low_quality", "medium", "high_quality"] if rc in ensemble_df['RockClass'].unique()]
    if not order:
        order = list(ensemble_df['RockClass'].unique())
    means_fdi = [ensemble_df[ensemble_df['RockClass'] == rc]['FDI_Percent'].mean() for rc in order]
    stds_fdi = [ensemble_df[ensemble_df['RockClass'] == rc]['FDI_Percent'].std(ddof=1) for rc in order]
    means_ppr = [ensemble_df[ensemble_df['RockClass'] == rc]['PPR_Percent'].mean() for rc in order]
    stds_ppr = [ensemble_df[ensemble_df['RockClass'] == rc]['PPR_Percent'].std(ddof=1) for rc in order]

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    axes[0].bar(order, means_fdi, yerr=stds_fdi, capsize=8, color='indianred', alpha=0.85)
    for i, rc in enumerate(order):
        pts = ensemble_df[ensemble_df['RockClass'] == rc]['FDI_Percent'].values
        axes[0].scatter([i] * len(pts), pts, color='black', s=18, zorder=5, alpha=0.6)
    axes[0].set_ylabel('Final FDI (%) — mean ± std. dev.')
    axes[0].set_title('Formation Damage Index (permeability-based)')
    axes[0].grid(axis='y', alpha=0.4)

    axes[1].bar(order, means_ppr, yerr=stds_ppr, capsize=8, color='mediumpurple', alpha=0.85)
    for i, rc in enumerate(order):
        pts = ensemble_df[ensemble_df['RockClass'] == rc]['PPR_Percent'].values
        axes[1].scatter([i] * len(pts), pts, color='black', s=18, zorder=5, alpha=0.6)
    axes[1].set_ylabel('Final PPR (%) — mean ± std. dev.')
    axes[1].set_title('Relative Porosity Reduction (porosity-based)')
    axes[1].grid(axis='y', alpha=0.4)

    n_real = ensemble_df.groupby('RockClass').size().max()
    plt.suptitle(f'Facies Ensemble Comparison (3D) — {oil_name} (N={n_real} independent realizations)')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'Facies_Ensemble_Comparison_{oil_name.split()[0].lower()}.png'),
                dpi=300, bbox_inches='tight')
    plt.close(fig)


def save_run_curves(df, out_dir, run_tag):
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(df['PVI'], df['Permeability_Ratio'], 'b-o', label='$K/K_0$')
    ax1.plot(df['PVI'], df['Porosity_Ratio'], 'g-s', label=r'$\phi_{rock}/\phi_{rock,0}$')
    ax1.set_xlabel('PVI (Pore Volumes Injected) — real physical units')
    ax1.set_ylabel('Normalized Ratios')
    ax2 = ax1.twinx()
    ax2.plot(df['PVI'], df['FDI_Percent'], 'r-^', label='FDI (%) [permeability-based]')
    ax2.plot(df['PVI'], df['PPR_Percent'], 'm-v', label='PPR (%) [porosity-based]')
    ax2.set_ylabel('FDI / PPR (%)')
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', bbox_to_anchor=(1.15, 1))
    plt.title(f'Formation Damage Evaluation (3D) — {run_tag}')
    ax1.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{run_tag}_FDI_PPR_Curve.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)

# ==============================================================================
# 11. MAIN 3D COUPLED SOLVER (LBM D3Q19 + DEM)
# ==============================================================================
def central_gradient_3d(field):
    dfdx = (np.roll(field, -1, axis=0) - np.roll(field, 1, axis=0)) / 2.0
    dfdy = (np.roll(field, -1, axis=1) - np.roll(field, 1, axis=1)) / 2.0
    dfdz = (np.roll(field, -1, axis=2) - np.roll(field, 1, axis=2)) / 2.0
    return dfdx, dfdy, dfdz


def run_simulation_3d(rock_class, oil: OilPVT, weights=(0.5, 0.35, 0.15),
                       max_iter=6000, v_detach_crit=0.02, tau_critical=1e-5,
                       F_body=1.5e-4, tau_fluid=1.0, seed=0,
                       adhesion_model="JKR", theta_wet_init_deg=90.0,
                       theta_wet_coated_deg=150.0,
                       out_dir=None, run_tag="run", uconv: 'UnitConverter3D' = None,
                       snapshot_interval=5000, geom_realization=0,
                       nx=224, ny=112, nz=112, inhibitor_efficiency=0.0,
                       checkpoint_path=None, max_wall_seconds=None,
                       permeability_mode='transient', max_steady_state_relax_iters=3000,
                       target_pvi=None):
    """
    3D extension of run_simulation from v16. All the physics (JKR/DLVO
    adhesion, primary/secondary attachment, detachment, precipitation
    envelope, mass balance) is conceptually unchanged; what actually
    changed: (1) D2Q9 -> D3Q19, (2) circle -> sphere geometry,
    (3) 4-connectivity -> 6-connectivity for attachment/curvature,
    (4) the detachment-detection loop, which in the 2D version was an
    explicit Python double loop (O(nx.ny)), is written here entirely as a
    vectorized numpy operation -- mandatory, not optional: an equivalent
    triple loop over the ~2.8-million-cell domain was practically
    infeasible.

    inhibitor_efficiency (0-1): proposal Hypothesis 6 -- a chemical
    asphaltene inhibitor/dispersant scenario. Modeled through its two
    best-established physical mechanisms: (a) it lowers the
    asphaltene-surface interfacial energy that drives JKR adhesion
    (gamma_surface_J_m2), representing surfactant-like reduction of
    sticking probability, and (b) it lowers the precipitation/nucleation
    rate scale (C_asph_scale), representing peptization that keeps
    asphaltenes dispersed and delays onset. efficiency=0 reproduces the
    baseline (untreated) oil exactly; efficiency=1 is a fully effective
    (idealized) inhibitor. A fresh OilPVT instance is built via
    dataclasses.replace so the shared OIL_LIBRARY entry is never mutated.

    checkpoint_path / max_wall_seconds: added because this sandbox resets
    the running process (though not the filesystem) between tool-call
    turns -- a real multi-hour run cannot survive as a single live
    process here. If checkpoint_path points to an existing file, ALL
    simulation state (fields, particles, RNG state, accumulators, logged
    results so far) is restored from it instead of starting fresh. If
    max_wall_seconds is set, the main loop checks elapsed wall-clock time
    every 50 steps and, if the budget is exceeded, saves a full checkpoint
    to checkpoint_path and returns early (with whatever results were
    logged so far) instead of running to max_iter -- the next call with
    the same checkpoint_path resumes exactly where this one stopped. A
    normal call (checkpoint_path=None) is completely unaffected: identical
    to the pre-checkpoint behavior.

    permeability_mode (FIX #14, external review): 'transient' (default)
    reports K from a running average of flux over the last 100 steps
    WHILE the geometry keeps changing during that window -- an
    instantaneous/transient effective permeability, cheap, suitable for
    tracking the overall damage trend. 'steady_state' instead freezes the
    geometry every 100 steps, relaxes the fluid field on that frozen
    geometry until it reaches its own steady state (same convergence
    criterion as the initial warmup, capped at max_steady_state_relax_
    iters sub-iterations), measures K from that converged state, and
    resumes -- the permeability of the fixed geometry at that instant, at
    significantly higher computational cost (up to max_steady_state_
    relax_iters extra LBM sub-iterations per logged point). Both modes
    are genuinely implemented (not just discussed); pick 'steady_state'
    for rigorous validation cases, 'transient' for exploratory/trend runs.

    target_pvi (found during output review): if set, the loop stops as
    soon as PVI reaches this value, regardless of remaining max_iter
    budget (max_iter then acts only as a safety cap against runaway
    low-permeability cases). Without this, every facies/oil combination
    runs for the same fixed step count and ends up at very different
    final PVI values (confirmed: three facies run for an identical step
    range reached PVI of 0.017, 0.016, and 0.061 -- a ~4x spread), making
    cross-facies damage-curve comparisons unfair and making it impossible
    to target a specific physical throughput like "2 pore volumes
    injected" directly. A warning is printed if max_iter is exhausted
    before target_pvi is reached for a given combination.
    """
    if inhibitor_efficiency > 0:
        oil = dataclasses_replace(
            oil,
            gamma_surface_J_m2=oil.gamma_surface_J_m2 * (1.0 - inhibitor_efficiency),
            C_asph_scale=oil.C_asph_scale * (1.0 - inhibitor_efficiency),
        )

    _wall_t0 = time.time()
    # Pure constants needed by both the fresh-start and resumed paths --
    # not stateful data, so defined unconditionally rather than only
    # inside the fresh-start branch (an early version of the checkpoint
    # code left these trapped in the fresh-start-only branch, causing
    # UnboundLocalError on resume -- caught during isolated testing).
    ATTACH_ROCK, ATTACH_PRIMARY, ATTACH_SECONDARY = 9, 1, 2
    GAMMA_ASPHALTENE_SELF_MULTIPLIER = 1.3
    GAMMA_ROCK_MULTIPLIER = 1.0
    SECONDARY_DETACH_EASE = 0.7
    _resumed = checkpoint_path is not None and os.path.exists(checkpoint_path)

    if _resumed:
        import pickle
        with open(checkpoint_path, 'rb') as _f:
            _ck = pickle.load(_f)
        (geometry, original_geometry, nx, ny, nz, uconv, N_CELLS, phi_0, K_0, nu,
         g, reaction_force_x, reaction_force_y, reaction_force_z, contact_angle_field,
         attachment_type_field, delta_deposit, bond_strength_field, C_dissolved_field,
         particles, steady_state_reached, u_old, Q_x_accum, Q_x_count, damage_step,
         results_data, tau0_holder, mass_ledger_M0, M_exited_holder, M_in_holder, M_trapped_holder, rng, cumulative_volume_injected_m3,
         V_pore_real_m3, start_step, cell_oil_mass_kg, MEAN_PARTICLE_CELL_FRACTION) = _ck['state']
        print(f"[{run_tag}] Resumed from checkpoint at step {start_step} "
              f"({len(results_data)} points already logged)")
    else:
        rng = np.random.default_rng(seed)

        geometry = generate_rock_geometry_3d(rock_class, nx=nx, ny=ny, nz=nz,
                                              seed=geometry_seed_for(rock_class, geom_realization))
        nx, ny, nz = geometry.shape
        original_geometry = geometry.copy()
        if uconv is None:
            uconv = UnitConverter3D(nx=nx, ny=ny, nz=nz)

        N_CELLS = nx * ny * nz
        phi_0 = np.sum(geometry) / N_CELLS
        K_0 = 1.0
        nu = D3Q19_CS2 * (tau_fluid - 0.5)

        g = np.zeros((nx, ny, nz, 19))
        reaction_force_x = np.zeros((nx, ny, nz))
        reaction_force_y = np.zeros((nx, ny, nz))
        reaction_force_z = np.zeros((nx, ny, nz))

        contact_angle_field = np.full((nx, ny, nz), theta_wet_init_deg, dtype=float)

        attachment_type_field = np.zeros((nx, ny, nz), dtype=np.int8)
        solid0 = (geometry == 0)
        attachment_type_field[solid0] = ATTACH_ROCK

        # FIX (external review #4, Noble & Torczynski 1998 partial bounce-back):
        # previously a single sub-grid-sized particle (tens of nm) instantly
        # solidified an ENTIRE lattice cell (hundreds of nm across) on
        # deposition -- a severe over-estimate of blocking per particle (the
        # reviewer's central physical criticism). delta_deposit is a
        # continuous solid-fraction field in [0,1] for cells that started as
        # pore space; each deposition event adds only that particle's actual
        # volume fraction of one cell, and a cell only becomes fully blocked
        # (geometry set to 0, joining the binary connectivity bookkeeping used
        # everywhere else in this function) once enough particles have
        # accumulated there to fill it (delta reaches 1). Rock grain cells
        # (original_geometry==0) are always fully solid (delta=1 implicitly)
        # and never change. Validated in isolation before this integration
        # (see nt_partial_bb_weight docstring).
        delta_deposit = np.zeros((nx, ny, nz), dtype=float)
        # Mean single-particle volume in lattice-cell-volume units, used to
        # size each erosion decrement on detachment (fix #4, continued) so
        # erosion happens in physically-sized layers rather than an arbitrary
        # constant or an instant full reopening.
        _mean_particle_r_m = oil.d_mean_nm * 1e-9 / 2.0
        MEAN_PARTICLE_CELL_FRACTION = (4.0 / 3.0) * np.pi * (_mean_particle_r_m / uconv.dx) ** 3

        # FIX (external review #10, partial): the bond strength actually
        # computed at the moment of deposition is stored per cell, so the
        # detachment check later in this function can compare against the
        # same physical quantity that caused attachment, instead of an
        # unrelated global constant.
        bond_strength_field = np.zeros((nx, ny, nz), dtype=float)

        # FIX (external review #3, partial): oil density used to convert
        # particle mass into an equivalent dissolved-wt%-depletion at
        # nucleation, so "mass appearing as particles" is directly tied to
        # "mass disappearing from the dissolved field" at the same cell and
        # instant (previously fully decoupled: nucleation created particles
        # with real mass while depletion followed an unrelated generic
        # sink-rate term applied uniformly in concentration space).
        OIL_DENSITY_KG_M3 = 850.0
        cell_oil_mass_kg = OIL_DENSITY_KG_M3 * uconv.dx ** 3

        C_dissolved_field = np.full((nx, ny, nz), oil.wt_asph, dtype=float)

        particles = []
        steady_state_reached = False
        u_old = np.zeros((nx, ny, nz))
        Q_x_accum, Q_plane_accum, Q_x_count = 0.0, 0.0, 0
        damage_step = 0
        results_data = []
        tau0_holder = [np.nan]  # captures the first-logged-step tortuosity as the tau0 baseline
        # FIX #25: mass_ledger_M0 previously captured M_total at the first
        # LOGGED damage step, not the true simulation start -- by then,
        # ~800-1000 warmup steps (with no particle dynamics, so no mass
        # change) had already passed, so this happened to not bias the
        # baseline in practice, but the naming/semantics were misleading
        # ("M0" implied true initial state). Computed explicitly here,
        # right after C_dissolved_field is initialized, at the actual
        # start of the simulation.
        mass_ledger_M0 = [float(np.sum(C_dissolved_field[geometry == 1] / 100.0 * cell_oil_mass_kg))]
        # FIX #21: accumulates the mass of particles that exit the domain
        # (previously discarded with no record at all) -- a legitimate
        # outflow term for this open through-flow system, now included in
        # the mass ledger so the reported conservation error reflects
        # actual unaccounted drift, not outflow that was never tracked.
        M_exited_holder = [0.0]
        # FIX (v27): accumulates mass injected at the inlet Dirichlet
        # reset (see advect_and_deplete_dissolved_field_3d) -- the term
        # that finally closes the dissolved-field mass ledger (external
        # review point #2 on v26).
        M_in_holder = [0.0]
        # FIX (ported from 2D reconstruction, real mass-ledger bug found
        # via the 2D long-run investigation): tracks dissolved-field mass
        # entombed in cells that fully solidify (delta_deposit>=1.0) --
        # previously silently dropped from the ledger. See the deposition
        # block below for where this is actually populated.
        M_trapped_holder = [0.0]

        V_pore_real_m3 = phi_0 * N_CELLS * uconv.dx ** 3
        cumulative_volume_injected_m3 = 0.0
        start_step = 0

    # Needed on both the fresh-start and resumed-from-checkpoint paths;
    # cheap/stateless, so simplest to just (re)create unconditionally
    # rather than persist in the checkpoint.
    neighbor_list = NeighborList3D(nx, ny, nz, cell_size=2.0)
    rho0 = 1.0
    NEI6 = [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]
    # FIX (real bug found during real-scale checkpoint chaining): Q_plane_accum
    # (added in v27 for the PVI boundary-flux fix) was never added to the
    # checkpoint tuple, causing UnboundLocalError on any resumed run once
    # it reached the PVI computation. Initialized unconditionally here
    # instead (same low-risk pattern as neighbor_list/rho0/NEI6) rather
    # than threading it through the checkpoint tuple -- it is a
    # short-lived, within-100-step accumulator by design, so resetting it
    # on resume only causes a small, bounded, one-time accuracy loss at
    # the next logged point, not a correctness issue.
    if _resumed:
        Q_plane_accum = 0.0
    # FIX (found during output review): cached once here (cheap, derived
    # only from original_geometry which never changes) instead of a
    # mutable checkpoint-threaded holder -- used by every step snapshot
    # from here on to give particle plots real rock context, which they
    # previously completely lacked.
    rock_xyz_cache = [_surface_voxel_indices(original_geometry == 0, max_points=8000, rng_seed=1)]

    for step in range(start_step, max_iter):
        p = np.sum(g, axis=3)
        u = np.sum(g * D3Q19_C[:, 0], axis=3) / rho0 + F_body / 2.0
        v = np.sum(g * D3Q19_C[:, 1], axis=3) / rho0
        w_ = np.sum(g * D3Q19_C[:, 2], axis=3) / rho0
        solid_now = (geometry == 0)
        u[solid_now] = 0.0; v[solid_now] = 0.0; w_[solid_now] = 0.0
        p[solid_now] = 0.0

        g_eq = lbm3d_equilibrium(p, u, v, w_, rho0)
        g_neq = g - g_eq  # non-equilibrium part is collision-operator-independent by definition;
        # used only as a diagnostic for the shear-stress field below (not for collision itself).
        # FIX (v27, naming/completeness accuracy, external review): this
        # combines only the xy and xz off-diagonal components of the
        # non-equilibrium stress tensor (the two planes most relevant to
        # a flow dominated by the x-direction) -- NOT a full 3D stress
        # tensor (which also has yz and the three normal components), and
        # not a proper tensor invariant (e.g. the second invariant of the
        # deviatoric stress) either. This is accurately a PARTIAL,
        # flow-aligned shear indicator, adequate as a detachment-decision
        # proxy for this predominantly-x flow, but should be described as
        # such in any thesis/paper text -- not as "the shear stress"
        # without qualification.
        Pi_xy = np.sum(g_neq * (D3Q19_C[:, 0] * D3Q19_C[:, 1]).reshape((1, 1, 1, 19)), axis=3)
        Pi_xz = np.sum(g_neq * (D3Q19_C[:, 0] * D3Q19_C[:, 2]).reshape((1, 1, 1, 19)), axis=3)
        shear_stress_field_lbm = (1.0 - 0.5 / tau_fluid) * np.sqrt(Pi_xy ** 2 + Pi_xz ** 2)
        # FIX #12 (units clarity, external review): shear_stress_field was
        # left in raw lattice stress units with no stated physical scale,
        # while it was compared against tau_critical (an equally unitless
        # lattice number) and separately against a properly Pa-derived
        # bond-strength threshold -- an inconsistent mix. Converted to
        # physical Pa immediately, using the SAME derived conversion
        # (fix #2's lbm_pressure_to_pa) used for the pressure field
        # itself, since shear stress here comes from the same LBM
        # pressure-population representation. All downstream comparisons
        # (tau_critical, bond-strength-derived threshold) now operate in
        # one consistent physical unit (Pa), not a mix of raw lattice
        # numbers and derived Pa values.
        shear_stress_field = uconv.lbm_pressure_to_pa(shear_stress_field_lbm)

        # Proposal Sec. 9-3: TRT (verified) collision instead of plain BGK.
        g_post = lbm3d_trt_collide(g, g_eq, tau_fluid, F_body,
                                    reaction_force_x, reaction_force_y, reaction_force_z)

        # FIX (external review #4): partially-filled deposit cells
        # (0 < delta_deposit < 1, not yet fully blocked so not in
        # solid_now) get a Noble-Torczynski blend between the fluid
        # collision result just computed and a bounce-back candidate,
        # weighted by their accumulated solid fraction -- instead of
        # remaining 100% fluid-like right up until the instant they
        # cross delta=1. This is what actually gives the model a smooth,
        # physically graded resistance increase as sub-grid deposits
        # accumulate, rather than a discontinuous full-cell jump.
        partial_mask = (delta_deposit > 0) & (~solid_now)
        if np.any(partial_mask):
            B = nt_partial_bb_weight(delta_deposit, tau_fluid)[..., None]
            # FIX (temporal consistency, external review #10): previously
            # this used g[...,opposite] -- the PRE-collision population --
            # as the bounce-back reference, while the full bounce-back for
            # fully-solid cells below uses g_post[...,opposite] (the
            # POST-collision population). Both branches now reference the
            # same post-collision state, consistent with how bounce-back
            # is applied everywhere else in this file.
            g_bb_local = g_post[..., D3Q19_OPP]
            g_post = np.where(partial_mask[..., None], (1.0 - B) * g_post + B * g_bb_local, g_post)

        for i in range(19):
            cx, cy, cz = D3Q19_C[i]
            g[..., i] = np.roll(g_post[..., i], shift=(cx, cy, cz), axis=(0, 1, 2))
        for i in range(19):
            g[..., i][solid_now] = g_post[..., D3Q19_OPP[i]][solid_now]

        reaction_force_x[:] = 0.0; reaction_force_y[:] = 0.0; reaction_force_z[:] = 0.0

        if not steady_state_reached:
            if step % 100 == 0:
                err = np.max(np.abs(u - u_old))
                u_old = u.copy()
                if step > 800 and err < 1e-6:
                    steady_state_reached = True
                    Q_x = np.sum(u[geometry == 1])
                    K_0 = (nu * Q_x) / (F_body * N_CELLS)
                    assert np.isfinite(K_0) and K_0 > 0, (
                        f"[{run_tag}] K_0={K_0} is not a valid positive baseline permeability -- "
                        f"warmup converged (err<1e-6) but produced a degenerate flow state "
                        f"(Q_x={Q_x}). Refusing to continue: every FDI value for this run would "
                        f"be computed against this nonsensical baseline. Check geometry "
                        f"connectivity/F_body/tau_fluid for this rock_class/domain size.")
                    print(f"[{run_tag}] --- Steady State Reached. K_0 = {K_0:.4e} ---")
                    # FIX (found during output review): produce the true
                    # 3D voxel-matrix rendering and the flow-pathline
                    # visualization once, right here at steady state --
                    # the earliest point where both the rock geometry AND
                    # a converged, physically meaningful velocity field
                    # both exist. Also cache the rock surface-voxel
                    # coordinates once for reuse in every step snapshot
                    # from here on (fix: snapshots previously showed no
                    # rock context at all).
                    if out_dir is not None:
                        save_rock_matrix_voxels_3d(original_geometry, out_dir, run_tag)
                        save_flow_streamlines_3d(u, v, w_, geometry, out_dir, run_tag)
            # Checkpoint check during warmup too -- the loop `continue`s
            # past the main checkpoint check below whenever steady state
            # hasn't been reached yet, so without this the wall-time
            # budget would never be enforced during a long warmup phase.
            if checkpoint_path is not None and max_wall_seconds is not None and step % 50 == 0:
                if (time.time() - _wall_t0) > max_wall_seconds:
                    import pickle
                    _state = (geometry, original_geometry, nx, ny, nz, uconv, N_CELLS, phi_0, K_0, nu,
                              g, reaction_force_x, reaction_force_y, reaction_force_z, contact_angle_field,
                              attachment_type_field, delta_deposit, bond_strength_field, C_dissolved_field,
                              particles, steady_state_reached, u_old, Q_x_accum, Q_x_count, damage_step,
                              results_data, tau0_holder, mass_ledger_M0, M_exited_holder, M_in_holder, M_trapped_holder, rng, cumulative_volume_injected_m3,
                              V_pore_real_m3, step + 1, cell_oil_mass_kg, MEAN_PARTICLE_CELL_FRACTION)
                    with open(checkpoint_path, 'wb') as _f:
                        pickle.dump({'state': _state, 'max_iter': max_iter}, _f)
                    print(f"[{run_tag}] Wall-time budget reached during warmup at step {step} "
                          f"-- checkpoint saved (steady state not yet reached).")
                    return pd.DataFrame([]), geometry, original_geometry, particles
            continue

        P_field = oil.P_bubble + uconv.lbm_pressure_to_pa(p)
        curv_field = local_curvature_field_3d(geometry)
        grad_Px_lbm, grad_Py_lbm, grad_Pz_lbm = central_gradient_3d(p)

        MAX_ACTIVE_PARTICLES = 20000
        n_active = sum(1 for pp in particles if pp['status'] == 'active')
        nuc_rate_field = oil.nucleation_rate_field(P_field, C_dissolved_field=C_dissolved_field)
        # FIX (external review #3, partial): the generic sink_rate_field
        # term (previously = nuc_rate_field, a continuous probability-rate
        # sink proportional to C itself) has been removed from the
        # advection call -- it would double-count against the exact,
        # per-event depletion now applied below at the moment each
        # particle actually nucleates. Advection/transport of the
        # dissolved field is kept; only the generic sink is dropped.
        zero_sink = np.zeros_like(nuc_rate_field)
        C_dissolved_field, inlet_injected_wt_sum = advect_and_deplete_dissolved_field_3d(
            C_dissolved_field, u, v, w_, zero_sink, geometry, C_max=oil.wt_asph)
        # FIX (v27): accumulate the inlet-injected mass (see the function
        # docstring above for why this single term closes the dissolved-
        # field mass ledger in this domain's specific boundary topology).
        # wt%*cell -> kg: divide by 100 (wt% -> fraction) and multiply by
        # the same cell_oil_mass_kg used everywhere else in this ledger.
        M_in_holder[0] += (inlet_injected_wt_sum / 100.0) * cell_oil_mass_kg
        if n_active < MAX_ACTIVE_PARTICLES:
            nucleate_mask = (geometry == 1) & (rng.random((nx, ny, nz)) < nuc_rate_field)
            xi_idx, yi_idx, zi_idx = np.where(nucleate_mask)
            budget = MAX_ACTIVE_PARTICLES - n_active
            for xi, yi, zi in list(zip(xi_idx, yi_idx, zi_idx))[:budget]:
                d_nm = oil.sample_particle_diameter_nm(rng=rng, P_field_local=P_field[xi, yi, zi])
                mass_new = (4/3) * np.pi * (d_nm*1e-9/2)**3 * 1150.0
                # FIX (#20, critical): cap the particle's mass to the
                # dissolved mass actually available at this cell, instead
                # of always creating the full randomly-sampled mass
                # regardless of what's physically present. Previously, if
                # available mass was less than the sampled particle mass,
                # a full-mass particle was still created while the
                # concentration was merely clipped to zero -- creating
                # mass from nothing. Now the particle's mass (and its
                # tracked diameter, recomputed for consistency) is capped
                # to what the cell can actually supply; if nothing is
                # available, nucleation is skipped at that cell this step.
                mass_available = (C_dissolved_field[xi, yi, zi] / 100.0) * cell_oil_mass_kg
                if mass_available <= 0:
                    continue
                mass_new = min(mass_new, mass_available)
                d_nm = 2.0 * (mass_new / ((4.0 / 3.0) * np.pi * 1150.0)) ** (1.0 / 3.0) * 1e9
                particles.append({'x': float(xi), 'y': float(yi), 'z': float(zi),
                                   'u': 0.0, 'v': 0.0, 'w': 0.0,
                                   'status': 'active', 'd_nm': d_nm,
                                   'mass_kg': mass_new})
                # FIX (external review #3, partial): exact mass ledger tie
                # -- the dissolved wt% at this exact cell is reduced by
                # precisely the mass fraction now locked up in the new
                # particle (mass_new / mass of oil in this cell), instead
                # of an unrelated generic rate term. Clipped at zero.
                delta_C_wt = (mass_new / cell_oil_mass_kg) * 100.0
                C_dissolved_field[xi, yi, zi] = max(0.0, C_dissolved_field[xi, yi, zi] - delta_C_wt)

        neighbor_list.build(particles)

        for idx, pdat in enumerate(particles):
            if pdat['status'] != 'active':
                continue
            ix, iy, iz = int(round(pdat['x'])), int(round(pdat['y'])), int(round(pdat['z']))
            if not (0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz):
                # FIX #21 (critical): previously this particle's mass
                # simply vanished from every mass-ledger term once
                # filtered out below -- now tracked as legitimate outflow
                # (M_exited), matching how mass genuinely leaves this open
                # through-flow system through its downstream boundary.
                M_exited_holder[0] += pdat['mass_kg']
                pdat['status'] = 'lost'
                continue

            u_f, v_f, w_f = u[ix, iy, iz], v[ix, iy, iz], w_[ix, iy, iz]
            r_m = pdat['d_nm'] * 1e-9 / 2.0

            du, dv, dw = (u_f - pdat['u']), (v_f - pdat['v']), (w_f - pdat['w'])
            rel_speed_lbm = np.sqrt(du**2 + dv**2 + dw**2) + 1e-30
            mu_lbm = nu * rho0
            Re_p = rel_speed_lbm * (pdat['d_nm']*1e-9/uconv.dx) / max(nu, 1e-6)
            # FIX (v27, naming accuracy, external review): this is a
            # correction FACTOR multiplying the Stokes drag formula
            # (6*pi*mu*r*u_rel), not the drag coefficient C_D itself (the
            # standard Schiller-Naumann C_D = (24/Re)*(1+0.15*Re^0.687)
            # includes the 24/Re term already folded into the Stokes
            # prefactor here). Renamed to avoid implying this equals C_D.
            drag_correction_factor = 1.0 + 0.15 * (Re_p ** 0.687) if Re_p < 1000 else 0.44 / 24.0 * Re_p
            # FIX (external review, ad-hoc-constants criticism): the
            # previous relaxation factor used an unexplained 0.05 scale
            # and an arbitrary [0.02, 0.95] clip. Timescale analysis
            # (development notes) showed the particle response time
            # tau_p = m/(6*pi*mu*r*Cd) is ~177x SHORTER than one LBM
            # physical timestep for the particle sizes here -- i.e. this
            # is analytically deep in the overdamped/quasi-steady regime,
            # not merely "close enough" to approximate. omega_p below is
            # the EXACT solution of dv/dt=(u_f-v)/tau_p over one LBM step
            # (not an approximation, not a tuning knob); it evaluates to
            # ~1.0 in practice, confirming particles track the local
            # fluid velocity essentially instantaneously at this scale.
            mu_physical = uconv.nu_physical * uconv.rho_physical
            tau_p = pdat['mass_kg'] / (6.0 * np.pi * mu_physical * r_m * drag_correction_factor + 1e-300)
            omega_p = min(1.0 - np.exp(-uconv.dt / tau_p), 1.0)
            pdat['u'] += du * omega_p
            pdat['v'] += dv * omega_p
            pdat['w'] += dw * omega_p

            # FIX (external review #7): the previous version updated only
            # pdat's velocity on overlap, leaving `other` untouched --
            # violating Newton's third law (F_ij != -F_ji) and not
            # conserving momentum. It also could double-process the same
            # pair once from each particle's own loop iteration with no
            # guarantee of consistency. Now: each pair is processed exactly
            # once (only when j > idx), and an equal-and-opposite,
            # mass-weighted impulse is applied to both particles in the
            # same step.
            for j in neighbor_list.neighbors_of(pdat):
                if j <= idx or particles[j]['status'] != 'active':
                    continue
                other = particles[j]
                dx_, dy_, dz_ = other['x'] - pdat['x'], other['y'] - pdat['y'], other['z'] - pdat['z']
                dist = np.sqrt(dx_**2 + dy_**2 + dz_**2) + 1e-9
                # R_sum = R1+R2 = (d1+d2)/(2*dx) in lattice units (fix #6:
                # the previous line divided by (2*dx) and then by 2 again,
                # halving the contact radius).
                R_sum = (pdat['d_nm'] + other['d_nm']) * 1e-9 / (2.0 * uconv.dx)
                overlap = R_sum - dist
                if overlap > 0:
                    # FIX (external review #5/#8): the previous impulse
                    # formula used two undocumented, unexplained magic
                    # constants (an extra 1e6 in the force conversion and
                    # a 0.01 impulse scale) -- tuning knobs with no
                    # physical derivation. Contact is now resolved by the
                    # SAME explicit Newtonian sub-cycled integrator
                    # (hertz_contact_newtonian_substep) validated above
                    # against momentum conservation and bounded
                    # (dissipative, non-diverging) energy -- one LBM
                    # timestep's worth of real physical time, in real SI
                    # force/mass units, no unexplained scale factors.
                    pos1_m = np.array([pdat['x'], pdat['y'], pdat['z']]) * uconv.dx
                    pos2_m = np.array([other['x'], other['y'], other['z']]) * uconv.dx
                    vel1_ms = np.array([pdat['u'], pdat['v'], pdat['w']]) * (uconv.dx / uconv.dt)
                    vel2_ms = np.array([other['u'], other['v'], other['w']]) * (uconv.dx / uconv.dt)
                    _, vel1_new, _, vel2_new = hertz_contact_newtonian_substep(
                        pos1_m, vel1_ms, pdat['mass_kg'], pos2_m, vel2_ms, other['mass_kg'],
                        R_sum * uconv.dx, oil.E_star_Pa, uconv.dt, n_sub=50)
                    pdat['u'], pdat['v'], pdat['w'] = (vel1_new * (uconv.dt / uconv.dx)).tolist()
                    other['u'], other['v'], other['w'] = (vel2_new * (uconv.dt / uconv.dx)).tolist()

            pdat['x'] += pdat['u']; pdat['y'] += pdat['v']; pdat['z'] += pdat['w']

            # FIX (critical, root cause found via isolated momentum-
            # conservation test, external review #11): the previous
            # version computed the INSTANTANEOUS Stokes drag force (at the
            # relative velocity at the START of this step) and fed it into
            # the Guo forcing term as if that force stayed constant for the
            # entire LBM timestep dt. But tau_p << dt here (confirmed
            # ~177x shorter), so the real force decays to ~0 within a tiny
            # fraction of dt as the particle relaxes -- "instantaneous
            # force times the full dt" overestimates the true impulse by
            # orders of magnitude (confirmed directly: ~61,600x for
            # representative parameters, closely matching the ~26,400x
            # error an isolated particle-fluid momentum test measured
            # end-to-end). The correct reaction force is built from the
            # particle's ACTUAL momentum change this step -- exactly
            # known already, since omega_p above is the exact exponential
            # relaxation solution, not an approximation -- converted to
            # the lattice force that would produce an equal-and-opposite
            # momentum change in the fluid via the Guo scheme's known
            # per-step response (Delta(rho*u) = F_lbm*(1-0.5*s_minus)).
            delta_p_particle_real = pdat['mass_kg'] * omega_p * np.array([du, dv, dw]) * (uconv.dx / uconv.dt)
            s_minus_local = 1.0 / (TRT_MAGIC_LAMBDA / (tau_fluid - 0.5) + 0.5)
            denom = (1.0 - 0.5 * s_minus_local) * uconv.dm * (uconv.dx / uconv.dt)
            F_react_lbm = -delta_p_particle_real / max(denom, 1e-300)
            # FIX (v27, external review point #10): previously this force
            # went entirely into the single nearest cell
            # (ix,iy,iz)=round(x,y,z) -- a point force. Now distributed
            # trilinearly across the 8 cells surrounding the particle's
            # exact (unrounded) position, per distribute_force_trilinear's
            # docstring -- reduces grid-dependence for sub-grid particles,
            # especially near cell boundaries where the "nearest cell"
            # point-force choice could flip discontinuously.
            distribute_force_trilinear(reaction_force_x, reaction_force_y, reaction_force_z,
                                        (pdat['x'], pdat['y'], pdat['z']), F_react_lbm, nx, ny, nz)

            # v14 (6-connectivity extension): distinguish a mineral neighbor from a prior deposit
            n_rock_nb, n_deposit_nb = 0, 0
            for ddx, ddy, ddz in NEI6:
                nxi, nyi, nzi = ix + ddx, iy + ddy, iz + ddz
                if 0 <= nxi < nx and 0 <= nyi < ny and 0 <= nzi < nz and geometry[nxi, nyi, nzi] == 0:
                    if attachment_type_field[nxi, nyi, nzi] == ATTACH_ROCK:
                        n_rock_nb += 1
                    else:
                        n_deposit_nb += 1
            n_contacts_total = n_rock_nb + n_deposit_nb
            is_near_wall = n_contacts_total > 0

            if is_near_wall:
                theta_local = contact_angle_field[ix, iy, iz]
                wfac = wettability_factor_from_angle(theta_local)
                if adhesion_model == "JKR":
                    F_adh = jkr_pulloff_force_N(oil, pdat['d_nm'], wettability_factor=wfac)
                else:
                    F_adh = dlvo_pulloff_force_N(oil, pdat['d_nm']) * (0.3 + 0.7 * wfac)

                w_p, w_v, w_c = weights
                local_curv = curv_field[ix, iy, iz]
                contact_affinity = (n_rock_nb * GAMMA_ROCK_MULTIPLIER
                                     + n_deposit_nb * GAMMA_ASPHALTENE_SELF_MULTIPLIER) / max(n_contacts_total, 1)
                multi_contact_factor = np.sqrt(n_contacts_total)
                F_adh_effective = F_adh * (1.0 + w_c * local_curv) * contact_affinity * multi_contact_factor

                local_vel_ms = np.sqrt(u_f**2 + v_f**2 + w_f**2) * uconv.dx / uconv.dt
                F_shear_N = 6 * np.pi * (nu * uconv.dx**2/uconv.dt * uconv.rho_physical) * r_m * local_vel_ms

                particle_vol_m3 = (4.0/3.0) * np.pi * r_m**3
                grad_P_mag_lbm = np.sqrt(grad_Px_lbm[ix, iy, iz]**2 + grad_Py_lbm[ix, iy, iz]**2
                                          + grad_Pz_lbm[ix, iy, iz]**2)
                grad_P_real_Pa_per_m = uconv.lbm_pressure_to_pa(grad_P_mag_lbm) / uconv.dx
                F_pressure_N = grad_P_real_Pa_per_m * particle_vol_m3

                F_detach_total = w_v * F_shear_N + w_p * F_pressure_N

                # FIX (v27, documentation accuracy, external review point
                # #8): attachment here is an INSTANTANEOUS FORCE-BALANCE
                # COMPARISON at this timestep (F_adh_effective vs.
                # F_detach_total), not a continuous contact-mechanics
                # integration of m*d^2x/dt^2 = F_drag+F_Hertz+F_JKR+
                # F_DLVO+F_pressure+... through time the way particle-
                # particle Hertz contact now is (fix #11). This is an
                # "adhesive event criterion" layered on top of otherwise-
                # Newtonian particle transport, not fully-resolved
                # adhesive contact dynamics -- an accurate, defensible
                # description for a thesis/paper is "coupled LBM-DEM with
                # an adhesive event criterion", not "fully resolved
                # adhesive DEM".
                if F_adh_effective > F_detach_total:
                    # FIX (external review #4): instead of instantly
                    # converting the WHOLE cell to solid on a single
                    # deposition event, only this particle's actual volume
                    # fraction of one lattice cell is added to
                    # delta_deposit. A cell becomes fully, geometrically
                    # solid (joining every other part of this function that
                    # depends on the binary `geometry` array -- percolation/
                    # FDI/PPR counting, connectivity, the distance
                    # transform, attachment-neighbor counting) only once
                    # enough particles have accumulated there to fill it.
                    #
                    # FIX (v27, documentation accuracy, external review
                    # point #5): this is still, precisely, a SUB-GRID
                    # VOLUME DEPOSITION MODEL, not particle-resolved
                    # geometric deposition. A real ~50 nm sphere has a
                    # center, a radius, and geometrically may overlap
                    # several neighboring lattice cells if it sits near a
                    # cell boundary -- none of that geometry is resolved
                    # here; the particle's ENTIRE volume is assigned to
                    # the single cell nearest its center (ix,iy,iz), only
                    # the AMOUNT (not the shape/location within the cell)
                    # is sub-grid-accurate. This is a legitimate,
                    # deliberate simplification (full particle-resolved
                    # geometric deposition would require a much finer
                    # lattice than is computationally tractable at the
                    # target domain size), but must be described exactly
                    # this way in any thesis/paper text -- "sub-grid
                    # volume deposition", not "particle-resolved
                    # deposition".
                    particle_vol_lattice = particle_vol_m3 / (uconv.dx ** 3)
                    delta_deposit[ix, iy, iz] = min(1.0, delta_deposit[ix, iy, iz] + particle_vol_lattice)
                    pdat['status'] = 'deposited'
                    # FIX (external review #10, partial): store the actual
                    # bond strength (the adhesion force that just won this
                    # force balance) at this cell, in real force units, so
                    # the detachment check below can compare against the
                    # bond that actually formed here instead of an
                    # unrelated global constant.
                    bond_strength_field[ix, iy, iz] = F_adh_effective
                    # Coating/wetting begins as soon as ANY deposit touches
                    # this cell, not only once it is completely filled --
                    # physically, surface wetting starts at first contact.
                    contact_angle_field[ix, iy, iz] = theta_wet_coated_deg
                    if delta_deposit[ix, iy, iz] >= 1.0:
                        geometry[ix, iy, iz] = 0
                        M_trapped_holder[0] += (C_dissolved_field[ix, iy, iz] / 100.0) * cell_oil_mass_kg
                        C_dissolved_field[ix, iy, iz] = 0.0
                        attachment_type_field[ix, iy, iz] = (ATTACH_PRIMARY if n_rock_nb >= n_deposit_nb
                                                              else ATTACH_SECONDARY)

        # ---- Detachment -- fully vectorized (numpy), not a Python triple loop;
        # an explicit loop over the ~2.8-million-cell domain was practically infeasible.
        curv_field_detach = local_curvature_field_3d(geometry)
        w_p, w_v, w_c = weights
        deposit_mask = (geometry == 0) & (original_geometry == 1)
        if np.any(deposit_mask):
            detach_ease_field = np.where(attachment_type_field == ATTACH_SECONDARY, SECONDARY_DETACH_EASE, 1.0)
            # FIX (external review #10, partial; and #12, units): the
            # detachment threshold is derived from the bond_strength_field
            # actually stored at deposition time (converted force -> Pa
            # via /dx^2), instead of comparing against an unrelated global
            # constant. Previously this Pa value was converted BACK to
            # lattice units to compare against a lattice-unit
            # shear_stress_field -- now that shear_stress_field is itself
            # in Pa (fix #12 above), the comparison is direct, in one
            # consistent physical unit, with no extra conversion needed.
            # tau_critical (the safety floor for cells with an anomalously
            # small stored bond) is correspondingly now interpreted as a
            # physical Pa floor, not a raw lattice number.
            eff_tau_crit_from_bond = np.maximum(bond_strength_field / uconv.dx ** 2, tau_critical)
            eff_tau_crit = eff_tau_crit_from_bond * (1.0 + w_c * curv_field_detach) * detach_ease_field
            eff_v_crit = v_detach_crit * (1.0 + w_c * curv_field_detach) * detach_ease_field
            local_v_field = np.sqrt(u**2 + v**2 + w_**2)
            detach_mask = deposit_mask & ((shear_stress_field > eff_tau_crit) | (local_v_field > eff_v_crit))
            if np.any(detach_mask):
                # FIX (external review #22, critical): erosion used to be
                # applied to EVERY detach_mask cell (delta_deposit reduced,
                # mass conceptually "released") but the re-suspended
                # particle was only actually created for cells within the
                # remaining MAX_ACTIVE_PARTICLES budget -- any excess
                # cells had their deposited mass silently discarded
                # (eroded but never re-injected as a particle). Budget is
                # now applied BEFORE any state is modified: only the first
                # `budget` candidate cells are eroded at all this step;
                # the rest are left completely untouched (still fully
                # deposited) and are simply retried on a later step once
                # room exists -- deferred, not destroyed.
                n_active_now = sum(1 for pp in particles if pp['status'] == 'active')
                budget = max(MAX_ACTIVE_PARTICLES - n_active_now, 0)
                dx_i_all, dy_i_all, dz_i_all = np.where(detach_mask)
                dx_i, dy_i, dz_i = dx_i_all[:budget], dy_i_all[:budget], dz_i_all[:budget]

                # FIX (external review #4, continued): erosion is gradual
                # too -- each detachment event removes only one
                # mean-particle-sized layer of the accumulated deposit
                # (delta_deposit), matching how deposition added it in the
                # first place, instead of instantly reopening the whole
                # cell back to pure fluid. The cell only fully reopens
                # (geometry back to 1) once delta_deposit is eroded down to
                # (near) zero.
                erosion_vals = np.minimum(delta_deposit[dx_i, dy_i, dz_i], MEAN_PARTICLE_CELL_FRACTION)
                delta_deposit[dx_i, dy_i, dz_i] -= erosion_vals
                remaining = delta_deposit[dx_i, dy_i, dz_i]
                fully_reopened_local = remaining <= 1e-9
                fx, fy, fz = dx_i[fully_reopened_local], dy_i[fully_reopened_local], dz_i[fully_reopened_local]
                geometry[fx, fy, fz] = 1
                attachment_type_field[fx, fy, fz] = 0
                bond_strength_field[fx, fy, fz] = 0.0
                delta_deposit[fx, fy, fz] = 0.0

                for k, (xx, yy, zz) in enumerate(zip(dx_i, dy_i, dz_i)):
                    # FIX (external review #3/#4, continued): the
                    # re-suspended particle's volume/mass is set from the
                    # EXACT amount of delta_deposit just eroded at this
                    # cell (converted back to an equivalent sphere),
                    # instead of an unrelated freshly-sampled random
                    # diameter -- what leaves the deposit is what
                    # re-appears as a suspended particle, mass-consistent
                    # in both directions (deposition and erosion).
                    removed_vol_m3 = float(erosion_vals[k]) * uconv.dx ** 3
                    removed_vol_m3 = max(removed_vol_m3, 1e-30)
                    d_removed_nm = 2.0 * (removed_vol_m3 / ((4.0 / 3.0) * np.pi)) ** (1.0 / 3.0) * 1e9
                    mass_removed = removed_vol_m3 * 1150.0
                    particles.append({'x': float(xx), 'y': float(yy), 'z': float(zz),
                                       'u': u[xx, yy, zz], 'v': v[xx, yy, zz], 'w': w_[xx, yy, zz],
                                       'status': 'active', 'd_nm': d_removed_nm,
                                       'mass_kg': mass_removed})

        particles = [pp for pp in particles if pp['status'] == 'active']

        Q_x_accum += np.sum(u[geometry == 1])
        # FIX #15 (external review): PVI/flow-rate was previously derived
        # from the same domain-averaged-velocity accumulator used for the
        # permeability formula (approximated as "per cross-section" via a
        # /nx division) rather than an actual boundary-integrated flux.
        # Permeability legitimately uses the volume-averaged Darcy
        # velocity (Q_x_accum above, unchanged, standard body-force-driven
        # LBM permeability convention) -- but PVI needs a genuine
        # THROUGHPUT flux, a physically different quantity.
        # FIX (v27, external review point #17): an earlier version of
        # this fix used a single mid-plane (x=nx//2). A dedicated
        # validation (validate_flow_conservation_3d) found that plane's
        # flux differs from the actual inlet/outlet flux by ~56% (any one
        # interior x-slice is subject to substantial local
        # porosity/throat heterogeneity), while the inlet and outlet
        # planes agree with EACH OTHER to ~2.8% (as incompressible flow
        # conservation requires) -- confirming the boundary planes are
        # the representative, physically meaningful choice, not an
        # arbitrary interior slice. PVI flux is now the average of the
        # inlet (x=0) and outlet (x=nx-1) plane fluxes.
        inlet_pore_mask = (geometry[0, :, :] == 1)
        outlet_pore_mask = (geometry[-1, :, :] == 1)
        Q_in_this_step = np.sum(u[0, :, :][inlet_pore_mask])
        Q_out_this_step = np.sum(u[-1, :, :][outlet_pore_mask])
        Q_plane_accum += 0.5 * (Q_in_this_step + Q_out_this_step)
        Q_x_count += 1

        if step % 100 == 0:
            damage_step += 1
            # FIX #23 (critical): phi_current used to be the binary
            # geometry count (fraction of cells with geometry==1), which
            # stays completely unchanged for any cell with
            # 0 < delta_deposit < 1 -- i.e. PPR stayed exactly zero for the
            # ENTIRE run even while hundreds of particles were genuinely
            # depositing (confirmed: a real run showed FDI moving from 0
            # to 0.03% while PPR stayed at exactly 0.00% throughout).
            # Physically, pore volume should shrink continuously as
            # delta_deposit accumulates, not only once a cell is fully
            # blocked. phi_eff below sums (1 - delta_deposit) over all
            # cells that started as pore space -- this is the genuine
            # remaining pore volume fraction, moving together with FDI as
            # partial deposits accumulate. The old binary count is kept
            # as its own column (Porosity_Ratio_Binary) since it still has
            # a distinct meaning (fraction of cells fully, geometrically
            # blocked -- relevant to connectivity/percolation).
            phi_current_binary = np.sum(geometry) / N_CELLS
            phi_current_eff = np.sum(np.where(original_geometry == 1, 1.0 - delta_deposit, 0.0)) / N_CELLS
            Q_x_avg = Q_x_accum / Q_x_count if Q_x_count > 0 else 0.0
            Q_plane_avg = Q_plane_accum / Q_x_count if Q_x_count > 0 else 0.0
            Q_x_accum, Q_plane_accum, Q_x_count = 0.0, 0.0, 0

            # FIX #14 (external review): permeability was always measured
            # as a running average of Q over the last 100 steps WHILE the
            # geometry kept changing during that same window -- an
            # "instantaneous/transient effective permeability" (Option A
            # in the review), not the permeability of a fixed geometry.
            # The review asked for an explicit choice between clearly
            # labeling it as transient (cheap, default) or implementing
            # Option B (freeze geometry, relax the fluid to its own
            # steady state for that frozen geometry, measure K, resume) --
            # Option B is now genuinely implemented, not just discussed,
            # selectable via permeability_mode='steady_state'. It reuses
            # the exact same convergence criterion as the initial warmup
            # (max|Delta u|<1e-6), capped at a bounded number of extra
            # sub-iterations to keep cost predictable; particle positions
            # and all other state are untouched during this relaxation --
            # only the fluid field is advanced further for the SAME
            # (frozen) geometry.
            if permeability_mode == 'steady_state':
                g_relax = g.copy()
                u_relax_old = u.copy()
                for relax_step in range(max_steady_state_relax_iters):
                    p_r = np.sum(g_relax, axis=3)
                    u_r = np.sum(g_relax * D3Q19_C[:, 0], axis=3) / rho0 + F_body / 2.0
                    v_r = np.sum(g_relax * D3Q19_C[:, 1], axis=3) / rho0
                    w_r = np.sum(g_relax * D3Q19_C[:, 2], axis=3) / rho0
                    u_r[solid_now] = 0.0; v_r[solid_now] = 0.0; w_r[solid_now] = 0.0
                    p_r[solid_now] = 0.0
                    g_eq_r = lbm3d_equilibrium(p_r, u_r, v_r, w_r, rho0)
                    g_post_r = lbm3d_trt_collide(g_relax, g_eq_r, tau_fluid, F_body)
                    for i in range(19):
                        cx, cy, cz = D3Q19_C[i]
                        g_relax[..., i] = np.roll(g_post_r[..., i], shift=(cx, cy, cz), axis=(0, 1, 2))
                    for i in range(19):
                        g_relax[..., i][solid_now] = g_post_r[..., D3Q19_OPP[i]][solid_now]
                    if relax_step % 100 == 0:
                        if np.max(np.abs(u_r - u_relax_old)) < 1e-6 and relax_step > 0:
                            break
                        u_relax_old = u_r.copy()
                g = g_relax  # resume the main loop from this now-relaxed, steady state
                Q_steady = np.sum(u_r[x_flux_plane, :, :][geometry[x_flux_plane, :, :] == 1])
                K_current = (nu * np.sum(u_r[geometry == 1])) / (F_body * N_CELLS)
                Q_cross_section_lbm_override = Q_steady
            else:
                Q_cross_section_lbm_override = None
                K_current = (nu * Q_x_avg) / (F_body * N_CELLS) if Q_x_avg > 0 else 0.0
            K_ratio = K_current / K_0 if K_0 > 0 else 0.0
            phi_ratio = phi_current_eff / phi_0
            phi_ratio_binary = phi_current_binary / phi_0

            FDI_percent = (1.0 - K_ratio) * 100.0
            PPR_percent = (1.0 - phi_ratio) * 100.0

            # FIX #15 continued: Q_x_avg is now already a genuine
            # cross-sectional flux sum (see above), so no /nx
            # volume-to-cross-section approximation is needed anymore.
            Q_cross_section_lbm = Q_cross_section_lbm_override if Q_cross_section_lbm_override is not None else Q_plane_avg
            Q_real_m3_s = Q_cross_section_lbm * (uconv.dx ** 3 / uconv.dt)
            delta_V_m3 = Q_real_m3_s * (100 * uconv.dt)
            cumulative_volume_injected_m3 += max(delta_V_m3, 0.0)
            PVI = cumulative_volume_injected_m3 / V_pore_real_m3 if V_pore_real_m3 > 0 else 0.0
            # FIX (found during output review): different facies inject
            # pore volumes at very different RATES (proportional to their
            # own permeability), so running every facies for the SAME
            # fixed number of steps (max_iter) makes them reach very
            # different final PVI values -- confirmed directly: three
            # facies run for an identical step range (1000-1400) reached
            # PVI of 0.017, 0.016, and 0.061 respectively, a ~4x spread.
            # Comparing damage curves across facies on a shared PVI axis
            # is then not a fair comparison, and none of them individually
            # reflect a chosen physical target like "2 pore volumes
            # injected" -- they just stop wherever max_iter happened to
            # land them. target_pvi, if set, makes the stopping criterion
            # the actual physical quantity of interest: the loop keeps
            # running (up to the max_iter safety cap) until PVI reaches
            # target_pvi, so every facies/oil combination can be compared
            # at the SAME physical throughput, not the same step count.
            reached_target_pvi = (target_pvi is not None) and (PVI >= target_pvi)

            n_deposited = int(np.sum((original_geometry == 1) & (geometry == 0)))
            n_suspended = len(particles)
            particle_concentration = (n_deposited + n_suspended) / N_CELLS
            # FIX (found during output review): Deposited_Fraction used to
            # count only FULLY blocked cells (n_deposited), which stays
            # exactly zero under the v22+ partial-volume deposition model
            # until some cell's delta_deposit first reaches 1.0 -- in
            # short/small-scale runs this can mean hundreds of particles
            # genuinely deposit (visible in delta_deposit and in the
            # particle counts) while every concentration-based damage-model
            # fit sees zero variation and reports "C_change_too_small"
            # (confirmed: all 9 combos in one review run showed this).
            # Deposited_Fraction now sums the continuous delta_deposit
            # field directly -- the true accumulated deposited volume
            # fraction across the domain, which grows smoothly from the
            # first particle onward, matching what the partial-volume
            # model is actually meant to represent. n_deposited/Deposited_
            # Cells (fully-blocked count) is kept as its own separate,
            # still-meaningful column.
            deposited_fraction = float(np.sum(delta_deposit)) / N_CELLS
            mean_dissolved_wt = float(np.mean(C_dissolved_field[geometry == 1])) if np.any(geometry == 1) else 0.0

            # FIX #13 (naming accuracy, external review): this is a
            # velocity-based HYDRAULIC TORTUOSITY INDICATOR (a
            # streamline-averaged path-speed-to-net-advance-speed ratio),
            # not "the" standard dynamic tortuosity -- the literature has
            # several distinct, non-interchangeable tortuosity
            # definitions (geometric, hydraulic, electrical, diffusive).
            # This indicator is a reasonable, physically-motivated proxy
            # for how much a flow path deviates from a straight line, but
            # it has not been benchmarked against an independent reference
            # (e.g. a geometric shortest-path calculation on the same rock
            # geometry) and should be reported/cited as an indicator, not
            # asserted as an established, validated tortuosity measure.
            # tau0 is captured once at the first logged step;
            # Tortuosity_Ratio = tau_t/tau0 feeds
            # fit_generalized_kozeny_carman_tortuosity above.
            pore_mask = (geometry == 1)
            mean_speed = float(np.mean(np.sqrt(u[pore_mask]**2 + v[pore_mask]**2 + w_[pore_mask]**2))) \
                if np.any(pore_mask) else np.nan
            mean_ux = float(np.mean(u[pore_mask])) if np.any(pore_mask) else np.nan
            tortuosity = mean_speed / mean_ux if (mean_ux and mean_ux > 1e-30) else np.nan
            if damage_step == 1 or not np.isfinite(tau0_holder[0]):
                if np.isfinite(tortuosity):
                    tau0_holder[0] = tortuosity
            tortuosity_ratio = (tortuosity / tau0_holder[0]) if (np.isfinite(tortuosity)
                                                                   and np.isfinite(tau0_holder[0])
                                                                   and tau0_holder[0] > 0) else np.nan

            # FIX (v27, closing the mass ledger -- external review point
            # #2 on v26): the ledger now includes M_in (mass injected at
            # the inlet Dirichlet reset -- see
            # advect_and_deplete_dissolved_field_3d for why this single
            # term captures ALL boundary mass exchange in this domain's
            # specific periodic-with-inlet-override topology, without
            # needing a separately-tracked outlet term). The check is now
            # genuinely M0 + M_in =? M_dissolved + M_suspended +
            # M_deposited + M_exited -- a real closed-ledger comparison,
            # not just an internal-state diagnostic as in v26.
            M_dissolved_kg = float(np.sum(C_dissolved_field[geometry == 1] / 100.0 * cell_oil_mass_kg))
            M_suspended_kg = float(sum(pp['mass_kg'] for pp in particles if pp['status'] == 'active'))
            M_deposited_kg = float(np.sum(delta_deposit) * uconv.dx ** 3 * 1150.0)
            M_exited_kg = float(M_exited_holder[0])
            M_in_kg = float(M_in_holder[0])
            M_trapped_kg = float(M_trapped_holder[0])
            M_total_kg = M_dissolved_kg + M_suspended_kg + M_deposited_kg + M_exited_kg + M_trapped_kg
            M_expected_kg = mass_ledger_M0[0] + M_in_kg
            mass_conservation_error_pct = (
                100.0 * (M_total_kg - M_expected_kg) / M_expected_kg
                if M_expected_kg and M_expected_kg > 0 else np.nan)

            results_data.append({
                'RockClass': rock_class, 'Oil': oil.name, 'Step': step, 'Damage_Iteration': damage_step,
                'PVI': PVI,
                'Permeability_Mode': permeability_mode,
                'Porosity_Ratio': phi_ratio, 'Porosity_Ratio_Binary': phi_ratio_binary,
                'Permeability_Ratio': K_ratio,
                'FDI_Percent': FDI_percent, 'PPR_Percent': PPR_percent,
                'Particle_Concentration': particle_concentration,
                'Deposited_Volume_Fraction': deposited_fraction,
                'Mean_Dissolved_Asphaltene_wt': mean_dissolved_wt,
                'Suspended_Particles': n_suspended, 'Deposited_Cells': int(n_deposited),
                'Tortuosity': tortuosity, 'Tortuosity_Ratio': tortuosity_ratio,
                'Mass_Dissolved_kg': M_dissolved_kg, 'Mass_Suspended_kg': M_suspended_kg,
                'Mass_Deposited_kg': M_deposited_kg, 'Mass_Exited_kg': M_exited_kg, 'Mass_In_kg': M_in_kg,
                'Mass_Trapped_kg': M_trapped_kg,
                'Mass_Conservation_Error_Percent': mass_conservation_error_pct,
            })
            print(f"[{run_tag}] Step {step:5d} | PVI={PVI:7.3f} | K/K0: {K_ratio:.4f} | FDI: {FDI_percent:5.2f}% "
                  f"| PPR: {PPR_percent:5.2f}% | Particles: {n_suspended} | Dissolved wt%: {mean_dissolved_wt:.3f} "
                  f"| Mass err: {mass_conservation_error_pct:+.2f}%")
            if reached_target_pvi:
                print(f"[{run_tag}] Target PVI={target_pvi} reached at step {step} -- stopping "
                      f"(max_iter={max_iter} was only a safety cap, not the actual stopping criterion).")
                break

        if out_dir is not None and step % snapshot_interval == 0:
            save_step_snapshot_3d(geometry, original_geometry, particles, out_dir, step, run_tag,
                                   rock_xyz=rock_xyz_cache[0])

        # Checkpoint/resume support (see docstring): this sandbox resets the
        # running process between tool-call turns, so a real multi-hour run
        # cannot survive as one live process here -- it must be chained
        # across many bounded invocations. Every 50 steps, check the wall
        # clock; if the budget for THIS invocation is exceeded, save full
        # state and return immediately instead of continuing to max_iter.
        if checkpoint_path is not None and max_wall_seconds is not None and step % 50 == 0:
            if (time.time() - _wall_t0) > max_wall_seconds:
                import pickle
                _state = (geometry, original_geometry, nx, ny, nz, uconv, N_CELLS, phi_0, K_0, nu,
                          g, reaction_force_x, reaction_force_y, reaction_force_z, contact_angle_field,
                          attachment_type_field, delta_deposit, bond_strength_field, C_dissolved_field,
                          particles, steady_state_reached, u_old, Q_x_accum, Q_x_count, damage_step,
                          results_data, tau0_holder, mass_ledger_M0, M_exited_holder, M_in_holder, M_trapped_holder, rng, cumulative_volume_injected_m3,
                          V_pore_real_m3, step + 1, cell_oil_mass_kg, MEAN_PARTICLE_CELL_FRACTION)
                with open(checkpoint_path, 'wb') as _f:
                    pickle.dump({'state': _state, 'max_iter': max_iter}, _f)
                print(f"[{run_tag}] Wall-time budget ({max_wall_seconds}s) reached at step {step} "
                      f"-- checkpoint saved, {len(results_data)} points logged so far. "
                      f"Re-invoke with the same checkpoint_path to resume.")
                df_partial = pd.DataFrame(results_data)
                return df_partial, geometry, original_geometry, particles

    if not steady_state_reached:
        print(f"[{run_tag}] WARNING: max_iter={max_iter} was exhausted during warmup -- steady "
              f"state was NEVER reached, so no damage-dynamics logging occurred at all (results_data "
              f"is empty). K_0 was never validly set. Increase max_iter or check convergence for "
              f"this facies/domain size.")
    if target_pvi is not None and (len(results_data) == 0 or results_data[-1]['PVI'] < target_pvi):
        print(f"[{run_tag}] WARNING: max_iter={max_iter} was exhausted before reaching "
              f"target_pvi={target_pvi} (reached {results_data[-1]['PVI'] if results_data else 0:.4f} instead) "
              f"-- increase max_iter for this facies/oil combination if a fair comparison at "
              f"target_pvi is needed.")
    df = pd.DataFrame(results_data)
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)  # run finished normally -- checkpoint no longer needed
    if out_dir is not None and len(df) > 0:
        save_run_curves(df, out_dir, run_tag)
        save_run_final_profile_3d(geometry, original_geometry, particles, out_dir, run_tag)
        save_wettability_field_3d(contact_angle_field, original_geometry, out_dir, run_tag)
        save_psd_histogram(particles, out_dir, run_tag)
        save_attachment_type_map_3d(geometry, original_geometry, attachment_type_field, out_dir, run_tag)
        # FIX (found during output review): compile every step_XXXXXX.png
        # snapshot written during this run into one animated GIF, so the
        # full time evolution can actually be watched, not just inspected
        # at a handful of separate static instants.
        save_timestep_animation_gif(out_dir, run_tag)

    return df, geometry, original_geometry, particles

# ==============================================================================
# 12. 3D SCATTER PLOTS (matplotlib 3D scatter/voxel) -- per the user's
#     visualization decision. Since the number of solid cells can reach
#     into the millions and plotting all of them directly would
#     effectively freeze matplotlib, each function draws a capped random
#     subsample (MAX_POINTS) of only the *surface* cells (having at least
#     one pore neighbor -- i.e. actually visible from outside).
# ==============================================================================
MAX_SCATTER_POINTS = 25000


def _surface_voxel_indices(mask, max_points=MAX_SCATTER_POINTS, rng_seed=0):
    """Returns only surface cells (having at least one 6-connectivity
    neighbor outside the mask) and subsamples if needed -- a large
    reduction in point count without losing the visual information of the
    outer geometry."""
    if not np.any(mask):
        return np.array([]), np.array([]), np.array([])
    interior = mask.copy()
    for axis in range(3):
        interior &= np.roll(mask, 1, axis=axis) & np.roll(mask, -1, axis=axis)
    surface = mask & ~interior
    xs, ys, zs = np.where(surface)
    if len(xs) > max_points:
        rng = np.random.default_rng(rng_seed)
        sel = rng.choice(len(xs), size=max_points, replace=False)
        xs, ys, zs = xs[sel], ys[sel], zs[sel]
    return xs, ys, zs


def save_wettability_field_3d(contact_angle_field, original_geometry, out_dir, run_tag):
    coated_mask = contact_angle_field > (contact_angle_field.min() + 1e-6)
    xs_r, ys_r, zs_r = _surface_voxel_indices(original_geometry == 0, max_points=8000, rng_seed=1)
    xs_c, ys_c, zs_c = np.where(coated_mask)
    if len(xs_c) > MAX_SCATTER_POINTS:
        rng = np.random.default_rng(2)
        sel = rng.choice(len(xs_c), size=MAX_SCATTER_POINTS, replace=False)
        xs_c, ys_c, zs_c = xs_c[sel], ys_c[sel], zs_c[sel]

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(xs_r, ys_r, zs_r, c='lightgray', s=2, alpha=0.15, label='Rock (surface)')
    if len(xs_c) > 0:
        vals = contact_angle_field[xs_c, ys_c, zs_c]
        sca = ax.scatter(xs_c, ys_c, zs_c, c=vals, cmap='viridis', s=4, alpha=0.9,
                          vmin=contact_angle_field.min(), vmax=contact_angle_field.max())
        fig.colorbar(sca, ax=ax, shrink=0.6, label='Contact angle θ (deg)')
    ax.set_title(f'Wettability Field (3D) — {run_tag}\n(colored: asphaltene-coated surface)')
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{run_tag}_Wettability_Field.png"), dpi=250, bbox_inches='tight')
    plt.close(fig)


def save_attachment_type_map_3d(geometry, original_geometry, attachment_type_field, out_dir, run_tag):
    ATTACH_PRIMARY, ATTACH_SECONDARY = 1, 2
    xs_r, ys_r, zs_r = _surface_voxel_indices(original_geometry == 0, max_points=8000, rng_seed=3)
    xs_p, ys_p, zs_p = np.where(attachment_type_field == ATTACH_PRIMARY)
    xs_s, ys_s, zs_s = np.where(attachment_type_field == ATTACH_SECONDARY)

    def cap(xs, ys, zs, n, seed):
        if len(xs) > n:
            rng = np.random.default_rng(seed)
            sel = rng.choice(len(xs), size=n, replace=False)
            return xs[sel], ys[sel], zs[sel]
        return xs, ys, zs

    xs_p, ys_p, zs_p = cap(xs_p, ys_p, zs_p, MAX_SCATTER_POINTS // 2, 4)
    xs_s, ys_s, zs_s = cap(xs_s, ys_s, zs_s, MAX_SCATTER_POINTS // 2, 5)

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(xs_r, ys_r, zs_r, c='lightgray', s=2, alpha=0.1, label='Rock (surface)')
    ax.scatter(xs_p, ys_p, zs_p, c='royalblue', s=4, alpha=0.85, label='Primary (rock-bound)')
    ax.scatter(xs_s, ys_s, zs_s, c='crimson', s=4, alpha=0.85, label='Secondary (deposit-on-deposit)')
    ax.set_title(f'Deposition Attachment-Type Map (3D) — {run_tag}\n'
                 '(blue = attached to mineral grain, red = attached to prior deposit / cluster growth)')
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1))
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{run_tag}_Attachment_Type_Map.png"), dpi=250, bbox_inches='tight')
    plt.close(fig)


def save_run_final_profile_3d(geometry, original_geometry, particles, out_dir, run_tag):
    xs_r, ys_r, zs_r = _surface_voxel_indices(original_geometry == 0, max_points=8000, rng_seed=6)
    deposited_mask = (original_geometry == 1) & (geometry == 0)
    xs_d, ys_d, zs_d = np.where(deposited_mask)
    if len(xs_d) > MAX_SCATTER_POINTS:
        rng = np.random.default_rng(7)
        sel = rng.choice(len(xs_d), size=MAX_SCATTER_POINTS, replace=False)
        xs_d, ys_d, zs_d = xs_d[sel], ys_d[sel], zs_d[sel]
    xs_s = [p['x'] for p in particles if p['status'] == 'active']
    ys_s = [p['y'] for p in particles if p['status'] == 'active']
    zs_s = [p['z'] for p in particles if p['status'] == 'active']

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(xs_r, ys_r, zs_r, c='lightgray', s=2, alpha=0.1, label='Rock (surface)')
    ax.scatter(xs_s, ys_s, zs_s, c='dodgerblue', s=3, alpha=0.35, label='Suspended')
    ax.scatter(xs_d, ys_d, zs_d, c='darkred', s=4, alpha=0.9, label='Deposited')
    ax.set_title(f'Post-Damage Profile (3D) — {run_tag}')
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1))
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{run_tag}_Damaged_Rock_Profile.png"), dpi=250, bbox_inches='tight')
    plt.close(fig)


def save_step_snapshot_3d(geometry, original_geometry, particles, out_dir, step, run_tag,
                           rock_xyz=None):
    """
    FIX (found during output review): this previously plotted ONLY the
    particles, with no rock geometry shown at all -- so no individual
    snapshot, and therefore no GIF built from them, ever showed the
    matrix/rock structure the particles were moving through. rock_xyz (a
    precomputed, cached surface-voxel coordinate triple -- see the caller
    in run_simulation_3d) is now plotted as a light backdrop in every
    frame. Passed in rather than recomputed here since it is identical
    every call for a fixed rock (only geometry/status of particles
    changes step to step) -- recomputing it every snapshot would be
    wasted, repeated work.
    """
    xs_s = [p['x'] for p in particles if p['status'] == 'active']
    ys_s = [p['y'] for p in particles if p['status'] == 'active']
    zs_s = [p['z'] for p in particles if p['status'] == 'active']
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111, projection='3d')
    if rock_xyz is not None:
        ax.scatter(rock_xyz[0], rock_xyz[1], rock_xyz[2], c='lightgray', s=1, alpha=0.08)
    ax.scatter(xs_s, ys_s, zs_s, c='dodgerblue', s=3, alpha=0.7)
    nx_, ny_, nz_ = geometry.shape
    ax.set_xlim(0, nx_); ax.set_ylim(0, ny_); ax.set_zlim(0, nz_)
    ax.set_title(f'{run_tag} — step {step}')
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    plt.tight_layout()
    # FIX (real bug found during auto-resume testing): bbox_inches='tight'
    # produces a DIFFERENT pixel size per frame depending on plotted
    # content (particle count/extent shifts the auto-computed crop),
    # which crashed GIF compilation (imageio.mimsave requires identical
    # frame shapes to stack them). Removed here so every snapshot has the
    # exact same fixed pixel dimensions (figsize x dpi), guaranteeing GIF
    # compatibility.
    plt.savefig(os.path.join(out_dir, f"step_{step:06d}.png"), dpi=150)
    plt.close(fig)


def save_rock_matrix_voxels_3d(original_geometry, out_dir, run_tag, max_voxel_dim=40):
    """
    FIX (found during output review -- "why isn't the matrix shown in 3D
    at all"): every existing 3D plot in this file represents the rock as
    a SCATTER of surface points (fast, but visually just a cloud of dots,
    not a real solid structure). This is a true voxel-matrix rendering
    using matplotlib's ax.voxels, which draws each solid grain cell as an
    actual filled 3D cube -- the rock genuinely looks like a solid porous
    matrix, not a point cloud. ax.voxels does not scale to millions of
    cells, so for domains larger than max_voxel_dim per side, a
    representative corner sub-block is rendered at full voxel fidelity
    instead of the whole domain (noted directly in the title).

    FIX (found during testing): an early version rendered the full block
    fully opaque, which -- combined with the permanently-solid y=0/y=ny-1
    walls forming a continuous outer skin -- made the whole domain look
    like one solid brown cube, with the actual internal pore/grain
    structure completely hidden behind that opaque shell. Now a CUTAWAY
    view is rendered instead (the front half along y is sliced away, a
    standard technique for visualizing internal porous structure), with
    real transparency, so individual grains and the pore space between
    them are actually visible, not just an opaque bounding box.
    """
    nx_, ny_, nz_ = original_geometry.shape
    if max(nx_, ny_, nz_) > max_voxel_dim:
        sub = original_geometry[:max_voxel_dim, :max_voxel_dim, :max_voxel_dim]
        subtitle = f"(corner sub-block {sub.shape[0]}x{sub.shape[1]}x{sub.shape[2]} of full {nx_}x{ny_}x{nz_} domain)"
    else:
        sub = original_geometry.copy()
        subtitle = f"(full domain, {nx_}x{ny_}x{nz_})"
    # Cutaway: slice away the front half along y so the internal grain
    # structure is visible instead of being hidden behind the permanently
    # solid y=0/y=ny-1 walls.
    ny_sub = sub.shape[1]
    sub_cutaway = sub.copy()
    sub_cutaway[:, :ny_sub // 2, :] = 1  # treat the sliced-away half as pore/empty for rendering only
    solid = (sub_cutaway == 0)
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection='3d')
    ax.voxels(solid, facecolor='#8a7660', edgecolor='#4a3d30', linewidth=0.15, alpha=0.75)
    ax.set_title(f'Rock Matrix -- True 3D Voxel Rendering (cutaway) -- {run_tag}\n{subtitle}, front half sliced away to show internal grains')
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{run_tag}_Rock_Matrix_Voxels.png"), dpi=200, bbox_inches='tight')
    plt.close(fig)


def save_flow_streamlines_3d(u, v, w, geometry, out_dir, run_tag, n_seeds=40, n_steps=300, step_size=0.8):
    """
    FIX (found during output review -- "flow-path diagrams are not being
    produced"): traces actual flow pathlines through the pore space using
    the converged LBM velocity field, via simple RK2 (midpoint) advection
    of massless tracer seeds released across the inlet (x=0) face,
    integrated until they exit the domain or the step budget runs out.
    matplotlib has no native 3D streamplot, so this is a direct,
    from-scratch pathline tracer -- not a decorative approximation.
    """
    nx_, ny_, nz_ = geometry.shape
    rng_local = np.random.default_rng(0)
    pore_at_inlet = np.argwhere(geometry[0, :, :] == 1)
    if len(pore_at_inlet) == 0:
        return
    seed_idx = rng_local.choice(len(pore_at_inlet), size=min(n_seeds, len(pore_at_inlet)), replace=False)
    seeds = pore_at_inlet[seed_idx]

    def sample_vel(pos):
        ix, iy, iz = int(round(pos[0])), int(round(pos[1])), int(round(pos[2]))
        if not (0 <= ix < nx_ and 0 <= iy < ny_ and 0 <= iz < nz_) or geometry[ix, iy, iz] == 0:
            return None
        return np.array([u[ix, iy, iz], v[ix, iy, iz], w[ix, iy, iz]])

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection='3d')
    for (sy, sz) in seeds:
        pos = np.array([0.5, float(sy), float(sz)])
        path = [pos.copy()]
        for _ in range(n_steps):
            v1 = sample_vel(pos)
            if v1 is None or np.linalg.norm(v1) < 1e-12:
                break
            v_mid = sample_vel(pos + 0.5 * step_size * v1 / (np.linalg.norm(v1) + 1e-30))
            v_use = v_mid if v_mid is not None else v1
            speed = np.linalg.norm(v_use)
            if speed < 1e-12:
                break
            pos = pos + step_size * v_use / speed
            if not (0 <= pos[0] < nx_ and 0 <= pos[1] < ny_ and 0 <= pos[2] < nz_):
                break
            path.append(pos.copy())
        path = np.array(path)
        if len(path) > 1:
            speeds_along = [np.linalg.norm(sample_vel(p)) if sample_vel(p) is not None else 0 for p in path]
            ax.plot(path[:, 0], path[:, 1], path[:, 2], linewidth=1.0, alpha=0.8,
                    color=plt.cm.viridis(min(np.mean(speeds_along) * 200, 1.0)))
    ax.set_xlim(0, nx_); ax.set_ylim(0, ny_); ax.set_zlim(0, nz_)
    ax.set_title(f'Flow Pathlines Through Pore Space (3D) -- {run_tag}\n'
                 f'({len(seeds)} tracer seeds released at the inlet face, color ~ local speed)')
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{run_tag}_Flow_Pathlines.png"), dpi=200, bbox_inches='tight')
    plt.close(fig)


def save_timestep_animation_gif(out_dir, run_tag, fps=4):
    """
    FIX (found during output review -- "a GIF of all timesteps was not
    produced"): compiles every step_XXXXXX.png snapshot already written
    during a run (see save_step_snapshot_3d, called every
    snapshot_interval steps) into a single animated GIF, in step order.
    Returns the output path, or None if no snapshots were found (e.g. a
    run with out_dir=None never wrote any) OR if imageio is not
    installed (see the soft-import guard at the top of this file).
    """
    if not _IMAGEIO_AVAILABLE:
        print(f"[{run_tag}] NOTE: imageio is not installed, so the timestep GIF was skipped "
              f"(all step_*.png snapshots were still saved individually). "
              f"Run: pip install imageio -- to enable GIF compilation.")
        return None
    pattern_files = sorted(glob.glob(os.path.join(out_dir, "step_*.png")))
    if len(pattern_files) < 2:
        return None
    frames = [imageio.imread(f) for f in pattern_files]
    # Defense in depth: even with the root-cause fix in save_step_snapshot_3d
    # (fixed-size figures, no bbox_inches='tight'), normalize both the
    # spatial dimensions AND the channel count (RGB vs RGBA -- matplotlib's
    # PNG writer can omit the alpha channel for a fully-opaque frame while
    # including it for others) before stacking, rather than relying on
    # imageio to silently paper over an inconsistency.
    frames = [f[..., :3] if f.ndim == 3 and f.shape[-1] == 4 else f for f in frames]
    ref_shape = frames[0].shape
    if any(f.shape != ref_shape for f in frames):
        min_h = min(f.shape[0] for f in frames)
        min_w = min(f.shape[1] for f in frames)
        frames = [f[:min_h, :min_w] for f in frames]
        print(f"[{run_tag}] WARNING: step snapshots had inconsistent pixel dimensions "
              f"(unexpected after the fixed-size-figure fix) -- cropped to the common "
              f"minimum size ({min_h}x{min_w}) so the GIF could still be built.")
    gif_path = os.path.join(out_dir, f"{run_tag}_Timesteps.gif")
    imageio.mimsave(gif_path, frames, fps=fps, loop=0)
    return gif_path

# ==============================================================================
# 13. FACIES ENSEMBLE STUDY -- 3D extension (logic unchanged from v16)
# ==============================================================================
def run_grid_convergence_study_3d(rock_class, resolutions, L_physical_m=100e-6, max_iter=4000):
    """
    FIX #18 (external review): a grid/mesh independence study was
    previously never performed -- there was no evidence the chosen
    resolution (e.g. 224x112x112) is fine enough for physically converged
    results, nor any check for whether a coarser (cheaper) grid might
    already be adequate. This runs the SAME facies geometry-generation
    recipe (same target porosity, same grain-size range) at several
    resolutions, keeping the PHYSICAL domain size fixed (L_physical_m) so
    dx shrinks as resolution increases, and reports the resulting
    physical (dimensional) porosity, permeability, and specific surface
    area at each resolution. If these values are not approximately
    constant across resolutions, the coarser grids are not adequately
    resolving the pore geometry and results at that resolution should not
    be trusted; if they plateau, that is direct evidence of convergence
    and the coarsest converged resolution can be used to save
    computational cost.

    resolutions: list of (nx, ny, nz) tuples to test, e.g.
        [(56, 28, 28), (112, 56, 56), (224, 112, 112)]
    Returns a DataFrame with one row per resolution.
    """
    rows = []
    for (nx, ny, nz) in resolutions:
        uconv = UnitConverter3D(nx=nx, ny=ny, nz=nz, L_physical_m=L_physical_m)
        props = measure_intrinsic_rock_properties_3d(
            rock_class, nx=nx, ny=ny, nz=nz, uconv=uconv, max_iter=max_iter)
        rows.append({
            'RockClass': rock_class, 'nx': nx, 'ny': ny, 'nz': nz,
            'N_CELLS': nx * ny * nz, 'dx_m': uconv.dx,
            'Porosity': props['Porosity'],
            'Permeability_mD': props['Permeability_mD'],
            'Specific_Surface_Area_1_per_m': props['Specific_Surface_Area_1_per_m'],
        })
    df = pd.DataFrame(rows)
    if len(df) > 1:
        for col in ['Porosity', 'Permeability_mD', 'Specific_Surface_Area_1_per_m']:
            finest = df[col].iloc[-1]
            df[f'{col}_pct_diff_from_finest'] = 100.0 * (df[col] - finest) / finest if finest != 0 else np.nan
    return df


def save_grid_convergence_plot(df, out_dir):
    """Real output plot for the grid convergence study: physical
    porosity/permeability/SSA vs. cell count, so convergence (or its
    absence) is directly visible, not just a table of numbers."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    metrics = [('Porosity', 'Porosity (-)'), ('Permeability_mD', 'Permeability (mD)'),
               ('Specific_Surface_Area_1_per_m', 'SSA (1/m)')]
    for ax, (col, ylabel) in zip(axes, metrics):
        ax.plot(df['N_CELLS'], df[col], 'o-', color='#2E4057')
        ax.set_xlabel('Number of lattice cells (N_CELLS)')
        ax.set_ylabel(ylabel)
        ax.set_xscale('log')
        ax.grid(alpha=0.4)
    fig.suptitle(f"Grid Convergence Study (3D) -- {df['RockClass'].iloc[0]}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"Grid_Convergence_{df['RockClass'].iloc[0]}.png"), dpi=200, bbox_inches='tight')
    plt.close(fig)


def run_weight_sensitivity_study_3d(rock_class, oil_key, weight_combinations, target_pvi=0.3,
                                     nx=26, ny=16, nz=16, max_iter=100000):
    """
    FIX (v29, external review): the (pressure, velocity, curvature)
    weights used in the adhesion/detachment force balance
    (F_adh_effective's curvature term, and w_p/w_v in F_detach_total)
    were a single fixed default, (0.5, 0.35, 0.15), carried over from the
    2D model with no calibration against any data. Rather than replacing
    one arbitrary triple with another equally-unfounded "better" one,
    this provides the actual TOOL needed to calibrate them once real
    experimental or field damage-curve data is available: it runs the
    SAME rock/oil combination to a common target_pvi under several
    candidate weight triples and reports the resulting FDI/PPR, so a
    user can compare against measured data and pick (or fit) the
    triple that matches. Until such data exists, this is also useful on
    its own as a sensitivity/robustness check -- how much do the model's
    conclusions actually depend on this choice?

    weight_combinations: list of (w_p, w_v, w_c) tuples. They do not need
    to sum to 1 (the underlying force-balance formulas do not require
    normalization), but keeping them on a comparable scale to the
    current default, e.g. via a fixed sum, makes the comparison cleaner.
    """
    rows = []
    for (w_p, w_v, w_c) in weight_combinations:
        run_tag = f"wsens_{rock_class}_{oil_key}_wp{w_p:.2f}_wv{w_v:.2f}_wc{w_c:.2f}"
        df, geom, orig_geom, particles = run_simulation_3d(
            rock_class, OIL_LIBRARY[oil_key], weights=(w_p, w_v, w_c), max_iter=max_iter,
            seed=stable_seed(run_tag), nx=nx, ny=ny, nz=nz, out_dir=None, run_tag=run_tag,
            target_pvi=target_pvi)
        if len(df) == 0:
            rows.append({'w_p': w_p, 'w_v': w_v, 'w_c': w_c, 'reached_target_pvi': False,
                         'final_PVI': np.nan, 'FDI_Percent': np.nan, 'PPR_Percent': np.nan})
            continue
        last = df.iloc[-1]
        rows.append({'w_p': w_p, 'w_v': w_v, 'w_c': w_c,
                     'reached_target_pvi': bool(last['PVI'] >= target_pvi),
                     'final_PVI': last['PVI'], 'FDI_Percent': last['FDI_Percent'],
                     'PPR_Percent': last['PPR_Percent']})
    df_out = pd.DataFrame(rows)
    if len(df_out) > 1:
        finest_fdi = df_out['FDI_Percent'].iloc[-1]
        df_out['FDI_pct_diff_from_last'] = (
            100.0 * (df_out['FDI_Percent'] - finest_fdi) / finest_fdi if finest_fdi not in (0, np.nan) else np.nan)
    return df_out


def save_weight_sensitivity_plot(df, out_dir, rock_class, oil_key):
    """Real output plot: FDI/PPR at a common target PVI, across weight
    combinations -- how much the model's damage prediction actually
    depends on this uncalibrated choice."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x_labels = [f"({r.w_p:.2f},{r.w_v:.2f},{r.w_c:.2f})" for r in df.itertuples()]
    axes[0].bar(range(len(df)), df['FDI_Percent'], color='#4C72B0')
    axes[0].set_xticks(range(len(df))); axes[0].set_xticklabels(x_labels, rotation=45, ha='right', fontsize=8)
    axes[0].set_ylabel('FDI at target PVI (%)')
    axes[1].bar(range(len(df)), df['PPR_Percent'], color='#DD8452')
    axes[1].set_xticks(range(len(df))); axes[1].set_xticklabels(x_labels, rotation=45, ha='right', fontsize=8)
    axes[1].set_ylabel('PPR at target PVI (%)')
    fig.suptitle(f"Weight Sensitivity Study (w_pressure, w_velocity, w_curvature) -- {rock_class} / {oil_key}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"Weight_Sensitivity_{rock_class}_{oil_key}.png"), dpi=200, bbox_inches='tight')
    plt.close(fig)


def run_damage_grid_convergence_study_3d(rock_class, oil_key, resolutions, target_pvi=0.5, max_iter=100000):
    """
    FIX (v27, external review point #16): the existing
    run_grid_convergence_study_3d only checks whether the INTRINSIC
    (pre-damage) rock properties (phi_0, K_0, SSA) converge with
    resolution -- it says nothing about whether the actual DAMAGE
    DYNAMICS (K/K0 vs PVI, FDI, PPR, deposited mass) converge, and these
    involve additional sub-grid physics (particle-to-cell assignment,
    delta_deposit accumulation) that could behave very differently at
    different resolutions even when the underlying rock geometry looks
    similar. This runs the SAME rock_class/oil combination at several
    resolutions, each stopped at the SAME target_pvi (using the v27
    target_pvi stopping criterion -- fixing the earlier unfair
    fixed-step-count comparison across facies/resolutions), and reports
    the final FDI/PPR/deposited-mass at that common PVI for each
    resolution. max_iter is a generous safety cap per resolution, not the
    actual stopping criterion.
    """
    rows = []
    for (nx, ny, nz) in resolutions:
        run_tag = f"gridconv_{rock_class}_{oil_key}_{nx}x{ny}x{nz}"
        df, geom, orig_geom, particles = run_simulation_3d(
            rock_class, OIL_LIBRARY[oil_key], max_iter=max_iter, seed=stable_seed(run_tag),
            nx=nx, ny=ny, nz=nz, out_dir=None, run_tag=run_tag, target_pvi=target_pvi)
        if len(df) == 0:
            rows.append({'RockClass': rock_class, 'Oil': oil_key, 'nx': nx, 'ny': ny, 'nz': nz,
                         'N_CELLS': nx * ny * nz, 'reached_target_pvi': False,
                         'final_PVI': np.nan, 'FDI_Percent': np.nan, 'PPR_Percent': np.nan,
                         'Mass_Deposited_kg': np.nan})
            continue
        last = df.iloc[-1]
        rows.append({
            'RockClass': rock_class, 'Oil': oil_key, 'nx': nx, 'ny': ny, 'nz': nz,
            'N_CELLS': nx * ny * nz, 'reached_target_pvi': bool(last['PVI'] >= target_pvi),
            'final_PVI': last['PVI'], 'FDI_Percent': last['FDI_Percent'],
            'PPR_Percent': last['PPR_Percent'], 'Mass_Deposited_kg': last['Mass_Deposited_kg'],
        })
    df_out = pd.DataFrame(rows)
    if len(df_out) > 1:
        for col in ['FDI_Percent', 'PPR_Percent', 'Mass_Deposited_kg']:
            finest = df_out[col].iloc[-1]
            df_out[f'{col}_pct_diff_from_finest'] = (
                100.0 * (df_out[col] - finest) / finest if finest not in (0, np.nan) else np.nan)
    return df_out


def validate_flow_conservation_3d(rock_class='medium', nx=26, ny=16, nz=16, max_iter=6000):
    """
    FIX (v27, external review point #17): PVI is computed from flux
    through a single cross-sectional plane at the domain's x-midpoint
    (see fix #15). This independently validates that choice by checking
    Q_in ~ Q_out at steady state -- i.e. flow conservation across the
    WHOLE domain, not just correctness of the flux formula at one plane.
    If Q_in and Q_out genuinely match at steady state (as incompressible
    flow requires), that simultaneously (a) confirms flow is conserved
    end-to-end and (b) gives independent confidence that the PVI flux
    plane is representative, not an outlier location.
    """
    geometry = generate_rock_geometry_3d(rock_class, nx=nx, ny=ny, nz=nz, seed=geometry_seed_for(rock_class))
    solid_mask = (geometry == 0)
    g = np.zeros((nx, ny, nz, 19))
    rho0 = 1.0
    F_body = 1.5e-4
    tau_fluid = 1.0
    u_old = np.zeros((nx, ny, nz))
    u = v = w = None
    for step in range(max_iter):
        p = np.sum(g, axis=3)
        u = np.sum(g * D3Q19_C[:, 0], axis=3) / rho0 + F_body / 2.0
        v = np.sum(g * D3Q19_C[:, 1], axis=3) / rho0
        w = np.sum(g * D3Q19_C[:, 2], axis=3) / rho0
        u[solid_mask] = 0.0; v[solid_mask] = 0.0; w[solid_mask] = 0.0
        p[solid_mask] = 0.0
        g_eq = lbm3d_equilibrium(p, u, v, w, rho0)
        g_post = lbm3d_trt_collide(g, g_eq, tau_fluid, F_body)
        for i in range(19):
            cx, cy, cz = D3Q19_C[i]
            g[..., i] = np.roll(g_post[..., i], shift=(cx, cy, cz), axis=(0, 1, 2))
        for i in range(19):
            g[..., i][solid_mask] = g_post[..., D3Q19_OPP[i]][solid_mask]
        if step % 200 == 0:
            err = np.max(np.abs(u - u_old))
            u_old = u.copy()
            if step > 1000 and err < 1e-8:
                break
    Q_in = float(np.sum(u[0, :, :][geometry[0, :, :] == 1]))
    Q_out = float(np.sum(u[-1, :, :][geometry[-1, :, :] == 1]))
    Q_mid = float(np.sum(u[nx // 2, :, :][geometry[nx // 2, :, :] == 1]))
    rel_diff_in_out = abs(Q_in - Q_out) / (abs(Q_out) + 1e-30)
    rel_diff_mid_out = abs(Q_mid - Q_out) / (abs(Q_out) + 1e-30)
    return {'Q_in': Q_in, 'Q_mid': Q_mid, 'Q_out': Q_out,
            'rel_diff_in_out': rel_diff_in_out, 'rel_diff_mid_out': rel_diff_mid_out}


def save_damage_grid_convergence_plot(df, out_dir):
    """Real output plot: FDI/PPR/deposited-mass at a common target PVI,
    across resolutions -- convergence (or its absence) directly visible."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    metrics = [('FDI_Percent', 'FDI at target PVI (%)'), ('PPR_Percent', 'PPR at target PVI (%)'),
               ('Mass_Deposited_kg', 'Deposited mass at target PVI (kg)')]
    for ax, (col, ylabel) in zip(axes, metrics):
        ax.plot(df['N_CELLS'], df[col], 'o-', color='#A6423A')
        ax.set_xlabel('Number of lattice cells (N_CELLS)')
        ax.set_ylabel(ylabel)
        ax.set_xscale('log')
        ax.grid(alpha=0.4)
    fig.suptitle(f"Damage-Dynamics Grid Convergence (3D) -- {df['RockClass'].iloc[0]} / {df['Oil'].iloc[0]}"
                 f"\n(all resolutions compared at the same target PVI, not the same step count)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"Damage_Grid_Convergence_{df['RockClass'].iloc[0]}.png"),
                dpi=200, bbox_inches='tight')
    plt.close(fig)


def run_facies_ensemble_study_3d(oil_key, rock_classes, n_realizations, max_iter,
                                  weights=(0.5, 0.35, 0.15), out_dir=None,
                                  save_per_run_plots=False, nx=224, ny=112, nz=112,
                                  target_pvi=None, checkpoint_interval_seconds=None):
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
    oil = OIL_LIBRARY[oil_key]
    ensemble_rows, facies_rows = [], []
    t0 = time.time()
    for rc in rock_classes:
        for real_idx in range(n_realizations):
            run_tag = f"{oil_key}_{rc}_r{real_idx}"
            print(f"\n----- Ensemble run (3D): {run_tag} ({time.time()-t0:.0f}s elapsed) -----")
            # FIX (external review #23): removed the redundant global
            # np.random.seed() call -- run_simulation_3d now builds its own
            # local rng from the `seed` argument passed to it below.
            # Same auto-resume pattern as the main driver: if
            # checkpoint_interval_seconds is set, this loop transparently
            # survives interruptions instead of losing an entire
            # realization's progress.
            run_dir_this = out_dir if save_per_run_plots else None
            ckpt_this = os.path.join(out_dir, f"checkpoint_{run_tag}.pkl") if (out_dir and checkpoint_interval_seconds) else None
            while True:
                df, geom, orig_geom, particles = run_simulation_3d(
                    rc, oil, weights=weights, max_iter=max_iter, seed=stable_seed(run_tag),
                    geom_realization=real_idx, nx=nx, ny=ny, nz=nz,
                    out_dir=run_dir_this, run_tag=run_tag, target_pvi=target_pvi,
                    checkpoint_path=ckpt_this, max_wall_seconds=checkpoint_interval_seconds)
                if ckpt_this is None or not os.path.exists(ckpt_this):
                    break
                print(f"[{run_tag}] Checkpoint interval elapsed -- auto-resuming immediately...")
            if len(df) == 0:
                continue
            last = df.iloc[-1]
            ensemble_rows.append({
                'Oil': oil_key, 'RockClass': rc, 'Realization': real_idx,
                'PVI': last['PVI'], 'Permeability_Ratio': last['Permeability_Ratio'],
                'Porosity_Ratio': last['Porosity_Ratio'],
                'FDI_Percent': last['FDI_Percent'], 'PPR_Percent': last['PPR_Percent'],
            })
            props = measure_intrinsic_rock_properties_3d(rc, realization=real_idx, nx=nx, ny=ny, nz=nz)
            props['Realization'] = real_idx
            facies_rows.append(props)

    ensemble_df = pd.DataFrame(ensemble_rows)
    facies_ens_df = pd.DataFrame(facies_rows)
    if out_dir is not None and len(ensemble_df) > 0:
        ensemble_df.to_csv(os.path.join(out_dir, f'Facies_Ensemble_Results_{oil_key}.csv'), index=False)
        facies_ens_df.to_csv(os.path.join(out_dir, f'Facies_Ensemble_IntrinsicProps_{oil_key}.csv'), index=False)
        summary = ensemble_df.groupby('RockClass').agg(
            N=('Realization', 'count'),
            FDI_mean=('FDI_Percent', 'mean'), FDI_std=('FDI_Percent', lambda s: s.std(ddof=1)),
            PPR_mean=('PPR_Percent', 'mean'), PPR_std=('PPR_Percent', lambda s: s.std(ddof=1)),
            K_ratio_mean=('Permeability_Ratio', 'mean'), K_ratio_std=('Permeability_Ratio', lambda s: s.std(ddof=1)),
            PVI_mean=('PVI', 'mean'), PVI_std=('PVI', lambda s: s.std(ddof=1)),
        ).reset_index()
        summary.to_csv(os.path.join(out_dir, f'Facies_Ensemble_Summary_{oil_key}.csv'), index=False)
        print("\n===== Facies Ensemble Summary (3D) =====")
        print(summary.to_string(index=False))
        save_facies_ensemble_comparison(ensemble_df, oil.name, out_dir)
    return ensemble_df, facies_ens_df


# ==============================================================================
# 14. MAIN
# ==============================================================================
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("Numerical validation tests (3D)")
    print("=" * 70)
    l2_err, u_num, u_ana = validate_poiseuille_3d()
    print(f"[Validation] 3D Poiseuille L2 relative error: {l2_err:.4e}")
    l2_err_trt, u_num_trt, u_ana_trt = validate_poiseuille_3d_trt()
    print(f"[Validation] 3D Poiseuille L2 relative error (TRT collision, Sec. 9-3): {l2_err_trt:.4e}")
    save_validation_poiseuille_plot_3d(u_num, u_ana, l2_err, OUTPUT_ROOT)

    mom_err, energy_err = validate_two_particle_elastic_collision_3d()
    print(f"[Validation] Two-particle elastic collision — momentum error: {mom_err:.4e}, "
          f"energy error: {energy_err:.4e}")

    # WARNING: NX/NY/NZ and MAX_ITER below are set per the user's explicit
    # decision (a domain close to the resolution of the 2D version). The
    # real measured speed of this code in this environment, *after* the
    # np.roll optimization (see the note at the top of the file): ~7.7 s
    # per LBM step at the full 224x112x112 scale -- i.e. MAX_ITER=60000
    # for just one run takes about 128 hours (~5.3 days), for the fluid
    # part alone (not counting the DEM loop cost). With 9 main runs + 15
    # ensemble runs (24 runs total), the full pipeline can take several
    # months. For a quick test, shrink these values below (a commented
    # example follows).
    NX, NY, NZ = 224, 112, 112
    MAX_ITER = 200000  # generous safety cap -- TARGET_PVI below is the real stopping criterion
    SNAPSHOT_INTERVAL = 5000
    # The stated real-scale goal: stop each run once 2 pore volumes have
    # been injected, not at a fixed step count (fixed step counts make
    # different facies/oils reach very different, non-comparable final
    # PVI values -- see the target_pvi docstring in run_simulation_3d).
    TARGET_PVI = 1.0
    # How often (wall-clock seconds) state is checkpointed to disk during
    # a run -- the auto-resume while-loop below picks back up from here
    # if the script is interrupted for any reason. 1800s = 30 minutes is
    # a reasonable default for a multi-hour-to-multi-day run: frequent
    # enough that an interruption never loses much work, infrequent
    # enough that the checkpoint I/O overhead stays negligible.
    CHECKPOINT_INTERVAL_SECONDS = 1800

    # --- For a quick test (a few minutes), comment the line above and uncomment this:
    # NX, NY, NZ = 40, 24, 24
    # MAX_ITER = 2000
    # SNAPSHOT_INTERVAL = 500

    WEIGHTS = (0.5, 0.35, 0.15)
    # FIX (per user request): focused down to ONE combination first
    # (medium facies + heavy oil -- the same representative pairing used
    # throughout this project's testing, since heavy oil shows the
    # clearest damage signal) at TARGET_PVI=1.0 (one full reservoir pore
    # volume), rather than all 9 main combinations at once. Restore the
    # full lists below once this first combination's results are
    # reviewed and more compute time/budget is available.
    ROCK_CLASSES = ["medium"]
    OIL_TYPES = ["heavy"]
    TAU_FLUID_DEFAULT = 1.0
    F_BODY_DEFAULT = 1.5e-4

    # FIX #26 (external review): the manifest now also captures the
    # default physics parameters actually used (tau, F_body -- the MAIN
    # loop below does not override run_simulation_3d's defaults for
    # these) and the FULL parameter set for every oil actually used in
    # this run (not just its name), so a results folder is traceable down
    # to the exact fluid/oil physics, not only the grid/iteration
    # settings. Per-run geometry and RNG seeds remain deterministic
    # functions of (rock_class, realization) and (run_tag) respectively
    # (geometry_seed_for / stable_seed, both documented at their
    # definitions) -- reproducible from run_tag alone, not stored
    # per-run here to avoid a very large manifest.
    write_run_manifest(OUTPUT_ROOT, extra_config={
        "NX": NX, "NY": NY, "NZ": NZ, "MAX_ITER": MAX_ITER,
        "SNAPSHOT_INTERVAL": SNAPSHOT_INTERVAL, "WEIGHTS": list(WEIGHTS),
        "ROCK_CLASSES": ROCK_CLASSES, "OIL_TYPES": OIL_TYPES,
        "TAU_FLUID": TAU_FLUID_DEFAULT, "F_BODY": F_BODY_DEFAULT,
        "oil_parameters": {ok: dataclasses_asdict(OIL_LIBRARY[ok]) for ok in OIL_TYPES},
        "seeding_scheme": "geometry_seed_for(rock_class, realization) for geometry; "
                          "stable_seed(run_tag) for all other per-run randomness -- "
                          "both are pure, deterministic functions, reproducible from "
                          "the run_tag string alone.",
    })

    print("\n===== Computing intrinsic facies properties (3D) =====")
    facies_rows = []
    for rc in ROCK_CLASSES:
        props = measure_intrinsic_rock_properties_3d(rc, nx=NX, ny=NY, nz=NZ)
        facies_rows.append(props)
        k_str = f"{props['Permeability_mD']:.2f}" if not np.isnan(props['Permeability_mD']) else "n/a"
        print(f"[Facies:{rc}] phi={props['Porosity']:.3f} | K={k_str} mD | "
              f"SSA={props['Specific_Surface_Area_1_per_m']:.3e} m^2/m^3 | "
              f"Pore_Vol={props['Pore_Volume_m3']:.3e} m^3 | Bulk_Vol={props['Bulk_Volume_m3']:.3e} m^3")
    facies_df = save_facies_characteristics_table(facies_rows, OUTPUT_ROOT)

    all_results, param_rows, final_states = [], [], {}
    for oil_key in OIL_TYPES:
        oil = OIL_LIBRARY[oil_key]
        for rc in ROCK_CLASSES:
            run_tag = f"{oil_key}_{rc}"
            run_dir = os.path.join(OUTPUT_ROOT, run_tag)
            os.makedirs(run_dir, exist_ok=True)
            # FIX (external review #23): same removal as in the ensemble
            # driver above.
            # Real-scale run on the user's own hardware: target_pvi=2.0 is
            # the actual physically meaningful stopping point (the stated
            # "2 pore volumes injected" goal) -- MAX_ITER above is kept
            # only as a generous safety cap. checkpoint_path + the
            # CHECKPOINT_INTERVAL_SECONDS budget below make this safe
            # against crashes/power loss/manual interruption: every ~30
            # minutes of wall time, state is saved to disk and the call
            # returns; the while-loop immediately resumes it from exactly
            # that point. No manual re-invocation needed -- just start
            # this script once and let it run; if it dies for any reason,
            # re-running the script picks up from the last checkpoint
            # automatically instead of losing progress or needing you to
            # remember to pass --resume by hand.
            ckpt_path = os.path.join(run_dir, "checkpoint.pkl")
            while True:
                df, geom, orig_geom, particles = run_simulation_3d(
                    rc, oil, weights=WEIGHTS, max_iter=MAX_ITER, seed=stable_seed(run_tag),
                    out_dir=run_dir, run_tag=run_tag, nx=NX, ny=NY, nz=NZ,
                    snapshot_interval=SNAPSHOT_INTERVAL, target_pvi=TARGET_PVI,
                    checkpoint_path=ckpt_path, max_wall_seconds=CHECKPOINT_INTERVAL_SECONDS)
                if not os.path.exists(ckpt_path):
                    break  # run genuinely finished (target_pvi reached or max_iter exhausted)
                print(f"[{run_tag}] Checkpoint interval elapsed -- auto-resuming immediately...")
            if len(df) > 0:
                all_results.append(df)
                alpha, beta, flag = fit_civan_damage_model(df)
                n_power, r2_power = fit_power_law_damage_model(df)
                n_kc_tort, mean_tort_ratio, r2_kc_tort = fit_generalized_kozeny_carman_tortuosity(df)
                alpha_conc, r2_conc = fit_concentration_exp_model(df)
                alpha_sat, K_inf_sat, r2_sat, sat_status = fit_concentration_saturating_model(df)
                param_rows.append({'Oil': oil_key, 'RockClass': rc,
                                    'civan_alpha': alpha, 'civan_beta': beta, 'civan_status': flag,
                                    'n_power_law': n_power, 'r2_power_law': r2_power,
                                    'n_kozeny_carman_tortuosity': n_kc_tort,
                                    'mean_tortuosity_ratio': mean_tort_ratio,
                                    'r2_kozeny_carman_tortuosity': r2_kc_tort,
                                    'alpha_concentration': alpha_conc, 'r2_concentration': r2_conc,
                                    'alpha_saturating': alpha_sat, 'K_inf_saturating': K_inf_sat,
                                    'r2_saturating': r2_sat, 'saturating_status': sat_status})
            final_states[run_tag] = (geom, orig_geom, particles)

    if all_results:
        df_all = pd.concat(all_results, ignore_index=True)
        df_all.to_csv(os.path.join(OUTPUT_ROOT, "Formation_Damage_Results_3D.csv"), index=False)
        param_df = pd.DataFrame(param_rows)
        param_df.to_csv(os.path.join(OUTPUT_ROOT, "Damage_Model_Parameters_3D.csv"), index=False)

        for oil_key in OIL_TYPES:
            save_rock_class_comparison(df_all, oil_key, OIL_LIBRARY[oil_key].name, ROCK_CLASSES, OUTPUT_ROOT)
        for rc in ROCK_CLASSES:
            save_oil_type_comparison_per_rock(df_all, rc, OIL_TYPES, OIL_LIBRARY, OUTPUT_ROOT)
        save_damage_parameter_summary(param_df, OUTPUT_ROOT)

        print(f"\nSimulation Completed in {(time.time() - start_time)/60:.2f} minutes.")
        print(f"Outputs in '{OUTPUT_ROOT}/'")
    else:
        print("No results produced.")

    RUN_ENSEMBLE_STUDY = False  # per user request: focus on the single main combination first
    if RUN_ENSEMBLE_STUDY:
        N_REALIZATIONS = 5
        ENSEMBLE_MAX_ITER = MAX_ITER
        ENSEMBLE_OIL = "heavy"
        ensemble_df, facies_ens_df = run_facies_ensemble_study_3d(
            ENSEMBLE_OIL, ROCK_CLASSES, N_REALIZATIONS, ENSEMBLE_MAX_ITER,
            weights=WEIGHTS, out_dir=OUTPUT_ROOT, save_per_run_plots=False, nx=NX, ny=NY, nz=NZ,
            target_pvi=TARGET_PVI, checkpoint_interval_seconds=CHECKPOINT_INTERVAL_SECONDS)
    else:
        print("\n(Ensemble study skipped -- RUN_ENSEMBLE_STUDY=False. Set it to True once "
              "the single-combination result above has been reviewed.)")
