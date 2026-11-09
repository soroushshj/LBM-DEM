"""
================================================================================
LBM(HCZ)-DEM Formation Damage Model — v26 (GPU-resident, fused CUDA kernels)
================================================================================
بر پایه v22 با اصلاح فروپاشی عددی مشاهده‌شده در اجراهای نفت سنگین:

  مشکل v22 در اجرا:
    با رسوب زیاد، مسیر پیوستهٔ جریان (percolation) در هندسهٔ دوبعدی قطع
    می‌شد → Q_x≈0 → K/K0=0 → PVI و غلظت محلول nan می‌شدند و اجرا بی‌معنا
    ادامه می‌یافت.

  راه‌حل v23:
    ۱) توقف امن وقتی K/K0 < 0.02 یا percolation از بین رفته یا دبی≈0.
    ۲) محافظت کامل در برابر تقسیم بر صفر و انتشار nan در K، PVI، غلظت.
    ۳) HYDRO_VOL_BOOST از ۸ به ۵ کاهش یافت.
    ۴) C_asph_scale و d_mean نفت سنگین کمی متعادل‌تر شد تا انسداد کامل
       زودهنگام کمتر رخ دهد (ترتیب light < medium < heavy حفظ شده).

سایر قابلیت‌ها (جرم فیزیکی، Brownian، clustering، vectorized DEM، checkpoint)
حفظ شده‌اند.

خارج از محدوده (طبق پروپوزال): PC-SAFT، چندفازی، ۳D میکرو-CT، بازدارنده کامل.
================================================================================

v26 (GPU): کل حلقهٔ شبیه‌سازی -- LBM، میدان‌های غلظت/رسوب/ترشوندگی، و خودِ ذرات --
روی دستگاه (cupy) نگه داشته می‌شود؛ هیچ انتقال host<->device داخل حلقهٔ زمانی
نیست (فقط چند اسکالر در لحظهٔ ثبت لاگ). نقاط داغ با کرنل‌های CUDA فیوزشده
(collide+stream، advection، انحنا، گرادیان، هسته‌زایی، جذب سطحی، تماس هرتز)
اجرا می‌شوند. هر کرنل هنگام شروع با پیاده‌سازی مرجع آرایه‌ای تست می‌شود و در
صورت اختلاف/خطا به‌طور خودکار به مسیر مرجع برمی‌گردد. فیزیک و ترتیب عملیات
همان v25 است (تنها فرق: نمونه‌های تصادفی برداری‌اند، یعنی از نظر آماری
هم‌ارزند نه بیت‌به‌بیت). بدون GPU/cupy همین کد روی CPU (numpy) اجرا می‌شود.
"""

import numpy as np
try:
    import cupy as cp
    _CUPY_IMPORTED = True
except ImportError:
    cp = None
    _CUPY_IMPORTED = False


def gpu_is_available():
    """True only if cupy is installed AND a CUDA GPU is actually visible
    at runtime (import succeeding alone is not enough)."""
    if not _CUPY_IMPORTED:
        return False
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def get_array_module(*arrays):
    """cupy if any given array is a cupy array, else numpy -- lets
    shared functions (d2q9_equilibrium, d2q9_trt_collide, ...) work
    correctly regardless of which backend the CALLER uses."""
    if _CUPY_IMPORTED:
        for a in arrays:
            if isinstance(a, cp.ndarray):
                return cp
    return np


def to_numpy(a):
    """Move a cupy array back to host (no-op if already numpy) -- used
    wherever a GPU array needs to reach a CPU-only consumer (particle
    loop lookups, matplotlib, pandas, pickle)."""
    if _CUPY_IMPORTED and isinstance(a, cp.ndarray):
        return cp.asnumpy(a)
    return a
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
import os
import time
import zlib
import pickle
from dataclasses import dataclass, field
from scipy.optimize import curve_fit
from scipy import ndimage

start_time = time.time()
print("Initializing LBM(HCZ)-DEM Formation Damage Model (v26, GPU-resident + closed mass ledger + grain-shape models)...")

try:
    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _SCRIPT_DIR = os.getcwd()
OUTPUT_ROOT = os.path.join(_SCRIPT_DIR, "outputs_v26")
os.makedirs(OUTPUT_ROOT, exist_ok=True)


def stable_seed(tag, mod=100000):
    return zlib.crc32(tag.encode()) % mod


def geometry_seed_for(rock_class, realization=0):
    """
    v15: رفع ناسازگاری seed (یافته بند د بازبینی) -- قبلاً هر اجرا
    (oil×rock) هندسه سنگ را با seed مخصوص همان اجرا می‌ساخت
    (stable_seed(f"{oil}_{rock}"))، یعنی light_tight/medium_tight/
    heavy_low_quality هرکدام یک واقعیت تصادفی متفاوت از دانه‌بندی "low_quality"
    داشتند. این هم باعث می‌شد جدول Facies_Characteristics (که با seed
    دیگری ساخته می‌شد) دقیقاً معادل K0/phi0 داخلی هیچ‌کدام از سه اجرا
    نباشد، و هم -- مهم‌تر -- نمودار «مقایسه نوع نفت در رخساره ثابت» را
    با اختلاف تصادفی هندسه سنگ آلوده می‌کرد، نه فقط اثر خالص نوع نفت.
    اکنون هندسه سنگ فقط تابع rock_class است (یک seed پایدار و مشترک)،
    و رفتار تصادفی ذرات/هسته‌زایی همچنان با seed مخصوص هر اجرا
    (oil×rock) کنترل می‌شود -- یعنی سنگ زمینه ثابت می‌ماند و فقط سیال/
    فیزیک رسوب‌گذاری بین سه نفت تغییر می‌کند (مقایسه علّی درست).

    v16: رفع محدودیت «یک واقعیت تصادفی به‌ازای هر رخساره» (یافته بازبینی
    دوم) -- بررسی عمیق خروجی v15 نشان داد با تثبیت seed هندسه، نتیجهٔ
    «اثر رخساره» (کدام رخساره بیشترین FDI را دارد) کاملاً به همان یک
    نمونهٔ تصادفی خاص وابسته است و با نمونهٔ دیگر عوض می‌شود -- یعنی
    نمی‌شود دربارهٔ «اثر رخساره» از روی یک اجرا نتیجه‌گیری قطعی کرد.
    پارامتر realization اضافه شد تا بشود چند واقعیت تصادفی مستقل و
    قابل‌بازتولید از همان رخساره ساخت (geom_{rock}_r0, geom_{rock}_r1, ...)
    و آمار (میانگین±انحراف‌معیار) روی این مجموعه گزارش کرد، نه یک عدد
    منفرد. realization=0 عمداً همان تگ v15 (بدون پسوند) را حفظ می‌کند تا
    نتایج پایپ‌لاین اصلی (۹ ترکیب oil×rock تک‌واقعیتی) دست‌نخورده بماند.
    """
    tag = f"geom_{rock_class}" if realization == 0 else f"geom_{rock_class}_r{realization}"
    return stable_seed(tag)


# ==============================================================================
# 0. UNIT CONVERSION (کالیبراسیون به psi / mL·min⁻¹ / wt% طبق پروپوزال)
# ==============================================================================
PSI_TO_PA = 6894.76
GAS_CONSTANT_R = 8.314

D2Q9_C = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]])
D2Q9_W = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])
D2Q9_OPP = [0, 3, 4, 1, 2, 7, 8, 5, 6]
D2Q9_CS2 = 1.0 / 3.0
TRT_MAGIC_LAMBDA = 3.0 / 16.0


def d2q9_equilibrium(p, u, v, rho0=1.0):
    xp = get_array_module(p, u, v)
    g_eq = xp.empty(p.shape + (9,))
    u2 = u ** 2 + v ** 2
    for i in range(9):
        cx, cy = float(D2Q9_C[i, 0]), float(D2Q9_C[i, 1])
        eu = cx * u + cy * v
        g_eq[..., i] = float(D2Q9_W[i]) * (p + rho0 * (3.0 * eu + 4.5 * eu ** 2 - 1.5 * u2))
    return g_eq


def d2q9_trt_collide(g, g_eq, tau_plus, Fx_body, reaction_force_x=0.0, reaction_force_y=0.0):
    tau_minus = TRT_MAGIC_LAMBDA / (tau_plus - 0.5) + 0.5
    s_plus = 1.0 / tau_plus
    s_minus = 1.0 / tau_minus
    g_opp = g[..., D2Q9_OPP]
    geq_opp = g_eq[..., D2Q9_OPP]
    f_plus = 0.5 * (g + g_opp)
    f_minus = 0.5 * (g - g_opp)
    feq_plus = 0.5 * (g_eq + geq_opp)
    feq_minus = 0.5 * (g_eq - geq_opp)
    g_post = g - s_plus * (f_plus - feq_plus) - s_minus * (f_minus - feq_minus)
    for i in range(9):
        Fi = (1.0 - 0.5 * s_minus) * float(D2Q9_W[i]) * 3.0 * (
            float(D2Q9_C[i, 0]) * (Fx_body + reaction_force_x) + float(D2Q9_C[i, 1]) * reaction_force_y)
        g_post[..., i] += Fi
    return g_post


def nt_partial_bb_weight_2d(delta, tau):
    xp = get_array_module(delta)
    return xp.where(delta > 0, delta * (tau - 0.5) / ((1.0 - delta) + (tau - 0.5) + 1e-30), 0.0)


def hertz_contact_newtonian_substep(m1, m2, v1, v2, overlap0, R_eff, E_star, dt_total,
                                     damping_ratio=0.7, n_sub=50):
    if overlap0 <= 0:
        return v1, v2
    MIN_SANE_MASS_KG = 1e-24  # کوچک‌تر از یک مولکول آسفالتین واقعی -- لایهٔ محافظتی مستقل از سرریز تقسیم
    if m1 < MIN_SANE_MASS_KG or m2 < MIN_SANE_MASS_KG:
        return v1, v2
    # FIX (سرریز پیدا‌شده در اجرای واقعی): اگر دو ذره تقریباً در یک نقطه
    # هسته‌زایی کنند، فاصلهٔ محاسبه‌شده نزدیک صفر و overlap غیرواقعی بزرگ
    # می‌شود. یک همپوشانی واقعی هرگز از شعاع مؤثر دو ذره بیشتر نمی‌شود.
    overlap0 = min(overlap0, 2.0 * R_eff)
    m_eff = (m1 * m2) / (m1 + m2)
    k_hertz = (4.0 / 3.0) * E_star * np.sqrt(R_eff)
    omega_n = np.sqrt(max(k_hertz * np.sqrt(overlap0), 1e-30) / m_eff)
    n_sub_needed = int(np.clip(omega_n * dt_total / 0.15, n_sub, 2000))
    n_sub = n_sub_needed
    c_damp = 2.0 * damping_ratio * m_eff * omega_n
    dt_sub = dt_total / n_sub
    overlap = overlap0
    overlap_cap = max(overlap0 * 3.0, 1e-12)
    # PERF FIX: حلقهٔ زیرگام (تا ۲۰۰۰ تکرار به‌ازای هر تماس) عامل اصلی کندی
    # بود. همان محاسبات با همان ترتیب عملیات به تابع جدا منتقل شد که اگر
    # numba نصب باشد JIT می‌شود (~۱۰۰ برابر سریع‌تر)، وگرنه نسخهٔ پایتون
    # خالص (بدون سربار numpy روی اسکالر) اجرا می‌شود. نتیجه یکسان است.
    A_hertz = (4.0 / 3.0) * E_star * float(np.sqrt(R_eff))
    v1, v2 = _hertz_substep_loop(float(v1), float(v2), float(m1), float(m2),
                                 float(overlap), float(overlap_cap), A_hertz,
                                 float(c_damp), float(dt_sub), int(n_sub))
    return v1, v2


def _hertz_substep_loop_py(v1, v2, m1, m2, overlap, overlap_cap, A_hertz, c_damp, dt_sub, n_sub):
    v_rel = v1 - v2
    for _ in range(n_sub):
        if overlap <= 0:
            break
        # FIX (v21): v_rel = v1 - v2 > 0 یعنی نزدیک‌شدن (همان قرارداد فراخواننده).
        # قبلاً علامت میرایی و به‌روزرسانی overlap برعکس بود: ذرات در حال جداشدن
        # overlap بیشتری می‌گرفتند و تماس هرگز تمام نمی‌شد (همیشه ۲۰۰۰ زیرگام).
        F = A_hertz * overlap ** 1.5 + c_damp * v_rel
        if F < 0.0:
            F = 0.0
        a1 = -F / m1
        a2 = F / m2
        v1 += a1 * dt_sub
        v2 += a2 * dt_sub
        v_rel = v1 - v2
        overlap += v_rel * dt_sub
        if overlap < 0.0:
            overlap = 0.0
        if overlap > overlap_cap:
            overlap = overlap_cap
    return v1, v2


try:
    import numba as _numba
    _hertz_substep_loop = _numba.njit(cache=True)(_hertz_substep_loop_py)
    _NUMBA_OK = True
except Exception:
    _hertz_substep_loop = _hertz_substep_loop_py
    _NUMBA_OK = False
K_B = 1.380649e-23
N_A = 6.02214076e23
E_CHARGE = 1.602176634e-19
EPS0 = 8.854187817e-12
EPS_R_OIL = 2.3


@dataclass
class UnitConverter:
    """
    تبدیل واحد فیزیکی <-> شبکه (Lattice Units) بر اساس یک دامنه محاسباتی
    مقیاس-حفره (~صد میکرون) که ابعاد شبکه (nx,ny) را به آن نگاشت می‌کند.
    این کلاس تضمین می‌کند نیروهای فیزیکی (JKR، هرتز، درگ) که در واحد SI
    محاسبه می‌شوند، به‌درستی به واحد شبکه (که حل‌گر LBM با آن کار می‌کند)
    تبدیل شوند -- یکی از پیش‌نیازهای حیاتی هر مدل LBM-DEM کوپل‌شده.
    """
    nx: int
    ny: int
    L_physical_m: float = 450e-6       # طول فیزیکی دامنه -- بازکالیبره‌شده با اندازهٔ واقعی دانه (۱۲-۲۲.۵ میکرومتر) از تصاویر مقطع نازک
    rho_physical: float = 850.0        # چگالی نفت (kg/m^3)
    nu_physical: float = 5e-6          # ویسکوزیته سینماتیک نفت (m^2/s), نفت سبک تا متوسط
    tau_lbm: float = 1.0               # زمان آسایش لتیسی مطلوب

    def __post_init__(self):
        self.dx = self.L_physical_m / self.nx
        cs2 = 1.0 / 3.0
        nu_lbm = cs2 * (self.tau_lbm - 0.5)
        # nu_phys = nu_lbm * dx^2/dt  ->  dt = nu_lbm*dx^2/nu_phys
        self.dt = nu_lbm * self.dx ** 2 / self.nu_physical
        self.dm = self.rho_physical * self.dx ** 3

    def pressure_pa_to_lbm(self, P_pa):
        """فشار SI (Pa) -> واحد شبکه (چگالی×سرعت^2)."""
        return P_pa * (self.dt ** 2) / (self.dm / self.dx) if False else P_pa * self.dx * self.dt ** 2 / self.dm

    def force_N_to_lbm(self, F_newton):
        return F_newton * (self.dt ** 2) / (self.dm * self.dx)

    def velocity_ms_to_lbm(self, v_ms):
        return v_ms * self.dt / self.dx

    def flow_rate_mlmin_to_F_body(self, Q_mlmin, cross_section_um2=2500.0, target_u_lbm_max=0.02):
        """
        نگاشت تقریبی نرخ جریان حجمی (mL/min) به نیروی جسمی لتیسی، با فرض یک
        سطح مقطع نماینده منفذ (~50x50 میکرون به‌صورت پیش‌فرض). این یک تناظر
        دقیق تحلیلی نیست (که نیازمند حل کامل شبکه منفذی واقعی است) بلکه یک
        نگاشت مونوتون و مرتب است تا بازه ۰.۱-۱۰ mL/min پروپوزال به بازه‌ای
        امن و پایدار از F_body لتیسی (زیر آستانه ثبات عددی BGK) ترسیم شود.
        """
        Q_ref = 10.0  # mL/min مرجع بالای بازه
        scale = np.clip(Q_mlmin / Q_ref, 0.01, 1.0)
        return target_u_lbm_max * scale * 5e-4  # ضریب برای ماندن در محدوده F_body~1e-5..1e-4


# ==============================================================================
# 1. OIL PVT / THERMODYNAMIC ENVELOPE (بدون تغییر مفهومی نسبت به v4-v7)
# ==============================================================================
@dataclass
class OilPVT:
    name: str
    P_AOP_psi: float
    P_bubble_psi: float
    wt_asph: float                  # 0.1-5 wt% طبق بازه رسمی پروپوزال
    T_res: float = 373.15
    n_shape: float = 2.0
    C_asph_scale: float = 3e-5
    d_mean_nm: float = 50.0
    A_Hamaker: float = 6e-21
    ionic_strength_molL: float = 0.5
    zeta_potential_mV: float = -20.0
    gamma_surface_J_m2: float = 0.03
    E_star_Pa: float = 1.0e7
    rho_bubble_kg_m3: float = 850.0
    c_o_per_Pa: float = 1.2e-9
    alpha_T_per_K: float = 7e-4
    k_reflux: float = 0.35
    delta_asph_MPa_sqrt: float = 20.5
    delta_oil_ref_MPa_sqrt: float = 16.0
    delta_density_sensitivity: float = 0.02
    V_asph_m3_per_mol: float = 6e-4

    def __post_init__(self):
        self.P_AOP = self.P_AOP_psi * PSI_TO_PA
        self.P_bubble = self.P_bubble_psi * PSI_TO_PA

    # ---- v26: all field methods are array-module aware (numpy OR cupy), so the
    # whole thermodynamic chain runs wherever the pressure field lives. ----
    def oil_density_field(self, P_field, T=None):
        xp = get_array_module(P_field)
        T_eff = T if T is not None else self.T_res
        thermal_factor = float(np.exp(-self.alpha_T_per_K * (T_eff - self.T_res)))
        c_eff = xp.where(P_field >= self.P_bubble, self.c_o_per_Pa, self.c_o_per_Pa * (1.0 - self.k_reflux))
        return self.rho_bubble_kg_m3 * xp.exp(c_eff * (P_field - self.P_bubble)) * thermal_factor

    def oil_solubility_parameter_field(self, P_field, T=None):
        rho = self.oil_density_field(P_field, T=T)
        return self.delta_oil_ref_MPa_sqrt + self.delta_density_sensitivity * (rho - self.rho_bubble_kg_m3)

    def precipitation_envelope_field(self, P_field, T=None):
        xp = get_array_module(P_field)
        T_eff = T if T is not None else self.T_res
        delta_oil = self.oil_solubility_parameter_field(P_field, T=T_eff)
        delta_oil_at_AOP = float(self.oil_solubility_parameter_field(np.array(self.P_AOP), T=T_eff))
        dd = delta_oil - self.delta_asph_MPa_sqrt
        dd_AOP = delta_oil_at_AOP - self.delta_asph_MPa_sqrt
        MPA_TO_PA = 1e6
        chi = self.V_asph_m3_per_mol * (dd ** 2 - dd_AOP ** 2) * MPA_TO_PA / (GAS_CONSTANT_R * T_eff)
        S = 1.0 - xp.exp(-xp.maximum(chi, 0.0))
        S = xp.where((P_field >= self.P_AOP) | (P_field <= 0), 0.0, S)
        return xp.clip(S, 0.0, 1.0)

    def nucleation_rate_field(self, P_field, C_dissolved_field=None, dP=5e4):
        xp = get_array_module(P_field)
        S = self.precipitation_envelope_field(P_field)
        S_plus = self.precipitation_envelope_field(P_field + dP)
        S_minus = self.precipitation_envelope_field(xp.maximum(P_field - dP, 0.0))
        grad = xp.abs(S_plus - S_minus) / (2 * dP)
        C_ref = C_dissolved_field if C_dissolved_field is not None else self.wt_asph
        rate = self.C_asph_scale * S * (C_ref / 5.0) * (1.0 + 1e6 * grad)
        return xp.clip(rate, 0.0, 1.0)

    def kernel_scalars(self, T=None, dP=5e4):
        """Scalars consumed by the fused CUDA 'nucleation_rate' kernel; they
        are exactly the constants nucleation_rate_field() uses."""
        T_eff = T if T is not None else self.T_res
        d_aop = float(self.oil_solubility_parameter_field(np.array(self.P_AOP), T=T_eff))
        return dict(P_bubble=float(self.P_bubble), c_o=float(self.c_o_per_Pa), k_reflux=float(self.k_reflux),
                    rho_b=float(self.rho_bubble_kg_m3),
                    thermal=float(np.exp(-self.alpha_T_per_K * (T_eff - self.T_res))),
                    d_ref=float(self.delta_oil_ref_MPa_sqrt), d_sens=float(self.delta_density_sensitivity),
                    d_asph=float(self.delta_asph_MPa_sqrt),
                    dd_aop2=float((d_aop - self.delta_asph_MPa_sqrt) ** 2),
                    V_asph=float(self.V_asph_m3_per_mol), RT=float(GAS_CONSTANT_R * T_eff),
                    P_aop=float(self.P_AOP), dP=float(dP), C_scale=float(self.C_asph_scale))

    def sample_particle_diameter_nm(self, P_field_local=None, T=None):
        T_factor = np.clip(400.0 / self.T_res, 0.7, 1.5)
        asph_factor = np.clip(self.wt_asph / 5.0, 0.3, 1.5)
        if P_field_local is not None:
            S_local = float(self.precipitation_envelope_field(np.array(P_field_local), T=T))
            instability_factor = np.clip(0.7 + 0.6 * S_local, 0.7, 1.3)
        else:
            instability_factor = 1.0
        mu = np.log(self.d_mean_nm * T_factor * asph_factor * instability_factor)
        return float(np.random.lognormal(mean=mu, sigma=0.35))

    def sample_particle_diameters_vec(self, P_local, xp=None, T=None):
        """v26: vectorised version of sample_particle_diameter_nm for an array
        of local pressures (same lognormal law: mu from T, wt%, local
        instability; sigma=0.35). Draws come from xp.random."""
        xp = xp if xp is not None else get_array_module(P_local)
        T_factor = float(np.clip(400.0 / self.T_res, 0.7, 1.5))
        asph_factor = float(np.clip(self.wt_asph / 5.0, 0.3, 1.5))
        S_local = self.precipitation_envelope_field(P_local, T=T)
        inst = xp.clip(0.7 + 0.6 * S_local, 0.7, 1.3)
        mu = xp.log(self.d_mean_nm * T_factor * asph_factor * inst)
        return xp.exp(mu + 0.35 * xp.random.standard_normal(int(P_local.shape[0])))


# بازه‌های رسمی پروپوزال: فشار ۱۰۰۰-۵۰۰۰ psi، غلظت آسفالتین ۰.۱-۵ wt%
# v9: gamma_surface_J_m2 و E_star_Pa اکنون به‌ازای نوع نفت متفاوت‌اند (قبلاً
# هر سه نفت مقدار یکسان JKR داشتند که یعنی چسبندگی ذاتاً به نوع نفت حساس
# نبود -- فقط نرخ هسته‌زایی حساس بود). نفت سنگین‌تر (wt%asph بالاتر) آسفالتین
# چسبنده‌تر و توده رسوب نرم‌تر (E* کمتر) تولید می‌کند، طبق شواهد تجربی رایج
# در ادبیات رسوب آسفالتین.
# v14: اصلاح نقطه حباب (P_bubble). در نسخه قبلی نفت سنگین بالاترین نقطه
# حباب را داشت که برخلاف روند شناخته‌شده مخازن است: نفت سنگین معمولاً
# نسبت گاز محلول به نفت (GOR) پایین‌تری دارد و در نتیجه نقطه حباب پایین‌تری
# نسبت به نفت سبک نشان می‌دهد. اکنون ترتیب اصلاح شد: نفت سبک > نفت میانه >
# نفت سنگین (P_bubble)، هم‌سو با روند P_AOP که همچنان نفت سنگین > میانه >
# سبک است (پاکت رسوب‌گذاری آسفالتین پهن‌تر برای نفت‌های سنگین‌تر).
# v15: رفع نکته (الف) بازبینی -- در اجرای واقعی (۶۰۰۰۰ گام)، منحنی نفت
# سبک تقریباً صاف/بدون تغییر محسوس ماند (FDI زیر ۱٪ در هر سه رخساره)،
# چون هم wt_asph کم است هم C_asph_scale قبلی (1.5e-5) خیلی محافظه‌کارانه
# بود -- علاوه‌براین، اصلاح نقطه حباب (بند ۱) فاصله P_AOP-P_bubble نفت
# سبک را هم از ۱۰۰۰ به ۶۰۰ psi کاهش داد که پنجره فوق‌اشباع را تنگ‌تر کرد.
# C_asph_scale نفت سبک اکنون به 2.2e-5 افزایش یافت (هنوز واضحاً کمتر از
# 3e-5 نفت میانه -- ترتیب فیزیکی light < medium < heavy حفظ می‌شود) تا
# منحنی مقایسه نوع نفت (Oil_Type_Comparison) دینامیک قابل‌مشاهده‌ای هم
# برای نفت سبک نشان دهد، نه یک خط تقریباً صاف.
# v20: d_mean_nm از 50 به 120-200 nm افزایش یافت (هنوز در بازه گزارش‌شده
# آسفالتین nano-aggregate) تا حجم هر ذره بزرگ‌تر شود و bridging واقعی‌تر
# رخ دهد. C_asph_scale هم کمی تقویت شد تا در PVI~2 افت تراوایی قابل‌مشاهده
# باشد (ترتیب light < medium < heavy حفظ شده).
OIL_LIBRARY = {
    "light":  OilPVT(name="Light Oil (low wt%asph)", P_AOP_psi=3200, P_bubble_psi=2600,
                      wt_asph=0.8, n_shape=1.5, C_asph_scale=3.5e-5*100, A_Hamaker=4e-21,
                      d_mean_nm=120.0, gamma_surface_J_m2=0.015, E_star_Pa=1.5e7,
                      rho_bubble_kg_m3=760.0, delta_oil_ref_MPa_sqrt=15.0),
    "medium": OilPVT(name="Medium Oil", P_AOP_psi=3600, P_bubble_psi=2200,
                      wt_asph=2.5, n_shape=2.0, C_asph_scale=5.0e-5*100, A_Hamaker=6e-21,
                      d_mean_nm=150.0, gamma_surface_J_m2=0.030, E_star_Pa=1.0e7,
                      rho_bubble_kg_m3=850.0, delta_oil_ref_MPa_sqrt=16.0),
    # v23: کمی متعادل‌تر تا در دامنهٔ دوبعدی انسداد کامل زودهنگام رخ ندهد
    "heavy":  OilPVT(name="Heavy Oil (high wt%asph)", P_AOP_psi=4300, P_bubble_psi=1800,
                      wt_asph=4.8, n_shape=3.0, C_asph_scale=6.5e-5*100, A_Hamaker=9e-21,
                      d_mean_nm=180.0, gamma_surface_J_m2=0.050, E_star_Pa=6.0e6,
                      rho_bubble_kg_m3=950.0, delta_oil_ref_MPa_sqrt=17.0),
}

# ==============================================================================
# 4b. GPU KERNELS (v26) -- fused CUDA kernels for the hot loops
# ==============================================================================
# Why: the grid (300x150) is small, so a numpy-style GPU port is limited by
# kernel-LAUNCH latency (hundreds of tiny elementwise launches per step), not
# by arithmetic. These RawKernels fuse the hot loops into a handful of
# launches per step:
#     lbm_collide      moments + equilibrium + TRT collision + body/reaction
#                      force + Noble-Torczynski partial bounce-back + shear
#     lbm_stream       streaming (periodic) + solid-node bounce-back
#     attraction_field per-cell nearest-solid search (7x7 window)
#     nucleation_rate  Flory-Huggins envelope + nucleation rate (3 evaluations)
#     hertz_pairs      Newtonian sub-stepped Hertz contact, one thread/pair
#     advect_step      dissolved-asphaltene donor-cell advection + open outlet
#     curvature_raw    solid-curvature (Laplacian) field
#     central_grad     central pressure gradient
# Every kernel has a pure-array (numpy/cupy) reference implementation in this
# file; at start-up on a real GPU each kernel is SELF-TESTED against its
# reference and silently replaced by the reference path if it disagrees or
# fails to compile (so a kernel bug can never silently corrupt a run).
#
# The kernel source below is plain C-compatible CUDA (the macro KERNEL expands
# to `extern "C" __global__` for NVRTC), so the same text can be compiled with
# a normal C compiler and verified on a CPU -- that is how it was validated
# before shipping.
_KERNEL_COMMON = r"""
#define TID() ((long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x)
"""

_KERNEL_LBM = r"""
KERNEL void lbm_collide(const double* g, const double* delta, const int* geom,
                        const double* rfx, const double* rfy,
                        double* g_post, double* u_out, double* v_out, double* p_out, double* shear_out,
                        const int nx, const int ny, const double F_body, const double tau_plus,
                        const double rho0, const double hydro_boost, const double magic_lambda)
{
    const long long n = TID();
    if (n >= (long long)nx * (long long)ny) return;
    const int CX[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
    const int CY[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
    const int OPP[9] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
    const double W[9] = {4.0/9.0, 1.0/9.0, 1.0/9.0, 1.0/9.0, 1.0/9.0, 1.0/36.0, 1.0/36.0, 1.0/36.0, 1.0/36.0};
    double gl[9], geq[9], gp[9];
    int q;
    for (q = 0; q < 9; ++q) gl[q] = g[n * 9 + q];
    const int solid = (geom[n] == 0);
    double p = 0.0, mx = 0.0, my = 0.0;
    for (q = 0; q < 9; ++q) { p += gl[q]; mx += gl[q] * CX[q]; my += gl[q] * CY[q]; }
    double u = mx / rho0 + F_body / 2.0;
    double v = my / rho0;
    if (solid) { u = 0.0; v = 0.0; p = 0.0; }
    const double u2 = u * u + v * v;
    double pi_xy = 0.0;
    for (q = 0; q < 9; ++q) {
        const double eu = CX[q] * u + CY[q] * v;
        geq[q] = W[q] * (p + rho0 * (3.0 * eu + 4.5 * eu * eu - 1.5 * u2));
        pi_xy += (gl[q] - geq[q]) * CX[q] * CY[q];
    }
    const double tau_minus = magic_lambda / (tau_plus - 0.5) + 0.5;
    const double s_plus = 1.0 / tau_plus;
    const double s_minus = 1.0 / tau_minus;
    const double fx = F_body + rfx[n];
    const double fy = rfy[n];
    for (q = 0; q < 9; ++q) {
        const int o = OPP[q];
        const double fp = 0.5 * (gl[q] + gl[o]);
        const double fm = 0.5 * (gl[q] - gl[o]);
        const double fep = 0.5 * (geq[q] + geq[o]);
        const double fem = 0.5 * (geq[q] - geq[o]);
        double val = gl[q] - s_plus * (fp - fep) - s_minus * (fm - fem);
        const double Fi = (1.0 - 0.5 * s_minus) * W[q] * 3.0 * (CX[q] * fx + CY[q] * fy);
        gp[q] = val + Fi;
    }
    /* Noble-Torczynski partial bounce-back (hydrodynamic boost of sub-cell deposits) */
    double dh = delta[n] * hydro_boost;
    if (dh > 1.0) dh = 1.0;
    if (dh > 0.0 && !solid) {
        const double B = dh * (tau_plus - 0.5) / ((1.0 - dh) + (tau_plus - 0.5) + 1e-30);
        double gb[9];
        for (q = 0; q < 9; ++q) gb[q] = (1.0 - B) * gp[q] + B * gp[OPP[q]];
        for (q = 0; q < 9; ++q) gp[q] = gb[q];
    }
    for (q = 0; q < 9; ++q) g_post[n * 9 + q] = gp[q];
    u_out[n] = u; v_out[n] = v; p_out[n] = p;
    shear_out[n] = (1.0 - 0.5 / tau_plus) * fabs(pi_xy);
}

KERNEL void lbm_stream(const double* g_post, const int* geom, double* g_out, const int nx, const int ny)
{
    const long long n = TID();
    if (n >= (long long)nx * (long long)ny) return;
    const int CX[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
    const int CY[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
    const int OPP[9] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
    const int i = (int)(n / ny);
    const int j = (int)(n % ny);
    int q;
    if (geom[n] == 0) {
        for (q = 0; q < 9; ++q) g_out[n * 9 + q] = g_post[n * 9 + OPP[q]];
    } else {
        for (q = 0; q < 9; ++q) {
            const int si = (i - CX[q] + nx) % nx;
            const int sj = (j - CY[q] + ny) % ny;
            g_out[n * 9 + q] = g_post[((long long)si * ny + sj) * 9 + q];
        }
    }
}
"""

_KERNEL_DEM = r"""
KERNEL void attraction_field(const int* geom, double* min_d, double* anx, double* any_,
                             const int nx, const int ny)
{
    const long long n = TID();
    if (n >= (long long)nx * (long long)ny) return;
    const int i = (int)(n / ny);
    const int j = (int)(n % ny);
    double md = 1e9, ax = 0.0, ay = 0.0;
    int ddx, ddy;
    for (ddx = -3; ddx <= 3; ++ddx) {
        for (ddy = -3; ddy <= 3; ++ddy) {
            const int ni = i + ddx;
            const int nj = j + ddy;
            if (ni < 0 || ni >= nx || nj < 0 || nj >= ny) continue;
            if (geom[(long long)ni * ny + nj] != 0) continue;
            const double dc = sqrt((double)(ddx * ddx + ddy * ddy)) + 1e-9;
            if (dc < md) { md = dc; ax = -ddx / dc; ay = -ddy / dc; }
        }
    }
    min_d[n] = md; anx[n] = ax; any_[n] = ay;
}

KERNEL void nucleation_rate(const double* P, const double* C, double* rate, const long long N,
                            const double P_bubble, const double c_o, const double k_reflux,
                            const double rho_b, const double thermal, const double d_ref,
                            const double d_sens, const double d_asph, const double dd_aop2,
                            const double V_asph, const double RT, const double P_aop,
                            const double dP, const double C_scale)
{
    const long long n = TID();
    if (n >= N) return;
    double S3[3];
    double Pk[3];
    Pk[0] = P[n];
    Pk[1] = P[n] + dP;
    Pk[2] = (P[n] - dP > 0.0) ? (P[n] - dP) : 0.0;
    int k;
    for (k = 0; k < 3; ++k) {
        const double Pp = Pk[k];
        const double c_eff = (Pp >= P_bubble) ? c_o : c_o * (1.0 - k_reflux);
        const double rho = rho_b * exp(c_eff * (Pp - P_bubble)) * thermal;
        const double dl = d_ref + d_sens * (rho - rho_b);
        const double dd = dl - d_asph;
        double chi = V_asph * (dd * dd - dd_aop2) * 1e6 / RT;
        if (chi < 0.0) chi = 0.0;
        double S = 1.0 - exp(-chi);
        if (Pp >= P_aop || Pp <= 0.0) S = 0.0;
        if (S < 0.0) S = 0.0;
        if (S > 1.0) S = 1.0;
        S3[k] = S;
    }
    const double grad = fabs(S3[1] - S3[2]) / (2.0 * dP);
    double r = C_scale * S3[0] * (C[n] / 5.0) * (1.0 + 1e6 * grad);
    if (r < 0.0) r = 0.0;
    if (r > 1.0) r = 1.0;
    rate[n] = r;
}

KERNEL void hertz_pairs(const double* m1, const double* m2, const double* v1, const double* v2,
                        const double* ov0, const double* Reff, double* v1_out, const long long N,
                        const double E_star, const double dt_total, const double damping_ratio,
                        const double n_sub_min, const double n_sub_max)
{
    const long long n = TID();
    if (n >= N) return;
    const double a_m1 = m1[n], a_m2 = m2[n];
    double a1 = v1[n], a2 = v2[n];
    v1_out[n] = a1;
    if (!(ov0[n] > 0.0 && a_m1 >= 1e-24 && a_m2 >= 1e-24)) return;
    const double R = Reff[n];
    double ov = ov0[n];
    if (ov > 2.0 * R) ov = 2.0 * R;
    const double m_eff = (a_m1 * a_m2) / (a_m1 + a_m2);
    const double A = (4.0 / 3.0) * E_star * sqrt(R);
    double inner = A * sqrt(ov);
    if (inner < 1e-30) inner = 1e-30;
    const double omega = sqrt(inner / m_eff);
    double nsd = omega * dt_total / 0.15;
    if (nsd < n_sub_min) nsd = n_sub_min;
    if (nsd > n_sub_max) nsd = n_sub_max;
    const int n_sub = (int)nsd;
    const double c = 2.0 * damping_ratio * m_eff * omega;
    const double dts = dt_total / n_sub;
    double cap = ov * 3.0;
    if (cap < 1e-12) cap = 1e-12;
    int it;
    for (it = 0; it < n_sub; ++it) {
        if (!(ov > 0.0)) break;
        const double vr = a1 - a2;
        double F = A * pow(ov, 1.5) + c * vr;
        if (F < 0.0) F = 0.0;
        a1 -= F / a_m1 * dts;
        a2 += F / a_m2 * dts;
        ov = ov + (a1 - a2) * dts;
        if (ov < 0.0) ov = 0.0;
        if (ov > cap) ov = cap;
    }
    v1_out[n] = a1;
}
"""


_KERNEL_STENCIL = r"""
#define IDX(a, b) ((long long)(a) * ny + (b))

KERNEL void advect_step(const double* C, const double* u, const double* v, const double* sink,
                        const int* geom, double* C_new, double* outlet_loss,
                        const int nx, const int ny)
{
    const long long n = TID();
    if (n >= (long long)nx * (long long)ny) return;
    const int i = (int)(n / ny);
    const int j = (int)(n % ny);
    const int ip = (i + 1) % nx;
    const int im = (i - 1 + nx) % nx;
    const int jp = (j + 1) % ny;
    const int jm = (j - 1 + ny) % ny;
    double Fx_c, Fx_m, Fy_c, Fy_m;
    {
        const long long ia = IDX(i, j), ib = IDX(ip, j);
        const double uf = 0.5 * (u[ia] + u[ib]);
        const double op = (geom[ia] == 1 && geom[ib] == 1 && i != nx - 1) ? 1.0 : 0.0;
        Fx_c = uf * (uf >= 0.0 ? C[ia] : C[ib]) * op;
    }
    {
        const long long ia = IDX(im, j), ib = IDX(i, j);
        const double uf = 0.5 * (u[ia] + u[ib]);
        const double op = (geom[ia] == 1 && geom[ib] == 1 && im != nx - 1) ? 1.0 : 0.0;
        Fx_m = uf * (uf >= 0.0 ? C[ia] : C[ib]) * op;
    }
    {
        const long long ia = IDX(i, j), ib = IDX(i, jp);
        const double vf = 0.5 * (v[ia] + v[ib]);
        const double op = (geom[ia] == 1 && geom[ib] == 1) ? 1.0 : 0.0;
        Fy_c = vf * (vf >= 0.0 ? C[ia] : C[ib]) * op;
    }
    {
        const long long ia = IDX(i, jm), ib = IDX(i, j);
        const double vf = 0.5 * (v[ia] + v[ib]);
        const double op = (geom[ia] == 1 && geom[ib] == 1) ? 1.0 : 0.0;
        Fy_m = vf * (vf >= 0.0 ? C[ia] : C[ib]) * op;
    }
    const double div_x = Fx_c - Fx_m;
    const double div_y = Fy_c - Fy_m;
    double cn = C[n] - div_x - div_y - sink[n] * C[n];
    if (cn < 0.0) cn = 0.0;
    const int pore = (geom[n] == 1);
    if (!pore) cn = 0.0;
    if (i == nx - 1) {
        const double uo = (u[n] > 0.0) ? u[n] : 0.0;
        const double loss = uo * C[n] * (pore ? 1.0 : 0.0);
        outlet_loss[j] = loss;
        if (pore) { cn = cn - loss; if (cn < 0.0) cn = 0.0; }
    }
    C_new[n] = cn;
}

KERNEL void curvature_raw(const int* geom, double* out, const int nx, const int ny)
{
    const long long n = TID();
    if (n >= (long long)nx * (long long)ny) return;
    const int i = (int)(n / ny);
    const int j = (int)(n % ny);
    const int ip = (i + 1) % nx;
    const int im = (i - 1 + nx) % nx;
    const int jp = (j + 1) % ny;
    const int jm = (j - 1 + ny) % ny;
    const double s0 = (geom[n] == 0) ? 1.0 : 0.0;
    const double sim = (geom[IDX(im, j)] == 0) ? 1.0 : 0.0;
    const double sip = (geom[IDX(ip, j)] == 0) ? 1.0 : 0.0;
    const double sjm = (geom[IDX(i, jm)] == 0) ? 1.0 : 0.0;
    const double sjp = (geom[IDX(i, jp)] == 0) ? 1.0 : 0.0;
    const double lap = -4.0 * s0 + sim + sip + sjm + sjp;
    out[n] = (lap > 0.0) ? lap : 0.0;
}

KERNEL void central_grad(const double* f, double* dfx, double* dfy, const int nx, const int ny)
{
    const long long n = TID();
    if (n >= (long long)nx * (long long)ny) return;
    const int i = (int)(n / ny);
    const int j = (int)(n % ny);
    const int ip = (i + 1) % nx;
    const int im = (i - 1 + nx) % nx;
    const int jp = (j + 1) % ny;
    const int jm = (j - 1 + ny) % ny;
    dfx[n] = (f[IDX(ip, j)] - f[IDX(im, j)]) / 2.0;
    dfy[n] = (f[IDX(i, jp)] - f[IDX(i, jm)]) / 2.0;
}
"""

_KERNEL_SOURCE_BODY = _KERNEL_COMMON + _KERNEL_LBM + _KERNEL_STENCIL + _KERNEL_DEM
_KERNEL_NAMES = ("lbm_collide", "lbm_stream", "advect_step", "curvature_raw", "central_grad",
                 "attraction_field", "nucleation_rate", "hertz_pairs")


# ==============================================================================
# 4c. GPU BACKEND (v26): kernel dispatch + pure-array reference implementations
# ==============================================================================
def _lbm_collide_ref(xp, g, delta, geom, rfx, rfy, F_body, tau, rho0, hydro_boost):
    """Reference (pure xp) implementation of lbm_collide -- identical maths to
    the v23-v25 per-step code, just packaged. Returns g_post, u, v, p, shear."""
    fluid = (geom != 0)
    CX = xp.asarray(D2Q9_C[:, 0], dtype=float)
    CY = xp.asarray(D2Q9_C[:, 1], dtype=float)
    CXY = (CX * CY).reshape((1, 1, 9))
    p = xp.sum(g, axis=2)
    u = xp.sum(g * CX, axis=2) / rho0 + F_body / 2.0
    v = xp.sum(g * CY, axis=2) / rho0
    u = xp.where(fluid, u, 0.0)
    v = xp.where(fluid, v, 0.0)
    p = xp.where(fluid, p, 0.0)
    g_eq = d2q9_equilibrium(p, u, v, rho0)
    Pi_xy = xp.sum((g - g_eq) * CXY, axis=2)
    shear = (1.0 - 0.5 / tau) * xp.abs(Pi_xy)
    g_post = d2q9_trt_collide(g, g_eq, tau, F_body, rfx, rfy)
    dh = xp.minimum(1.0, delta * hydro_boost)
    B = nt_partial_bb_weight_2d(dh, tau)
    g_bb = g_post[:, :, D2Q9_OPP]
    partial = ((dh > 0) & fluid)[..., None]
    g_post = xp.where(partial, (1.0 - B)[..., None] * g_post + B[..., None] * g_bb, g_post)
    return g_post, u, v, p, shear


def _lbm_stream_ref(xp, g_post, geom):
    solid = (geom == 0)
    out = xp.empty_like(g_post)
    for q in range(9):
        out[:, :, q] = xp.roll(xp.roll(g_post[:, :, q], int(D2Q9_C[q, 0]), axis=0), int(D2Q9_C[q, 1]), axis=1)
    for q in range(9):
        out[:, :, q] = xp.where(solid, g_post[:, :, D2Q9_OPP[q]], out[:, :, q])
    return out


_ATTR_OFFSETS = None


def _attraction_offsets():
    """The 49 offsets of the 7x7 window, sorted by (distance, original loop
    order) so that argmax(first True) reproduces the legacy 'strictly less,
    first-in-loop-order wins' nearest-solid rule exactly."""
    global _ATTR_OFFSETS
    if _ATTR_OFFSETS is None:
        offs = []
        order = 0
        for ddx in range(-3, 4):
            for ddy in range(-3, 4):
                dc = float(np.sqrt(float(ddx * ddx + ddy * ddy))) + 1e-9
                offs.append((dc, order, ddx, ddy))
                order += 1
        offs.sort(key=lambda t: (t[0], t[1]))
        _ATTR_OFFSETS = offs
    return _ATTR_OFFSETS


def _attraction_field_ref(xp, geom):
    nx, ny = geom.shape
    offs = _attraction_offsets()
    Ps = xp.pad((geom == 0).astype(xp.int8), 3)
    stack = xp.stack([Ps[3 + ddx:3 + ddx + nx, 3 + ddy:3 + ddy + ny] for (_, _, ddx, ddy) in offs], axis=0)
    any_true = stack.any(axis=0)
    first = xp.argmax(stack, axis=0)
    dc_arr = xp.asarray(np.array([o[0] for o in offs]))
    ax_arr = xp.asarray(np.array([-o[2] / o[0] for o in offs]))
    ay_arr = xp.asarray(np.array([-o[3] / o[0] for o in offs]))
    min_d = xp.where(any_true, dc_arr[first], 1e9)
    anx = xp.where(any_true, ax_arr[first], 0.0)
    any_ = xp.where(any_true, ay_arr[first], 0.0)
    return min_d, anx, any_


def _hertz_ref(xp, m1, m2, v1, v2, overlap0, R_eff, E_star, dt_total,
               damping_ratio=0.7, n_sub_min=50, n_sub_max=2000):
    """Pure-xp (masked-loop) Newtonian sub-stepped Hertz contact for all pairs
    at once. v_rel = v1 - v2 > 0 means approaching."""
    v1 = xp.array(v1, dtype=float)
    v2 = xp.array(v2, dtype=float)
    valid = (overlap0 > 0) & (m1 >= 1e-24) & (m2 >= 1e-24)
    idx = xp.nonzero(valid)[0]
    if idx.size == 0:
        return v1
    m1s, m2s, R = m1[idx], m2[idx], R_eff[idx]
    ov = xp.minimum(overlap0[idx], 2.0 * R)
    m_eff = (m1s * m2s) / (m1s + m2s)
    A = (4.0 / 3.0) * E_star * xp.sqrt(R)
    omega = xp.sqrt(xp.maximum(A * xp.sqrt(ov), 1e-30) / m_eff)
    n_sub = xp.clip(omega * dt_total / 0.15, n_sub_min, n_sub_max).astype(xp.int64)
    c = 2.0 * damping_ratio * m_eff * omega
    dts = dt_total / n_sub
    cap = xp.maximum(ov * 3.0, 1e-12)
    a1, a2 = v1[idx], v2[idx]
    active = xp.ones(idx.shape[0], dtype=bool)
    n_it = int(n_sub.max())
    for it in range(n_it):
        active = active & (it < n_sub) & (ov > 0)
        F = xp.maximum(A * ov ** 1.5 + c * (a1 - a2), 0.0)
        da1 = xp.where(active, -F / m1s * dts, 0.0)
        da2 = xp.where(active, F / m2s * dts, 0.0)
        a1 = a1 + da1
        a2 = a2 + da2
        ov = xp.where(active, xp.clip(ov + (a1 - a2) * dts, 0.0, cap), ov)
    v1[idx] = a1
    return v1


def _f64c(xp, a):
    """float64, C-contiguous view/copy (kernels read raw pointers)."""
    if a.dtype != np.float64 or not a.flags.c_contiguous:
        return xp.ascontiguousarray(a, dtype=xp.float64)
    return a


def _i32c(xp, a):
    if a.dtype != np.int32 or not a.flags.c_contiguous:
        return xp.ascontiguousarray(a, dtype=xp.int32)
    return a


class GPUBackend:
    """Dispatches each hot operation either to a fused CUDA kernel (cupy +
    RawKernel, verified by a start-up self-test) or to the pure-array
    reference implementation (numpy, or cupy without kernels). The two paths
    implement the same maths; the kernel path only removes launch overhead."""
    BLOCK = 128

    def __init__(self, xp, use_kernels=True, verbose=True, selftest=True):
        self.xp = xp
        self.is_gpu = (xp is not np)
        self.kernel_ok = {n: False for n in _KERNEL_NAMES}
        self.fn = {}
        self.verbose = verbose
        if self.is_gpu and use_kernels:
            self._compile()
            if selftest and any(self.kernel_ok.values()):
                self._selftest()
        if verbose:
            on = [n for n, ok in self.kernel_ok.items() if ok]
            off = [n for n, ok in self.kernel_ok.items() if not ok]
            if self.is_gpu:
                print(f"[GPU] fused kernels ON : {on if on else 'none'}")
                if off:
                    print(f"[GPU] reference (cupy-array) path for: {off}")
            else:
                print("[CPU] numpy backend (no GPU kernels)")

    # ---- compilation ----
    def _compile(self):
        xp = self.xp
        src = '#define KERNEL extern "C" __global__\n' + _KERNEL_SOURCE_BODY
        try:
            mod = xp.RawModule(code=src)
            for name in _KERNEL_NAMES:
                self.fn[name] = mod.get_function(name)
                self.kernel_ok[name] = True
        except Exception as e:  # compile failure -> reference path
            print(f"[GPU] WARNING: kernel compilation failed ({type(e).__name__}: {str(e)[:300]}). "
                  f"Falling back to the cupy-array reference path (slower but correct).")
            self.kernel_ok = {n: False for n in _KERNEL_NAMES}

    def _launch(self, name, n_threads, args):
        grid = (int(n_threads) + self.BLOCK - 1) // self.BLOCK
        self.fn[name]((grid,), (self.BLOCK,), args)

    # ---- operations ----
    def collide(self, g, delta, geom, rfx, rfy, F_body, tau, rho0, hydro_boost):
        xp = self.xp
        if self.kernel_ok["lbm_collide"]:
            nx, ny = geom.shape
            g = _f64c(xp, g); delta = _f64c(xp, delta); geom = _i32c(xp, geom)
            rfx = _f64c(xp, rfx); rfy = _f64c(xp, rfy)
            g_post = xp.empty_like(g)
            u = xp.empty((nx, ny)); v = xp.empty((nx, ny)); p = xp.empty((nx, ny)); sh = xp.empty((nx, ny))
            self._launch("lbm_collide", nx * ny,
                         (g, delta, geom, rfx, rfy, g_post, u, v, p, sh,
                          np.int32(nx), np.int32(ny), np.float64(F_body), np.float64(tau),
                          np.float64(rho0), np.float64(hydro_boost), np.float64(TRT_MAGIC_LAMBDA)))
            return g_post, u, v, p, sh
        return _lbm_collide_ref(xp, g, delta, geom, rfx, rfy, F_body, tau, rho0, hydro_boost)

    def stream(self, g_post, geom, g_out=None):
        xp = self.xp
        if self.kernel_ok["lbm_stream"]:
            nx, ny = geom.shape
            g_post = _f64c(xp, g_post); geom = _i32c(xp, geom)
            if g_out is None or g_out.shape != g_post.shape or not g_out.flags.c_contiguous:
                g_out = xp.empty_like(g_post)
            self._launch("lbm_stream", nx * ny, (g_post, geom, g_out, np.int32(nx), np.int32(ny)))
            return g_out
        return _lbm_stream_ref(xp, g_post, geom)

    def advect_core(self, C, u, v, sink, geom):
        """Returns (C_new before inlet reset, per-row outlet loss)."""
        xp = self.xp
        if self.kernel_ok["advect_step"]:
            nx, ny = geom.shape
            C = _f64c(xp, C); u = _f64c(xp, u); v = _f64c(xp, v); sink = _f64c(xp, sink)
            geom = _i32c(xp, geom)
            C_new = xp.empty((nx, ny)); loss = xp.zeros(ny)
            self._launch("advect_step", nx * ny,
                         (C, u, v, sink, geom, C_new, loss, np.int32(nx), np.int32(ny)))
            return C_new, loss
        return _advect_core_ref(xp, C, u, v, sink, geom)

    def curvature(self, geom):
        xp = self.xp
        if self.kernel_ok["curvature_raw"]:
            nx, ny = geom.shape
            geom = _i32c(xp, geom)
            raw = xp.empty((nx, ny))
            self._launch("curvature_raw", nx * ny, (geom, raw, np.int32(nx), np.int32(ny)))
            return _curvature_normalise(xp, raw)
        return _curvature_normalise(xp, _curvature_raw_ref(xp, geom))

    def gradient(self, f):
        xp = self.xp
        if self.kernel_ok["central_grad"]:
            nx, ny = f.shape
            f = _f64c(xp, f)
            dfx = xp.empty((nx, ny)); dfy = xp.empty((nx, ny))
            self._launch("central_grad", nx * ny, (f, dfx, dfy, np.int32(nx), np.int32(ny)))
            return dfx, dfy
        return _central_gradient_ref(xp, f)

    def attraction(self, geom):
        xp = self.xp
        if self.kernel_ok["attraction_field"]:
            nx, ny = geom.shape
            geom = _i32c(xp, geom)
            md = xp.empty((nx, ny)); ax = xp.empty((nx, ny)); ay = xp.empty((nx, ny))
            self._launch("attraction_field", nx * ny, (geom, md, ax, ay, np.int32(nx), np.int32(ny)))
            return md, ax, ay
        return _attraction_field_ref(xp, geom)

    def nuc_rate(self, oil, P_field, C_field):
        xp = self.xp
        if self.kernel_ok["nucleation_rate"]:
            Pc = xp.ascontiguousarray(P_field)
            Cc = xp.ascontiguousarray(C_field)
            out = xp.empty_like(Pc)
            s = oil.kernel_scalars()
            self._launch("nucleation_rate", Pc.size,
                         (Pc, Cc, out, np.int64(Pc.size),
                          np.float64(s["P_bubble"]), np.float64(s["c_o"]), np.float64(s["k_reflux"]),
                          np.float64(s["rho_b"]), np.float64(s["thermal"]), np.float64(s["d_ref"]),
                          np.float64(s["d_sens"]), np.float64(s["d_asph"]), np.float64(s["dd_aop2"]),
                          np.float64(s["V_asph"]), np.float64(s["RT"]), np.float64(s["P_aop"]),
                          np.float64(s["dP"]), np.float64(s["C_scale"])))
            return out
        return oil.nucleation_rate_field(P_field, C_dissolved_field=C_field)

    def hertz(self, m1, m2, v1, v2, overlap0, R_eff, E_star, dt_total, damping_ratio=0.7):
        xp = self.xp
        if self.kernel_ok["hertz_pairs"]:
            arrs = [xp.ascontiguousarray(a, dtype=xp.float64) for a in (m1, m2, v1, v2, overlap0, R_eff)]
            out = xp.empty_like(arrs[2])
            self._launch("hertz_pairs", arrs[0].size,
                         (arrs[0], arrs[1], arrs[2], arrs[3], arrs[4], arrs[5], out, np.int64(arrs[0].size),
                          np.float64(E_star), np.float64(dt_total), np.float64(damping_ratio),
                          np.float64(50.0), np.float64(2000.0)))
            return out
        return _hertz_ref(xp, m1, m2, v1, v2, overlap0, R_eff, E_star, dt_total, damping_ratio)

    # ---- self-test: each kernel vs its reference, on the real device ----
    def _selftest(self):
        xp = self.xp
        rng = np.random.RandomState(12345)
        nx, ny = 23, 17

        def _close(a, b, rtol=1e-9, atol=1e-12):
            a = to_numpy(a); b = to_numpy(b)
            return bool(np.allclose(a, b, rtol=rtol, atol=atol))

        def _check(name, fn):
            if not self.kernel_ok.get(name):
                return
            try:
                ok = fn()
            except Exception as e:
                print(f"[GPU] self-test of kernel '{name}' raised {type(e).__name__}: {str(e)[:200]} -> using reference path")
                ok = False
            if not ok:
                print(f"[GPU] self-test of kernel '{name}' FAILED -> using reference path")
                self.kernel_ok[name] = False

        geom_h = (rng.rand(nx, ny) > 0.3).astype(np.int32)
        geom = xp.asarray(geom_h)
        g_h = rng.rand(nx, ny, 9) * 0.05 + np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])
        g = xp.asarray(g_h)
        delta_h = rng.rand(nx, ny) * 0.4
        delta_h[rng.rand(nx, ny) < 0.5] = 0.0
        delta = xp.asarray(delta_h)
        rfx = xp.asarray(rng.randn(nx, ny) * 1e-5)
        rfy = xp.asarray(rng.randn(nx, ny) * 1e-5)

        def t_collide():
            saved = self.kernel_ok["lbm_collide"]
            k = self.collide(g, delta, geom, rfx, rfy, 1.5e-4, 1.0, 1.0, 5.0)
            self.kernel_ok["lbm_collide"] = False
            r = self.collide(g, delta, geom, rfx, rfy, 1.5e-4, 1.0, 1.0, 5.0)
            self.kernel_ok["lbm_collide"] = saved
            return all(_close(a, b) for a, b in zip(k, r))

        def t_stream():
            saved = self.kernel_ok["lbm_stream"]
            gp = xp.asarray(rng.rand(nx, ny, 9))
            k = self.stream(gp, geom)
            self.kernel_ok["lbm_stream"] = False
            r = self.stream(gp, geom)
            self.kernel_ok["lbm_stream"] = saved
            return _close(k, r, rtol=0, atol=0)

        def t_attr():
            saved = self.kernel_ok["attraction_field"]
            k = self.attraction(geom)
            self.kernel_ok["attraction_field"] = False
            r = self.attraction(geom)
            self.kernel_ok["attraction_field"] = saved
            return all(_close(a, b, rtol=1e-12, atol=1e-12) for a, b in zip(k, r))

        def t_nuc():
            oil = OIL_LIBRARY["heavy"]
            P = xp.asarray(oil.P_bubble + rng.rand(nx, ny) * (oil.P_AOP - oil.P_bubble) * 1.4)
            C = xp.asarray(rng.rand(nx, ny) * 5.0)
            saved = self.kernel_ok["nucleation_rate"]
            k = self.nuc_rate(oil, P, C)
            self.kernel_ok["nucleation_rate"] = False
            r = self.nuc_rate(oil, P, C)
            self.kernel_ok["nucleation_rate"] = saved
            return _close(k, r, rtol=1e-8, atol=1e-14)

        def t_hertz():
            N = 64
            d = rng.uniform(100e-9, 300e-9, size=(2, N))
            m = (4.0 / 3.0) * np.pi * (d / 2.0) ** 3 * 1150.0
            Reff = (d[0] / 2) * (d[1] / 2) / (d[0] / 2 + d[1] / 2)
            m[:, :3] = 1e-30                      # below the mass guard -> must be skipped
            ov = rng.uniform(-0.2, 3.0, size=N) * Reff   # includes overlaps > 2*R_eff (clamp branch)
            v1 = rng.uniform(-1e-3, 1e-3, size=N); v2 = rng.uniform(-1e-3, 1e-3, size=N)
            uc = UnitConverter(nx=300, ny=150)
            args = (xp.asarray(m[0]), xp.asarray(m[1]), xp.asarray(v1), xp.asarray(v2),
                    xp.asarray(ov), xp.asarray(Reff), 1.0e7, uc.dt)
            saved = self.kernel_ok["hertz_pairs"]
            k = self.hertz(*args)
            self.kernel_ok["hertz_pairs"] = False
            r = self.hertz(*args)
            self.kernel_ok["hertz_pairs"] = saved
            return _close(k, r, rtol=1e-7, atol=1e-12)

        def t_advect():
            C = xp.asarray(rng.rand(nx, ny) * 4.0)
            uu = xp.asarray(rng.randn(nx, ny) * 0.05)
            vv = xp.asarray(rng.randn(nx, ny) * 0.05)
            sink = xp.zeros((nx, ny))
            saved = self.kernel_ok["advect_step"]
            Ck, lk = self.advect_core(C, uu, vv, sink, geom)
            self.kernel_ok["advect_step"] = False
            Cr, lr = self.advect_core(C, uu, vv, sink, geom)
            self.kernel_ok["advect_step"] = saved
            return _close(Ck, Cr, rtol=1e-12, atol=1e-13) and _close(lk, lr, rtol=1e-12, atol=1e-13)

        def t_curv():
            saved = self.kernel_ok["curvature_raw"]
            k = self.curvature(geom)
            self.kernel_ok["curvature_raw"] = False
            r = self.curvature(geom)
            self.kernel_ok["curvature_raw"] = saved
            return _close(k, r, rtol=0, atol=0)

        def t_grad():
            f = xp.asarray(rng.randn(nx, ny))
            saved = self.kernel_ok["central_grad"]
            k = self.gradient(f)
            self.kernel_ok["central_grad"] = False
            r = self.gradient(f)
            self.kernel_ok["central_grad"] = saved
            return all(_close(a, b, rtol=1e-13, atol=1e-14) for a, b in zip(k, r))

        _check("lbm_collide", t_collide)
        _check("lbm_stream", t_stream)
        _check("attraction_field", t_attr)
        _check("nucleation_rate", t_nuc)
        _check("hertz_pairs", t_hertz)
        _check("advect_step", t_advect)
        _check("curvature_raw", t_curv)
        _check("central_grad", t_grad)


_BACKEND_CACHE = {}


def get_backend(xp, use_kernels=True, verbose=True):
    key = (id(xp), bool(use_kernels))
    if key not in _BACKEND_CACHE:
        _BACKEND_CACHE[key] = GPUBackend(xp, use_kernels=use_kernels, verbose=verbose)
    return _BACKEND_CACHE[key]


# ==============================================================================
# 2. DLVO + JKR ADHESION، تماس هرتز (نرمال) + کولمب (مماسی)
# ==============================================================================
_dlvo_cache = {}


def debye_length(T, ionic_strength_molL):
    I_SI = ionic_strength_molL * 1000.0
    kappa2 = (2.0 * N_A * E_CHARGE**2 * I_SI) / (EPS_R_OIL * EPS0 * K_B * T)
    kappa = np.sqrt(kappa2)
    return 1.0 / kappa if kappa > 0 else 1e-6


def dlvo_pulloff_force_N(oil: OilPVT, particle_d_nm):
    """بیشینه نیروی جاذب DLVO (سد/چاه پتانسیل) بر حسب نیوتن، برای مقایسه با درگ/برشی."""
    key = ("dlvo", oil.name, round(particle_d_nm, 1))
    if key in _dlvo_cache:
        return _dlvo_cache[key]
    a = (particle_d_nm * 1e-9) / 2.0
    kappa_inv = debye_length(oil.T_res, oil.ionic_strength_molL)
    psi = oil.zeta_potential_mV * 1e-3
    h_range = np.linspace(0.2e-9, 20 * kappa_inv, 200)
    V_vdw = -oil.A_Hamaker * a / (6.0 * h_range)
    F_vdw = -np.gradient(V_vdw, h_range)     # F = -dV/dh
    V_edl = 2 * np.pi * EPS_R_OIL * EPS0 * a * psi**2 * np.exp(-h_range / kappa_inv)
    F_edl = -np.gradient(V_edl, h_range)
    F_total = F_vdw + F_edl
    F_max_attractive = float(np.max(np.abs(np.minimum(F_total, 0))))  # بیشینه نیروی جاذب
    _dlvo_cache[key] = F_max_attractive
    return F_max_attractive


def jkr_pulloff_force_N(oil: OilPVT, particle_d_nm, wettability_factor=1.0):
    """
    نیروی جدایش (pull-off) طبق تئوری JKR (Johnson-Kendall-Roberts 1971):
        F_pulloff = (3/2)*pi*gamma*R_eff
    wettability_factor در [0,1]: طبق معادله یانگ-دوپره، کار چسبندگی با
    (1+cos(theta)) مقیاس می‌گیرد؛ اینجا نرمال‌شده در [0,1] به‌عنوان ضریب
    مستقیم روی انرژی سطحی مؤثر اعمال می‌شود (سطح نفت‌دوست‌تر <=> چسبندگی
    آسفالتین به دیواره بیشتر -- طبق فرضیه ۵ پروپوزال).
    """
    R_eff = (particle_d_nm * 1e-9) / 2.0
    gamma_eff = oil.gamma_surface_J_m2 * wettability_factor
    return 1.5 * np.pi * gamma_eff * R_eff


def hertz_normal_force_N(E_star, R_eff, overlap):
    """نیروی نرمال تماس هرتز: F_n = (4/3) E* sqrt(R) * delta^(3/2)."""
    if overlap <= 0:
        return 0.0
    return (4.0 / 3.0) * E_star * np.sqrt(R_eff) * overlap ** 1.5


# ==============================================================================
# 3. WETTABILITY FIELD (زاویه تماس ۰-۱۸۰ درجه + زبری سطح)
# ==============================================================================
def wettability_factor_from_angle(theta_deg):
    """W(theta) = (1-cos(theta))/2 در [0,1]: theta=0 (کاملا آب‌دوست)->0،
    theta=180 (کاملا نفت‌دوست)->1. مطابق جهت فرضیه ۵ پروپوزال: سطح
    نفت‌دوست‌تر => احتمال ماندگاری/چسبندگی آسفالتین بیشتر."""
    theta_rad = np.deg2rad(theta_deg)
    return (1.0 - np.cos(theta_rad)) / 2.0


# ==============================================================================
# 4. ROCK GEOMETRY
# ==============================================================================
# v25 FIX (grain-shape models): grains were previously always circular
# (cx, cy, r) rasterized as a disk. Real clastic/carbonate grains are not
# all well-rounded ooids -- elongated bioclasts and angular lithic
# fragments are common and change tortuosity, specific surface area and
# pore-throat geometry, which in turn changes where/how asphaltene
# deposits. Each grain is now a Lamé/superellipse:
#     |x'/a|^n + |y'/b|^n <= 1
# in the grain's own rotated frame (x', y'), with semi-axes a, b and shape
# exponent n. This single formula reduces EXACTLY to the original circle
# for (a=b=r, n=2) -- so GRAIN_SHAPE_PRESETS["circular"] reproduces the
# old geometry bit-for-bit for the same seed (no extra RNG draws are made
# for that preset, so the random draw sequence is also unchanged).
#
# Presets:
#   circular          -- a=b=r, n=2            (original model, unchanged)
#   elliptical         -- a != b, n=2            (elongated/oriented grains,
#                          e.g. bioclasts, oriented ooids)
#   angular             -- a=b=r, n=5             (blocky/rounded-square
#                          lithic fragments, low roundness)
#   elongated_angular   -- a != b, n=5            (angular AND elongated --
#                          poorly-sorted immature clastic fragment)
GRAIN_SHAPE_PRESETS = {
    "circular":          {"aspect_range": (1.0, 1.0), "n": 2.0},
    "elliptical":        {"aspect_range": (1.8, 3.0), "n": 2.0},
    "angular":           {"aspect_range": (1.0, 1.0), "n": 5.0},
    "elongated_angular": {"aspect_range": (1.6, 2.4), "n": 5.0},
}


def _superellipse_area(a, b, n):
    """Exact area of |x/a|^n + |y/b|^n <= 1 via the Lamé-curve area
    formula: A = 4*a*b*Gamma(1+1/n)^2 / Gamma(1+2/n). Reduces to pi*a*b at
    n=2 (ellipse/circle), as it must."""
    import math
    return 4.0 * a * b * (math.gamma(1.0 + 1.0 / n) ** 2) / math.gamma(1.0 + 2.0 / n)


def _pack_grains_shaped(nx, ny, grain_r_min, grain_r_max, target_initial_phi, rng,
                         grain_shape="circular", max_attempts_factor=80, overlap_tol=0.80):
    """بسته‌بندی تصادفی متوالی (RSA) دانه با شکل قابل‌انتخاب (دایره/بیضی/
    زاویه‌دار) -- فضای خالی از ابتدا حول دانه‌ها به‌صورت طبیعی متصل است
    (برخلاف موانع پراکنده). v25: هر دانه اکنون (cx, cy, a, b, theta, n)
    است به‌جای (cx, cy, r) تا بتواند بیضی/زاویه‌دار هم باشد؛ برای
    grain_shape="circular" دقیقاً معادل نسخهٔ قبلی (a=b=r, n=2، بدون
    فراخوانی rng اضافه) است."""
    preset = GRAIN_SHAPE_PRESETS[grain_shape]
    aspect_min, aspect_max = preset["aspect_range"]
    n_exp = preset["n"]
    is_circular = (aspect_min == 1.0 and aspect_max == 1.0)

    grains = []
    target_solid_area = (1.0 - target_initial_phi) * nx * ny
    solid_area = 0.0
    attempts = 0
    max_attempts = int(max_attempts_factor * nx * ny / (np.pi * ((grain_r_min + grain_r_max) / 2) ** 2))
    while solid_area < target_solid_area and attempts < max_attempts:
        attempts += 1
        cx, cy = rng.uniform(0, nx), rng.uniform(0, ny)
        r = rng.uniform(grain_r_min, grain_r_max)
        if is_circular:
            a, b, theta = r, r, 0.0
        else:
            aspect = rng.uniform(aspect_min, aspect_max)
            # area-preserving split: a*b = r^2 (same "equivalent circle" size budget)
            a, b = r * np.sqrt(aspect), r / np.sqrt(aspect)
            theta = rng.uniform(0.0, np.pi)
        bound_r = max(a, b)  # conservative bounding radius for the overlap test
        too_close = False
        for (ocx, ocy, oa, ob, _oth, _on) in grains:
            obound = max(oa, ob)
            if (cx - ocx) ** 2 + (cy - ocy) ** 2 < (overlap_tol * (bound_r + obound)) ** 2:
                too_close = True
                break
        if too_close:
            continue
        grains.append((cx, cy, a, b, theta, n_exp))
        solid_area += _superellipse_area(a, b, n_exp)
    return grains


def _rasterize_grains_shaped(nx, ny, grains):
    xs, ys = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij')
    geometry = np.ones((nx, ny), dtype=int)
    for (cx, cy, a, b, theta, n) in grains:
        dx_, dy_ = xs - cx, ys - cy
        if theta == 0.0:
            xr, yr = dx_, dy_
        else:
            c, s = np.cos(theta), np.sin(theta)
            xr = dx_ * c + dy_ * s
            yr = -dx_ * s + dy_ * c
        if n == 2.0:
            mask = (xr / a) ** 2 + (yr / b) ** 2 <= 1.0
        else:
            mask = (np.abs(xr) / a) ** n + (np.abs(yr) / b) ** n <= 1.0
        geometry[mask] = 0
    return geometry


def _percolates_x(geometry):
    labeled, n = ndimage.label(geometry, structure=np.ones((3, 3)))
    left = set(labeled[0, :][geometry[0, :] == 1])
    right = set(labeled[-1, :][geometry[-1, :] == 1])
    return len(left & right) > 0


def _grain_pack_cemented(nx, ny, grain_r_min, grain_r_max, initial_phi, target_phi, seed,
                          grain_shape="circular", max_cement_steps=60):
    """بسته‌بندی دانه (با شکل انتخابی) + سیمانی‌شدن تدریجی تا phi هدف --
    با retry خودکار روی seedهای مختلف اگر مسیر پیوسته حاصل نشود (بازهٔ
    phi>=0.42 در آزمون تجربی، اتصال در >=90% از seedهای تصادفی برای شکل
    دایره‌ای تأیید شد؛ برای اشکال دیگر همین منطق retry دوباره تضمین اتصال
    را انجام می‌دهد، فقط ممکن است seedهای متفاوتی موفق شوند)."""
    for attempt in range(6):
        rng = np.random.default_rng(seed + attempt * 7919)
        grains = _pack_grains_shaped(nx, ny, grain_r_min, grain_r_max, target_initial_phi=initial_phi,
                                      rng=rng, grain_shape=grain_shape)
        current = grains
        geom = _rasterize_grains_shaped(nx, ny, current)
        for _ in range(max_cement_steps):
            trial = [(cx, cy, a * 1.02, b * 1.02, theta, n) for (cx, cy, a, b, theta, n) in current]
            geom_trial = _rasterize_grains_shaped(nx, ny, trial)
            geom_trial[:, 0] = 0
            geom_trial[:, -1] = 0
            if geom_trial.mean() <= target_phi:
                geom = geom_trial
                break
            current = trial
            geom = geom_trial
        geom[:, 0] = 0
        geom[:, -1] = 0
        if _percolates_x(geom):
            return geom
    return geom  # آخرین تلاش را برمی‌گرداند حتی اگر متصل نباشد (بهتر از کرش)


def generate_rock_geometry(rock_class, nx=300, ny=150, seed=0, grain_shape="circular"):
    """v25: grain_shape selects the grain curvature/angularity model --
    one of GRAIN_SHAPE_PRESETS ("circular" [default, original model],
    "elliptical", "angular", "elongated_angular"). Default is unchanged
    from v24/v23 so existing results stay reproducible."""
    if os.path.exists('initial_rock.png'):
        img = Image.open('initial_rock.png').convert('L')
        geometry = np.array(img).T
        return np.where(geometry > 128, 1, 0)

    if grain_shape not in GRAIN_SHAPE_PRESETS:
        raise ValueError(f"Unknown grain_shape='{grain_shape}'. Choose one of {list(GRAIN_SHAPE_PRESETS)}.")

    grain_r_min, grain_r_max = 8, 15  # واحد سلول -- با dx بازکالیبره‌شده، معادل ۱۲-۲۲.۵um (اوئید واقعی)
    # FIX (per user objection to the fracture model, and empirical
    # reliability testing above): همهٔ سه رخساره از یک شبکهٔ منفذی واقعی
    # چنددانه‌ای پیوسته استفاده می‌کنند -- تفاوت فقط در درجهٔ سیمانی‌شدن
    # است، نه در وجود/عدم‌وجود یک مسیر تک‌شکستگی مصنوعی. اهداف از بازهٔ
    # قابل‌اطمینان تجربی (phi>=0.42، اتصال >=90% از seedها) انتخاب شدند.
    target_phi = {"low_quality": 0.42, "medium": 0.50, "high_quality": 0.60}[rock_class]
    return _grain_pack_cemented(nx, ny, grain_r_min, grain_r_max,
                                 initial_phi=0.55, target_phi=target_phi, seed=seed,
                                 grain_shape=grain_shape)


def compute_specific_surface_area(geometry, dx):
    """
    مساحت سطح ویژه (Specific Surface Area, Sv): سطح تماس جامد-سیال تقسیم
    بر حجم توده (Bulk Volume) -- تعریف استاندارد پتروفیزیک دیجیتال
    (Digital Rock Physics) هنگام کار با تصاویر دوبعدی (میکرو-CT/نازک‌برش):
    طول مرز دانه-منفذ در صفحه، با فرض یک عمق اکستروژن واحد (=dx، هم‌سو با
    قرارداد حجم منفذی واقعی V_pore که در run_simulation استفاده می‌شود)،
    به «سطح» تبدیل و بر «حجم توده» نرمال می‌شود.
    خروجی: (Sv بر حسب m^2/m^3 یعنی 1/m، مساحت کل سطح تماس جامد-سیال به m^2)
    """
    solid = (geometry == 0).astype(int)
    interface_edges = int(np.sum(np.abs(np.diff(solid, axis=0))) + np.sum(np.abs(np.diff(solid, axis=1))))
    interface_area_m2 = interface_edges * dx * dx      # هر یال شبکه با عمق dx یک سطح می‌سازد
    nx, ny = geometry.shape
    bulk_volume_m3 = nx * ny * dx ** 3
    Sv_per_m = interface_area_m2 / bulk_volume_m3 if bulk_volume_m3 > 0 else 0.0
    return Sv_per_m, interface_area_m2


def measure_intrinsic_rock_properties(rock_class, seed=None, realization=0, F_body=1.5e-4, tau_fluid=1.0,
                                       max_iter=4000, uconv: UnitConverter = None, grain_shape="circular",
                                       use_gpu=False):
    """
    v14: «مشخصات رخساره‌ها» -- تخلخل، تراوایی مطلق، مساحت سطح ویژه (SSA) و
    حجم توده/منفذی/دانه، پیش از هرگونه رسوب‌گذاری آسفالتین و مستقل از نوع
    نفت. تراوایی با همان حل‌گر LBM پایه (بدون DEM/ذرات) تا رسیدن به حالت
    پایا اندازه گرفته می‌شود.
    v15: seed پیش‌فرض همان geometry_seed_for(rock_class) است (همان هندسه‌ای که
    run_simulation استفاده می‌کند).
    v16: پارامتر realization برای ensemble.
    v26: use_gpu=True حلقهٔ LBM را روی GPU با همان کرنل‌های fused اجرا می‌کند.
    """
    if seed is None:
        seed = geometry_seed_for(rock_class, realization)
    geometry = generate_rock_geometry(rock_class, seed=seed, grain_shape=grain_shape)
    nx, ny = geometry.shape
    if uconv is None:
        uconv = UnitConverter(nx=nx, ny=ny)
    phi_0 = np.sum(geometry) / (nx * ny)

    xp = cp if (use_gpu and gpu_is_available()) else np
    backend = get_backend(xp)
    nu = D2Q9_CS2 * (tau_fluid - 0.5)
    geom_d = xp.ascontiguousarray(xp.asarray(np.asarray(geometry), dtype=xp.int32))
    g = xp.zeros((nx, ny, 9))
    g_buf = xp.empty_like(g)
    zeros2 = xp.zeros((nx, ny))
    rho0 = 1.0
    u_old = xp.zeros((nx, ny))
    K_0 = np.nan

    for step in range(max_iter):
        g_post, u, v, p, _sh = backend.collide(g, zeros2, geom_d, zeros2, zeros2, F_body, tau_fluid, rho0, 0.0)
        g_new = backend.stream(g_post, geom_d, g_buf)
        g_buf = g
        g = g_new
        if step % 100 == 0:
            err = float(xp.max(xp.abs(u - u_old)))
            u_old = u.copy()
            if step > STEADY_MIN_STEP and err < STEADY_TOL:
                Q_x = float(xp.sum(xp.where(geom_d == 1, u, 0.0)))
                K_0 = (nu * Q_x) / (F_body * (nx * ny))
                break

    Sv_per_m, surface_area_m2 = compute_specific_surface_area(geometry, uconv.dx)
    bulk_volume_m3 = nx * ny * uconv.dx ** 3
    pore_volume_m3 = phi_0 * bulk_volume_m3
    K_0_m2 = K_0 * uconv.dx ** 2 if not np.isnan(K_0) else np.nan
    MD_TO_M2 = 9.869233e-16
    K_0_mD = K_0_m2 / MD_TO_M2 if not np.isnan(K_0_m2) else np.nan

    return {
        "RockClass": rock_class,
        "Porosity": phi_0,
        "Permeability_lattice": K_0,
        "Permeability_m2": K_0_m2,
        "Permeability_mD": K_0_mD,
        "Specific_Surface_Area_1_per_m": Sv_per_m,
        "Total_Solid_Fluid_Surface_Area_m2": surface_area_m2,
        "Bulk_Volume_m3": bulk_volume_m3,
        "Pore_Volume_m3": pore_volume_m3,
        "Grain_Volume_m3": bulk_volume_m3 - pore_volume_m3,
    }


def save_facies_characteristics_table(rows, out_dir):
    """جدول مشخصات رخساره‌ها (تخلخل/تراوایی/SSA/حجم) به‌صورت CSV + تصویر جدول."""
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "Facies_Characteristics_v13.csv"), index=False)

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
    plt.title("Facies (Rock Class) Intrinsic Characteristics\n(measured before any asphaltene deposition, independent of oil type)", pad=16)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "Facies_Characteristics_Table_v13.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)
    return df


def _central_gradient_ref(xp, field):
    dfdx = (xp.roll(field, -1, axis=0) - xp.roll(field, 1, axis=0)) / 2.0
    dfdy = (xp.roll(field, -1, axis=1) - xp.roll(field, 1, axis=1)) / 2.0
    return dfdx, dfdy


def central_gradient(field, backend=None):
    if backend is not None:
        return backend.gradient(field)
    return _central_gradient_ref(get_array_module(field), field)


def _curvature_raw_ref(xp, geometry):
    solid = (geometry == 0).astype(xp.float64)
    lap = (-4 * solid + xp.roll(solid, 1, 0) + xp.roll(solid, -1, 0)
           + xp.roll(solid, 1, 1) + xp.roll(solid, -1, 1))
    return xp.maximum(lap, 0.0)


def _curvature_normalise(xp, curv):
    # no host sync: if max == 0 the field is all zeros, dividing by 1 keeps it 0
    m = curv.max()
    return curv / xp.where(m > 0, m, 1.0)


def local_curvature_field(geometry, backend=None):
    if backend is not None:
        return backend.curvature(geometry)
    xp = get_array_module(geometry)
    return _curvature_normalise(xp, _curvature_raw_ref(xp, geometry))


def _advect_core_ref(xp, C_field, u, v, sink_rate_field, geometry):
    """Donor-cell advection of the dissolved field + open outlet (reference
    array implementation; the fused 'advect_step' kernel reproduces it).
    Returns (C_new BEFORE the inlet reset, per-row outlet loss)."""
    pore_mask = (geometry == 1).astype(xp.float64)
    face_open_x = pore_mask * xp.roll(pore_mask, -1, axis=0)
    face_open_x[-1, :] = 0.0  # v24 FIX: no periodic wrap across the outlet in the flow direction
    face_open_y = pore_mask * xp.roll(pore_mask, -1, axis=1)

    u_face_x = 0.5 * (u + xp.roll(u, -1, axis=0))
    Fx = u_face_x * xp.where(u_face_x >= 0, C_field, xp.roll(C_field, -1, axis=0)) * face_open_x
    div_x = Fx - xp.roll(Fx, 1, axis=0)

    v_face_y = 0.5 * (v + xp.roll(v, -1, axis=1))
    Fy = v_face_y * xp.where(v_face_y >= 0, C_field, xp.roll(C_field, -1, axis=1)) * face_open_y
    div_y = Fy - xp.roll(Fy, 1, axis=1)

    C_new = C_field - div_x - div_y - sink_rate_field * C_field
    C_new = xp.maximum(C_new, 0.0)
    C_new = xp.where(geometry == 0, 0.0, C_new)

    outlet_pore_mask = (geometry[-1, :] == 1)
    u_outlet = xp.maximum(u[-1, :], 0.0)  # only outward-directed velocity carries mass out
    outlet_loss = u_outlet * C_field[-1, :] * outlet_pore_mask
    C_new[-1, :] = xp.where(outlet_pore_mask, xp.maximum(C_new[-1, :] - outlet_loss, 0.0), C_new[-1, :])
    return C_new, outlet_loss


def advect_and_deplete_dissolved_field(C_field, u, v, sink_rate_field, geometry, C_max, inlet_columns=2,
                                       backend=None):
    """FIX: flux-conservative donor-cell scheme with solid-boundary flux
    zeroing (prevents mass silently dropping into solid cells), no
    upper-clip on C_new, and geometry-masked inlet reset. Returns the
    inlet-injected mass sum too, for the closed mass ledger.

    v24 FIX (open-outflow outlet BC): the x-direction (flow direction) face
    flux used np.roll, which wraps the outlet face (x=nx-1) back onto the
    inlet face (x=0) periodically. That silently either (a) re-injects
    outlet-bound dissolved mass back into the domain for one sub-step, or
    (b) discards it unaccounted for when the inlet columns are immediately
    overwritten to C_max right after. Neither is physical for an open
    flow-through core, and it is the root cause of the >100% mass-balance
    error observed in the most-damaged (heavy_low_quality) run.

    Fix: the x-face at the outlet (nx-1 -> 0 wrap) is explicitly excluded
    from the periodic flux stencil, and outflow at that face is instead
    computed with an explicit one-sided upwind term subtracted from
    C_new[-1,:] and returned as outlet_lost_wt_sum, so it is booked into a
    real M_out_dissolved ledger entry instead of disappearing. The
    y-direction (domain side walls) is left periodic as before.

    v26: array-module aware (cupy/numpy). The two returned sums are 0-d
    arrays on the SAME device as the fields (no host sync); callers convert
    with float() only when they log. With backend= the heavy part is one
    fused CUDA kernel.
    """
    xp = get_array_module(C_field, u, geometry)
    if backend is not None:
        C_new, outlet_loss = backend.advect_core(C_field, u, v, sink_rate_field, geometry)
    else:
        C_new, outlet_loss = _advect_core_ref(xp, C_field, u, v, sink_rate_field, geometry)
    outlet_lost_wt_sum = xp.sum(outlet_loss)

    mass_before_reset = xp.sum(C_new[:inlet_columns, :])
    inlet_pore_mask = (geometry[:inlet_columns, :] == 1)
    C_new[:inlet_columns, :] = xp.where(inlet_pore_mask, C_max, C_new[:inlet_columns, :])
    mass_after_reset = xp.sum(C_new[:inlet_columns, :])
    inlet_injected_wt_sum = mass_after_reset - mass_before_reset
    return C_new, inlet_injected_wt_sum, outlet_lost_wt_sum


# ==============================================================================
# 5. NEIGHBOR LIST (لیست‌بندی سلولی برای برخورد ذرات)
# ==============================================================================
class NeighborList:
    """لیست‌بندی سلولی ساده (Cell-Linked List): فضا را به سلول‌هایی به‌اندازه
    قطر بیشینه ذره تقسیم می‌کند تا جست‌وجوی برخورد از O(N^2) به تقریباً
    O(N) کاهش یابد."""

    def __init__(self, nx, ny, cell_size):
        self.cell_size = max(cell_size, 1.0)
        self.nxc = max(int(nx / self.cell_size) + 1, 1)
        self.nyc = max(int(ny / self.cell_size) + 1, 1)

    def build(self, particles):
        grid = {}
        for idx, p in enumerate(particles):
            if p['status'] != 'active':
                continue
            cx, cy = int(p['x'] / self.cell_size), int(p['y'] / self.cell_size)
            grid.setdefault((cx, cy), []).append(idx)
        self.grid = grid

    def neighbors_of(self, p):
        cx, cy = int(p['x'] / self.cell_size), int(p['y'] / self.cell_size)
        result = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                result.extend(self.grid.get((cx + dx, cy + dy), []))
        return result


# ==============================================================================
# 6. DAMAGE METRICS: FDI (تراوایی) و PPR (تخلخل/حجم منفذی) به‌صورت مجزا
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
    """K/K0 = (phi/phi0)^n -- معادل کزنی-کارمن تعمیم‌یافته، طبق بخش ۳-۱۱ پروپوزال."""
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
    return float(n), float(1 - ss_res / ss_tot) if ss_tot > 0 else (float(n), np.nan)


def concentration_saturating_model(C, alpha, K_inf):
    """v13: تعمیم مدل نمایی به یک فرم اشباع‌شونده:
        k_eff/k0 = K_inf + (1-K_inf)*exp(-alpha*C)
    وقتی موازنه جرم فعال است (v12 به بعد)، منبع آسفالتین محلی تخلیه
    می‌شود و رسوب خودمحدود می‌گردد -- یعنی K/K0 به‌جای رفتن به صفر، به یک
    مقدار مجانبی (کف) K_inf همگرا می‌شود. اگر K_inf=0 باشد، این مدل دقیقاً
    به فرم نمایی ساده قبلی (concentration_exp_model) برمی‌گردد؛ یعنی این
    یک تعمیم است، نه یک مدل کاملاً متفاوت."""
    return K_inf + (1.0 - K_inf) * np.exp(-alpha * C)


def fit_concentration_saturating_model(df, min_C_change=1e-4, min_r2=0.5):
    """
    v15: رفع نکته (ج) بازبینی -- قبلاً این تابع برخلاف fit_civan_damage_model
    هیچ پرچمی برای «برخورد به مرز/غیرقابل‌اعتماد» نداشت، در نتیجه مقادیر
    کاملاً بی‌معنا اما با R² به‌ظاهر بالا گزارش می‌شد (مثال مشاهده‌شده:
    alpha=323.8 با K_inf~0.98 وقتی تغییر واقعی K فقط ۰.۷٪ بود؛ یا
    K_inf=1.6e-21 -- یعنی صفر مطلق -- که از نظر فیزیکی محال است). اکنون
    مشابه مدل Civan، اگر پارامترها به کران بچسبند یا alpha و K_inf به‌شدت
    همبسته باشند (fit عملاً غیرقابل‌تعیین)، یک status توضیحی برمی‌گردد و
    کاربر می‌داند این عدد را نباید فیزیکی تفسیر کند.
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


def fit_concentration_exp_model(df, min_C_change=1e-4, min_r2=0.5):
    """k_eff(t) = k0 * exp(-alpha * C(t)) -- رابطه سوم افزایش‌مقیاس طبق
    بخش نوآوری‌های پروپوزال، با C(t) = غلظت حجمی ذرات معلق+رسوب‌شده.
    v9: آستانه کیفیت R² اضافه شد (مشابه چک phi_change برای Civan/n) --
    وقتی تغییر غلظت خیلی کم است (مثلاً نفت سبک روی سنگ مرغوب)، فیت می‌تواند
    عددی بی‌معنی و غیرقابل‌اعتماد (حتی R² منفی) بدهد؛ به‌جای گزارش آن عدد،
    صریحاً NaN برمی‌گردانیم."""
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
            return np.nan, r2  # alpha نامعتبر گزارش می‌شود، اما r2 برای شفافیت حفظ می‌شود
        return float(alpha), float(r2)
    except Exception:
        return np.nan, np.nan


# ==============================================================================
# 7. VALIDATION TESTS (بخش ۳-۵-۵ پروپوزال: اعتبارسنجی عددی)
# ==============================================================================
def validate_poiseuille(nx=20, ny=50, F_body=1e-6, tau=1.0, max_iter=15000):
    """
    اعتبارسنجی LBM: مقایسه پروفیل سرعت حالت پایا در یک کانال مستقیم (بدون
    مانع) با حل تحلیلی جریان پوازوی: u(y) = F_body/(2*nu) * y * (H-y).
    خروجی: خطای L2 نسبی بین پروفیل عددی و تحلیلی.
    """
    geometry = np.ones((nx, ny), dtype=int)
    geometry[:, 0] = 0
    geometry[:, -1] = 0
    cs2 = D2Q9_CS2
    nu = cs2 * (tau - 0.5)

    g = np.zeros((nx, ny, 9))
    rho0 = 1.0
    u = np.zeros((nx, ny))
    v = np.zeros((nx, ny))

    for step in range(max_iter):
        p = np.sum(g, axis=2)
        u = np.sum(g * D2Q9_C[:, 0], axis=2) / rho0 + F_body / 2.0
        v = np.sum(g * D2Q9_C[:, 1], axis=2) / rho0
        u[geometry == 0] = 0.0
        v[geometry == 0] = 0.0
        p[geometry == 0] = 0.0
        g_eq = d2q9_equilibrium(p, u, v, rho0)
        g_post = d2q9_trt_collide(g, g_eq, tau, F_body)
        for i in range(9):
            g[:, :, i] = np.roll(np.roll(g_post[:, :, i], D2Q9_C[i, 0], axis=0), D2Q9_C[i, 1], axis=1)
        for i in range(9):
            g[geometry == 0, i] = g_post[geometry == 0, D2Q9_OPP[i]]

    u_numeric = u[nx // 2, :]
    y = np.arange(ny)
    H = ny - 1
    u_analytic = F_body / (2 * nu) * y * (H - y)

    mask = (y > 0) & (y < H)
    l2_error = np.sqrt(np.mean((u_numeric[mask] - u_analytic[mask]) ** 2)) / (np.max(np.abs(u_analytic)) + 1e-30)
    return l2_error, u_numeric, u_analytic


def validate_two_particle_elastic_collision(radius_m=1e-7, rho_particle=1150.0,
                                              v1=1e-3, v2=-1e-3, E_star=1e7):
    """
    اعتبارسنجی DEM: دو ذره با سرعت اولیه مخالف، تحت تماس هرتز (بدون درگ/چسبندگی)
    برخورد می‌کنند. تکانه کل باید حفظ شود (تا خطای عددی)؛ برای تماس کاملاً
    الاستیک، انرژی جنبشی هم باید حفظ شود. خروجی: خطای نسبی حفظ تکانه و انرژی.

    نکته پیاده‌سازی: dt به‌صورت خودکار از مقیاس زمانی برخورد هرتزی مشتق
    می‌شود (نه یک عدد دلخواه)، چون انتگرال‌گیری صریح روی نیروی سفت هرتز با
    dt نامتناسب بی‌ثبات می‌شود (تجربه‌شده در نسخه اول این تابع: سرریز عددی).
    """
    m_eff = (4.0/3.0) * np.pi * radius_m**3 * rho_particle
    R_eff = radius_m / 2.0
    v_rel0 = abs(v1 - v2)

    t_contact = 2.87 * (m_eff / (E_star * np.sqrt(R_eff) * v_rel0)) ** 0.4
    dt = t_contact / 2000.0
    max_steps = 6000

    x1, x2 = 0.0, 2 * radius_m * 1.001
    p1_0 = m_eff * v1 + m_eff * v2
    e1_0 = 0.5 * m_eff * v1 ** 2 + 0.5 * m_eff * v2 ** 2

    for step in range(max_steps):
        gap = (x2 - x1) - 2 * radius_m
        overlap = max(-gap, 0.0)
        v1, v2 = hertz_contact_newtonian_substep(m_eff, m_eff, v1, v2, max(overlap, 1e-30),
                                                   R_eff, E_star, dt, damping_ratio=0.0, n_sub=1)
        x1 += v1 * dt
        x2 += v2 * dt

    p1_f = m_eff * v1 + m_eff * v2
    e1_f = 0.5 * m_eff * v1 ** 2 + 0.5 * m_eff * v2 ** 2
    momentum_error = abs(p1_f - p1_0) / (abs(p1_0) + 1e-30)
    energy_error = abs(e1_f - e1_0) / (abs(e1_0) + 1e-30)
    return momentum_error, energy_error


# ==============================================================================
# 8. IMAGE SAVING
# ==============================================================================
def save_step_snapshot(geometry, original_geometry, particles, out_dir, step, run_tag):
    """v10: تصویر گام‌به‌گام (چون اجراها حالا خیلی طولانی‌ترند، دیدن روند
    میانی مهم‌تر شده، نه فقط پروفایل نهایی)."""
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.imshow(original_geometry.T, cmap='gray', origin='lower')
    px = [p['x'] for p in particles if p['status'] == 'active']
    py = [p['y'] for p in particles if p['status'] == 'active']
    if px:
        ax.scatter(px, py, c='dodgerblue', s=1.0, alpha=0.25, edgecolors='none', label='Suspended')
    dep_x, dep_y = np.where((original_geometry == 1) & (geometry == 0))
    if len(dep_x) > 0:
        ax.scatter(dep_x, dep_y, c='darkred', s=2.0, marker='s', label='Deposited')
    ax.set_title(f"{run_tag} | Step {step}")
    ax.legend(loc='upper right', fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"step_{step:06d}.png"), dpi=130, bbox_inches='tight')
    plt.close(fig)


def save_wettability_field(contact_angle_field, original_geometry, out_dir, run_tag):
    """میدان زاویه تماس نهایی: کجاها سطح نفت‌دوست‌تر شده (پوشش آسفالتین) --
    پاسخ مستقیم به فرضیه ۵ پروپوزال (سهم مستقل ترشوندگی از انسداد هندسی)."""
    fig, ax = plt.subplots(figsize=(9, 6))
    masked = np.where(original_geometry == 1, contact_angle_field, np.nan)
    im = ax.imshow(masked.T, cmap='coolwarm', origin='lower', vmin=0, vmax=180)
    ax.imshow(np.where(original_geometry == 0, 1, np.nan).T, cmap='gray', origin='lower', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label='Contact angle θ (deg) — 0=water-wet, 180=oil-wet')
    ax.set_title(f'Final Wettability Field — {run_tag}')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{run_tag}_Wettability_Field.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)


def save_psd_histogram(particles, out_dir, run_tag):
    """توزیع اندازه ذرات (PSD) نهایی — پاسخ به خواسته داوران بند ۲ (تأثیر
    دما/فشار/نوع نفت/wt% بر توزیع اندازه ذرات)."""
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


def save_validation_poiseuille_plot(u_numeric, u_analytic, l2_error, out_dir):
    fig, ax = plt.subplots(figsize=(7, 5))
    y = np.arange(len(u_numeric))
    ax.plot(u_analytic, y, 'k-', linewidth=2, label='Analytical Poiseuille')
    ax.plot(u_numeric, y, 'ro', markersize=4, label='LBM (HCZ) numerical')
    ax.set_xlabel('Velocity (lattice units)')
    ax.set_ylabel('Channel position y')
    ax.set_title(f'LBM Validation: Poiseuille Flow (L2 relative error = {l2_error:.3%})')
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "Validation_Poiseuille.png"), dpi=300, bbox_inches='tight')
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
    axes[0].set_xlabel('PVI (Pore Volumes Injected)'); axes[0].set_ylabel('K/K0'); axes[0].legend(); axes[0].grid(alpha=0.4)
    axes[1].set_xlabel('PVI (Pore Volumes Injected)'); axes[1].set_ylabel('FDI (%)'); axes[1].legend(); axes[1].grid(alpha=0.4)
    plt.suptitle(f'Rock Class Comparison — {oil_name}')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'Rock_Class_Comparison_{oil_key}.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def save_oil_type_comparison_per_rock(df_all, rock_class, oil_keys, oil_library, out_dir):
    """
    v14: خواسته صریح -- «منحنی‌های یکسان در مدیوم یکسان با تغییر نوع نفت».
    برخلاف save_rock_class_comparison (که نوع نفت را ثابت و رخساره را
    متغیر می‌کند)، این تابع رخساره/تراوایی را ثابت نگه می‌دارد (مثلاً یک
    فرمیشن low-perm یا medium یا high_quality مشخص) و فقط نوع سیال
    (light/medium/heavy) را عوض می‌کند تا اثر خالص نوع نفت بر الگوی
    رسوب‌گذاری و افت تراوایی در همان مدیوم دیده شود.
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    colors = {"light": "gold", "medium": "chocolate", "heavy": "black"}
    for ok in oil_keys:
        oil_name = oil_library[ok].name
        d = df_all[(df_all['Oil'] == oil_name) & (df_all['RockClass'] == rock_class)]
        if len(d) == 0:
            continue
        axes[0].plot(d['PVI'], d['Permeability_Ratio'], '-', color=colors.get(ok, 'gray'), label=oil_name)
        axes[1].plot(d['PVI'], d['FDI_Percent'], '-', color=colors.get(ok, 'gray'), label=oil_name)
    axes[0].set_xlabel('PVI (Pore Volumes Injected)'); axes[0].set_ylabel('K/K0')
    axes[0].legend(); axes[0].grid(alpha=0.4)
    axes[1].set_xlabel('PVI (Pore Volumes Injected)'); axes[1].set_ylabel('FDI (%)')
    axes[1].legend(); axes[1].grid(alpha=0.4)
    plt.suptitle(f'Oil-Type Comparison at Fixed Facies/Rock Class — "{rock_class}"')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'Oil_Type_Comparison_{rock_class}.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def save_damage_parameter_summary(param_df, out_dir):
    """نمودار میله‌ای خلاصه: n توانی (کزنی-کارمن) و alpha غلظتی برای هر ۹ ترکیب کنار هم."""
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
    plt.suptitle('Damage Model Parameter Summary Across All Rock×Oil Combinations')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'Damage_Parameter_Summary.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def save_facies_ensemble_comparison(ensemble_df, oil_name, out_dir):
    """
    v16: نمودار مقایسهٔ رخساره‌ها با میله‌های خطای انحراف‌معیار (نه یک
    عدد منفرد) -- پاسخ به یافتهٔ بازبینی دوم: نتیجهٔ «اثر رخساره» با یک
    واقعیت تصادفی منفرد قابل‌اتکا نیست. هر رخساره اینجا میانگین±انحراف‌
    معیار روی N واقعیت مستقل است.
    """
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
    axes[0].set_ylabel('FDI نهایی (%) — میانگین ± انحراف‌معیار')
    axes[0].set_title('شاخص آسیب سازندی (مبتنی بر تراوایی)')
    axes[0].grid(axis='y', alpha=0.4)

    axes[1].bar(order, means_ppr, yerr=stds_ppr, capsize=8, color='mediumpurple', alpha=0.85)
    for i, rc in enumerate(order):
        pts = ensemble_df[ensemble_df['RockClass'] == rc]['PPR_Percent'].values
        axes[1].scatter([i] * len(pts), pts, color='black', s=18, zorder=5, alpha=0.6)
    axes[1].set_ylabel('PPR نهایی (%) — میانگین ± انحراف‌معیار')
    axes[1].set_title('کاهش نسبی تخلخل (مبتنی بر تخلخل)')
    axes[1].grid(axis='y', alpha=0.4)

    n_real = ensemble_df.groupby('RockClass').size().max()
    plt.suptitle(f'Facies Ensemble Comparison — {oil_name} (N={n_real} independent geometry realizations)')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'Facies_Ensemble_Comparison_{oil_name.split()[0].lower()}.png'),
                dpi=300, bbox_inches='tight')
    plt.close(fig)


def run_facies_ensemble_study(oil_key, rock_classes, n_realizations, max_iter,
                               weights=(0.5, 0.35, 0.15), out_dir=None,
                               save_per_run_plots=False, target_pvi=None,
                               checkpoint_dir=None, max_wall_seconds=None, use_gpu=False,
                               grain_shape="circular"):
    """
    v16: مطالعهٔ ensemble رخساره -- پاسخ مستقیم به «راه ۱» بازبینی: به‌جای
    یک واقعیت تصادفی منفرد به‌ازای هر رخساره، n_realizations واقعیت
    مستقل (با geometry_seed_for(rc, r) برای r=0..n-1) اجرا می‌شود و
    میانگین±انحراف‌معیار FDI/PPR/K-ratio روی این مجموعه گزارش می‌شود --
    این تنها راهی است که «اثر رخساره» را از نویز یک نمونهٔ تصادفی خاص
    جدا می‌کند. نوع نفت عمداً ثابت نگه داشته می‌شود (طبق تصمیم: اثر نوع
    نفت در پژوهش دیگری ارائه می‌شود).

    هشدار زمان اجرا: هر واقعیت هزینهٔ محاسباتی یک اجرای کامل run_simulation
    را دارد؛ n_realizations×len(rock_classes) اجرای کامل انجام می‌شود.
    برای n_realizations=5 و ۳ رخساره، این یعنی ۱۵ اجرای کامل (در برابر ۳
    اجرای پایپ‌لاین اصلی برای همین نفت) -- زمان اجرا را از قبل تخمین بزنید.
    """
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
    oil = OIL_LIBRARY[oil_key]
    ensemble_rows = []
    facies_rows = []
    t0 = time.time()
    for rc in rock_classes:
        for real_idx in range(n_realizations):
            run_tag = f"{oil_key}_{rc}_r{real_idx}"
            print(f"\n----- Ensemble run: {run_tag} ({time.time()-t0:.0f}s elapsed) -----")
            np.random.seed(stable_seed(run_tag))
            ckpt_path = os.path.join(checkpoint_dir, f"checkpoint_{run_tag}.pkl") if checkpoint_dir else None
            while True:
                df, geom, orig_geom, particles = run_simulation(
                    rc, oil, weights=weights, max_iter=max_iter, seed=stable_seed(run_tag),
                    geom_realization=real_idx,
                    out_dir=(out_dir if save_per_run_plots else None), run_tag=run_tag,
                    target_pvi=target_pvi, checkpoint_path=ckpt_path, max_wall_seconds=max_wall_seconds,
                    use_gpu=use_gpu, grain_shape=grain_shape)
                if ckpt_path is None or not os.path.exists(ckpt_path):
                    break
            last = df.iloc[-1]
            ensemble_rows.append({
                'Oil': oil_key, 'RockClass': rc, 'Realization': real_idx,
                'PVI': last['PVI'], 'Permeability_Ratio': last['Permeability_Ratio'],
                'Porosity_Ratio': last['Porosity_Ratio'],
                'FDI_Percent': last['FDI_Percent'], 'PPR_Percent': last['PPR_Percent'],
            })
            props = measure_intrinsic_rock_properties(rc, realization=real_idx, use_gpu=use_gpu, grain_shape=grain_shape)
            props['Realization'] = real_idx
            facies_rows.append(props)

    ensemble_df = pd.DataFrame(ensemble_rows)
    facies_ens_df = pd.DataFrame(facies_rows)
    if out_dir is not None:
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
        print("\n===== خلاصهٔ ensemble رخساره =====")
        print(summary.to_string(index=False))
        save_facies_ensemble_comparison(ensemble_df, oil.name, out_dir)
    return ensemble_df, facies_ens_df


def save_run_curves(df, out_dir, run_tag):
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(df['PVI'], df['Permeability_Ratio'], 'b-o', label='$K/K_0$')
    ax1.plot(df['PVI'], df['Porosity_Ratio'], 'g-s', label=r'$\phi_{rock}/\phi_{rock,0}$')
    ax1.set_xlabel('PVI (Pore Volumes Injected) — real physical units')
    ax1.set_ylabel('Normalized Ratios')
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax2 = ax1.twinx()
    ax2.plot(df['PVI'], df['FDI_Percent'], 'r-^', label='FDI (%) [permeability-based]')
    ax2.plot(df['PVI'], df['PPR_Percent'], 'm-v', label='PPR (%) [porosity-based]')
    ax2.set_ylabel('FDI / PPR (%)')
    l1, lab1 = ax1.get_legend_handles_labels()
    l2, lab2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lab1 + lab2, loc='upper left', bbox_to_anchor=(1.12, 1.0), fontsize=8)
    plt.title(f'Formation Damage Evaluation — {run_tag}')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{run_tag}_FDI_PPR_Curve.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)


def save_attachment_type_map(geometry, original_geometry, attachment_type_field, out_dir, run_tag):
    """
    v14: نقشه نوع اتصال رسوب -- پاسخ به خواسته «الگوی چسبندگی منطقی‌تر»:
    نشان می‌دهد کدام سلول‌های رسوب‌شده مستقیماً به کانی سنگ چسبیده‌اند
    (لایه اول/Primary) و کدام‌ها روی رسوب قبلی نشسته‌اند (لایه ثانویه/
    رشد خوشه‌ای، Secondary). انتظار فیزیکی: رشد خوشه‌ای (نقاط ثانویه) باید
    حول هسته‌های اولیه (نقاط اولیه) متمرکز شود، نه به‌طور تصادفی پخش.
    """
    ATTACH_PRIMARY, ATTACH_SECONDARY = 1, 2
    fig = plt.figure(figsize=(10, 10))
    plt.imshow(original_geometry.T, cmap='gray', origin='lower')
    py, px = np.where(attachment_type_field.T == ATTACH_PRIMARY)
    if len(px) > 0:
        plt.scatter(px, py, c='royalblue', s=5.0, marker='s', label='Primary (rock-bound)')
    sy, sx = np.where(attachment_type_field.T == ATTACH_SECONDARY)
    if len(sx) > 0:
        plt.scatter(sx, sy, c='crimson', s=5.0, marker='s', label='Secondary (deposit-on-deposit)')
    plt.title(f'Deposition Attachment-Type Map — {run_tag}\n'
              f'(blue = attached to mineral grain, red = attached to prior deposit / cluster growth)')
    plt.legend(loc='upper right', bbox_to_anchor=(1.35, 1))
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{run_tag}_Attachment_Type_Map.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)


def save_run_final_profile(geometry, original_geometry, particles, out_dir, run_tag):
    fig = plt.figure(figsize=(10, 10))
    plt.imshow(original_geometry.T, cmap='gray', origin='lower')
    px = [p['x'] for p in particles if p['status'] == 'active']
    py = [p['y'] for p in particles if p['status'] == 'active']
    if px:
        plt.scatter(px, py, c='dodgerblue', s=1.5, alpha=0.2, label='Suspended', edgecolors='none')
    dep_x, dep_y = np.where((original_geometry == 1) & (geometry == 0))
    if len(dep_x) > 0:
        plt.scatter(dep_x, dep_y, c='darkred', s=4.0, marker='s', label='Deposited')
    plt.title(f'Post-Damage Profile — {run_tag}')
    plt.legend(loc='upper right', bbox_to_anchor=(1.25, 1))
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{run_tag}_Damaged_Rock_Profile.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)


# ==============================================================================
# 9. CORE LBM(HCZ)-DEM SIMULATION (رفع خلاء اصلی: بازگشت به DEM)
# ==============================================================================
# ==============================================================================
# DEM برداری‌شده (v21): جایگزین حلقهٔ پایتونی ذره‌به‌ذره
# ==============================================================================
def hertz_contact_vectorized(m1, m2, v1, v2, overlap0, R_eff, E_star, dt_total,
                             damping_ratio=0.7, n_sub_min=50, n_sub_max=2000):
    """نسخهٔ برداری hertz_contact_newtonian_substep برای همهٔ جفت‌های تماس
    به‌طور هم‌زمان. قرارداد علامت: v_rel = v1 - v2 > 0 یعنی نزدیک‌شدن."""
    v1 = np.array(v1, dtype=float)
    v2 = np.array(v2, dtype=float)
    valid = (overlap0 > 0) & (m1 >= 1e-24) & (m2 >= 1e-24)
    if not np.any(valid):
        return v1
    idx = np.where(valid)[0]
    m1s, m2s, R = m1[idx], m2[idx], R_eff[idx]
    ov = np.minimum(overlap0[idx], 2.0 * R)
    m_eff = (m1s * m2s) / (m1s + m2s)
    A = (4.0 / 3.0) * E_star * np.sqrt(R)
    omega = np.sqrt(np.maximum(A * np.sqrt(ov), 1e-30) / m_eff)
    n_sub = np.clip(omega * dt_total / 0.15, n_sub_min, n_sub_max).astype(int)
    c = 2.0 * damping_ratio * m_eff * omega
    dts = dt_total / n_sub
    cap = np.maximum(ov * 3.0, 1e-12)
    a1, a2 = v1[idx], v2[idx]
    active = np.ones(len(idx), dtype=bool)
    with np.errstate(all='ignore'):
        for it in range(int(n_sub.max())):
            active &= (it < n_sub) & (ov > 0)
            k = np.where(active)[0]
            if len(k) == 0:
                break
            vr = a1[k] - a2[k]
            F = np.maximum(A[k] * ov[k] ** 1.5 + c[k] * vr, 0.0)
            a1[k] -= F / m1s[k] * dts[k]
            a2[k] += F / m2s[k] * dts[k]
            ov[k] = np.clip(ov[k] + (a1[k] - a2[k]) * dts[k], 0.0, cap[k])
    v1[idx] = a1
    return v1


def _find_candidate_pairs(x, y, cell_size=2.0):
    """لیست سلولی برداری: همهٔ جفت‌های (i, j) با i != j در ۹ سلول همسایه."""
    n = len(x)
    cx = np.trunc(x / cell_size).astype(np.int64) + 2
    cy = np.trunc(y / cell_size).astype(np.int64) + 2
    M = int(cy.max()) + 4
    key = cx * M + cy
    order = np.argsort(key, kind='stable')
    sk = key[order]
    I_all, J_all = [], []
    ar = np.arange(n)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            nk = (cx + ox) * M + (cy + oy)
            lo = np.searchsorted(sk, nk, 'left')
            cnt = np.searchsorted(sk, nk, 'right') - lo
            tot = int(cnt.sum())
            if tot == 0:
                continue
            I = np.repeat(ar, cnt)
            within = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            J = order[np.repeat(lo, cnt) + within]
            I_all.append(I)
            J_all.append(J)
    if not I_all:
        return np.zeros(0, int), np.zeros(0, int)
    I = np.concatenate(I_all)
    J = np.concatenate(J_all)
    keep = I != J
    return I[keep], J[keep]


def dem_particle_step_vectorized(particles, u, v, geometry, attachment_type_field, contact_angle_field,
                                 curv_field, grad_Px_lbm, grad_Py_lbm, delta_deposit, C_dissolved_field,
                                 reaction_force_x, reaction_force_y, uconv, oil, nu, tau_fluid, weights,
                                 adhesion_model, theta_wet_coated_deg, gamma_rock_mult, gamma_self_mult,
                                 ATTACH_ROCK, ATTACH_PRIMARY, ATTACH_SECONDARY, cell_oil_mass_kg,
                                 M_exited_holder, M_trapped_holder, cell_size=2.0):
    """یک گام کامل DEM برای همهٔ ذرات فعال با عملیات آرایه‌ای numpy (به‌جای
    حلقهٔ پایتونی). فیزیک همان حلقهٔ قبلی است؛ تفاوت: همهٔ ذرات هم‌زمان و بر
    اساس وضعیت ابتدای گام به‌روز می‌شوند (Jacobi به‌جای Gauss-Seidel)."""
    nx, ny = geometry.shape
    act = [p for p in particles if p['status'] == 'active']
    if not act:
        return
    x = np.array([p['x'] for p in act], dtype=float)
    y = np.array([p['y'] for p in act], dtype=float)
    pu = np.array([p['u'] for p in act], dtype=float)
    pv = np.array([p['v'] for p in act], dtype=float)
    d_nm = np.array([p['d_nm'] for p in act], dtype=float)
    mass = np.array([p['mass_kg'] for p in act], dtype=float)

    ix = np.rint(x).astype(np.int64)
    iy = np.rint(y).astype(np.int64)
    inb = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    for k in np.where(~inb)[0]:
        M_exited_holder[0] += act[k]['mass_kg']
        act[k]['status'] = 'lost'
    sel = np.where(inb)[0]
    if len(sel) == 0:
        return
    act = [act[k] for k in sel]
    x, y, pu, pv, d_nm, mass, ix, iy = (a[sel] for a in (x, y, pu, pv, d_nm, mass, ix, iy))
    n = len(x)
    dx, dt = uconv.dx, uconv.dt

    # ---- درگ ----
    u_f, v_f = u[ix, iy], v[ix, iy]
    r_m = d_nm * 1e-9 / 2.0
    r_lattice = r_m / dx
    mu_physical = uconv.nu_physical * uconv.rho_physical
    du, dv = u_f - pu, v_f - pv
    rel = np.sqrt(du ** 2 + dv ** 2) + 1e-30
    Re_p = rel * (d_nm * 1e-9 / dx) / max(nu, 1e-6)
    dcf = np.where(Re_p < 1000, 1.0 + 0.15 * Re_p ** 0.687, 0.44 / 24.0 * Re_p)
    tau_p = mass / (6.0 * np.pi * mu_physical * r_m * dcf + 1e-300)
    omega_p = np.minimum(1.0 - np.exp(-dt / tau_p), 1.0)
    dvx, dvy = omega_p * du, omega_p * dv
    pu += dvx
    pv += dvy

    # ---- تماس هرتز ذره-ذره ----
    I, J = _find_candidate_pairs(x, y, cell_size)
    if len(I):
        ddx_, ddy_ = x[J] - x[I], y[J] - y[I]
        dist = np.sqrt(ddx_ ** 2 + ddy_ ** 2) + 1e-9
        ov_lat = (d_nm[I] + d_nm[J]) * 1e-9 / (2 * dx) - dist
        c = (ov_lat > 0) & ~((ddx_ == 0.0) & (ddy_ == 0.0))
        if np.any(c):
            I, J, ddx_, ddy_, dist, ov_lat = I[c], J[c], ddx_[c], ddy_[c], dist[c], ov_lat[c]
            nxn, nyn = ddx_ / dist, ddy_ / dist
            v1n = (pu[I] * nxn + pv[I] * nyn) * dx / dt
            v2n = (pu[J] * nxn + pv[J] * nyn) * dx / dt
            R_eff = (r_m[I] * r_m[J]) / (r_m[I] + r_m[J])
            v1n_new = hertz_contact_vectorized(mass[I], mass[J], v1n, v2n, ov_lat * dx, R_eff,
                                               oil.E_star_Pa, dt)
            dv1 = (v1n_new - v1n) * dt / dx
            ok = np.isfinite(dv1) & (np.abs(dv1) < 1.0)
            pu += np.bincount(I[ok], weights=dv1[ok] * nxn[ok], minlength=n)
            pv += np.bincount(I[ok], weights=dv1[ok] * nyn[ok], minlength=n)

    # ---- جابجایی + براونی ----
    D_brown = K_B * oil.T_res / (6.0 * np.pi * mu_physical * r_m + 1e-300)
    sigma = np.minimum(np.sqrt(2.0 * D_brown * dt) / dx, 0.5)
    x_old, y_old = x.copy(), y.copy()
    x = x + pu + np.random.normal(0.0, sigma)
    y = y + pv + np.random.normal(0.0, sigma)

    # ---- بازتاب از جامد: برگشت به موقعیت قبلی (نه مرکز سلول، تا ذرات هم‌مکان نشوند) ----
    ix2, iy2 = np.rint(x).astype(np.int64), np.rint(y).astype(np.int64)
    in2 = (ix2 >= 0) & (ix2 < nx) & (iy2 >= 0) & (iy2 < ny)
    hit = np.zeros(n, dtype=bool)
    hit[in2] = geometry[ix2[in2], iy2[in2]] == 0
    x[hit], y[hit] = x_old[hit], y_old[hit]
    pu[hit] *= -0.3
    pv[hit] *= -0.3

    # ---- نیروی واکنش روی سیال ----
    s_minus_local = 1.0 / (TRT_MAGIC_LAMBDA / (tau_fluid - 0.5) + 0.5)
    denom = max((1.0 - 0.5 * s_minus_local) * uconv.rho_physical * dx ** 3 * (dx / dt), 1e-300)
    flat = ix * ny + iy
    reaction_force_x += np.bincount(flat, weights=-mass * dvx * (dx / dt) / denom,
                                    minlength=nx * ny).reshape(nx, ny)
    reaction_force_y += np.bincount(flat, weights=-mass * dvy * (dx / dt) / denom,
                                    minlength=nx * ny).reshape(nx, ny)

    # ---- شمارش همسایه‌های جامد (سنگ / رسوب) ----
    search_r = np.maximum(1, np.ceil(r_lattice + 0.8)).astype(np.int64)
    Rmax = int(search_r.max())
    n_rock = np.zeros(n, dtype=np.int64)
    n_dep = np.zeros(n, dtype=np.int64)
    for ddx in range(-Rmax, Rmax + 1):
        for ddy in range(-Rmax, Rmax + 1):
            if ddx == 0 and ddy == 0:
                continue
            nxi, nyi = ix + ddx, iy + ddy
            m = ((abs(ddx) <= search_r) & (abs(ddy) <= search_r)
                 & (nxi >= 0) & (nxi < nx) & (nyi >= 0) & (nyi < ny)
                 & (np.sqrt(ddx ** 2 + ddy ** 2) <= r_lattice + 1.2))
            k = np.where(m)[0]
            if len(k) == 0:
                continue
            solid = geometry[nxi[k], nyi[k]] == 0
            rock = attachment_type_field[nxi[k], nyi[k]] == ATTACH_ROCK
            n_rock[k] += solid & rock
            n_dep[k] += solid & ~rock
    n_tot = n_rock + n_dep
    near = n_tot > 0

    # ---- جذب کوتاه‌برد به سمت نزدیک‌ترین جامد ----
    far = np.where(~near)[0]
    if len(far):
        fx, fy = ix[far], iy[far]
        min_d = np.full(len(far), 1e9)
        anx = np.zeros(len(far))
        any_ = np.zeros(len(far))
        for ddx in range(-3, 4):
            for ddy in range(-3, 4):
                nxi, nyi = fx + ddx, fy + ddy
                okb = (nxi >= 0) & (nxi < nx) & (nyi >= 0) & (nyi < ny)
                solid = np.zeros(len(far), dtype=bool)
                solid[okb] = geometry[nxi[okb], nyi[okb]] == 0
                dc = np.sqrt(ddx ** 2 + ddy ** 2) + 1e-9
                upd = solid & (dc < min_d)
                min_d[upd] = dc
                anx[upd] = -ddx / dc
                any_[upd] = -ddy / dc
        pull = min_d < 3.0
        s = 0.015 * (3.0 - min_d[pull]) / 3.0
        x[far[pull]] += s * anx[pull]
        y[far[pull]] += s * any_[pull]

    # ---- چسبندگی و نشست ----
    status_dep = np.zeros(n, dtype=bool)
    nr = np.where(near)[0]
    if len(nr):
        w_p, w_v, w_c = weights
        cx_, cy_ = ix[nr], iy[nr]
        wfac = wettability_factor_from_angle(contact_angle_field[cx_, cy_])
        if adhesion_model == "JKR":
            F_adh = 1.5 * np.pi * (oil.gamma_surface_J_m2 * wfac) * (d_nm[nr] * 1e-9 / 2.0)
        else:
            F_adh = np.array([dlvo_pulloff_force_N(oil, float(dd)) for dd in d_nm[nr]]) * (0.3 + 0.7 * wfac)
        affinity = (n_rock[nr] * gamma_rock_mult + n_dep[nr] * gamma_self_mult) / np.maximum(n_tot[nr], 1)
        F_adh_eff = F_adh * (1.0 + w_c * curv_field[cx_, cy_]) * affinity * n_tot[nr] ** 0.7
        vel_ms = np.sqrt(u_f[nr] ** 2 + v_f[nr] ** 2) * dx / dt
        F_shear = 6 * np.pi * (nu * dx ** 2 / dt * uconv.rho_physical) * r_m[nr] * vel_ms
        vol_m3 = (4.0 / 3.0) * np.pi * r_m[nr] ** 3
        gP = np.sqrt(grad_Px_lbm[cx_, cy_] ** 2 + grad_Py_lbm[cx_, cy_] ** 2) * 1e7 / dx
        F_det = w_v * F_shear + w_p * gP * vol_m3
        dep = F_adh_eff > F_det
        if np.any(dep):
            k = nr[dep]
            status_dep[k] = True
            fcell = ix[k] * ny + iy[k]
            # v22: accumulate TRUE physical volume (no *8). Amplification is applied
            # only when computing partial-BB weight so mass ledger / PPR stay physical.
            add = np.bincount(fcell, weights=vol_m3[dep] / dx ** 3, minlength=nx * ny)
            cells = np.unique(fcell)
            cxs, cys = cells // ny, cells % ny
            delta_deposit[cxs, cys] = np.minimum(1.0, delta_deposit[cxs, cys] + add[cells])
            full = delta_deposit[cxs, cys] >= 1.0
            fx, fy = cxs[full], cys[full]
            M_trapped_holder[0] += float(np.sum(C_dissolved_field[fx, fy] / 100.0 * cell_oil_mass_kg))
            C_dissolved_field[fx, fy] = 0.0
            geometry[fx, fy] = 0
            # نوع اتصال: مطابق حلقهٔ قبلی، آخرین ذرهٔ نشسته در هر سلول تعیین‌کننده است
            rev = fcell[::-1]
            _, first_in_rev = np.unique(rev, return_index=True)
            last_k = k[::-1][first_in_rev]
            att = np.where(n_rock[last_k] >= n_dep[last_k], ATTACH_PRIMARY, ATTACH_SECONDARY)
            attachment_type_field[ix[last_k], iy[last_k]] = att
            contact_angle_field[cxs, cys] = theta_wet_coated_deg

    # ---- بازنویسی در دیکشنری ذرات ----
    for k, p in enumerate(act):
        p['x'] = float(x[k])
        p['y'] = float(y[k])
        p['u'] = float(pu[k])
        p['v'] = float(pv[k])
        if status_dep[k]:
            p['status'] = 'deposited'


# ==============================================================================
# 9. CORE LBM(HCZ)-DEM SIMULATION -- v26: fully device-resident
# ==============================================================================
# v26: ALL state (LBM populations, geometry, deposit/dissolved/wettability/
# attachment fields, reaction forces AND the particles themselves) lives in
# xp arrays (cupy on GPU, numpy on CPU). Particles are a struct-of-arrays
# (ParticleStore) instead of a list of Python dicts, nucleation / deposition /
# erosion are vectorised, and nothing is copied host<->device inside the time
# loop except a few scalars at log time. Physics is the same as v25 (same
# formulas, same ordering inside a step); the only intended differences are
# (a) random-number draws are vectorised (statistically equivalent, not
# bit-identical to v25) and (b) the per-particle neighbour search is replaced
# by per-cell precomputed stencil fields (exactly equivalent).
class ParticleStore:
    """Struct-of-arrays container for ACTIVE suspended particles."""
    FIELDS = ("x", "y", "u", "v", "d_nm", "mass_kg")

    def __init__(self, xp):
        self.xp = xp
        for f in self.FIELDS:
            setattr(self, f, xp.zeros(0, dtype=xp.float64))

    @property
    def n(self):
        return int(self.x.shape[0])

    def set_all(self, **kw):
        for f in self.FIELDS:
            setattr(self, f, kw[f])

    def append(self, x, y, u, v, d_nm, mass_kg):
        xp = self.xp
        for f, a in zip(self.FIELDS, (x, y, u, v, d_nm, mass_kg)):
            setattr(self, f, xp.concatenate([getattr(self, f), xp.asarray(a, dtype=xp.float64)]))

    def keep(self, mask):
        for f in self.FIELDS:
            setattr(self, f, getattr(self, f)[mask])

    def to_list(self):
        h = {f: to_numpy(getattr(self, f)) for f in self.FIELDS}
        return [{'x': float(h['x'][k]), 'y': float(h['y'][k]), 'u': float(h['u'][k]), 'v': float(h['v'][k]),
                 'status': 'active', 'd_nm': float(h['d_nm'][k]), 'mass_kg': float(h['mass_kg'][k])}
                for k in range(self.n)]

    def to_host_dict(self):
        return {f: np.array(to_numpy(getattr(self, f)), dtype=float) for f in self.FIELDS}

    @classmethod
    def from_any(cls, obj, xp):
        st = cls(xp)
        if obj is None:
            return st
        if isinstance(obj, dict):
            st.set_all(**{f: xp.asarray(np.asarray(obj[f], dtype=float)) for f in cls.FIELDS})
            return st
        act = [p for p in obj if p.get('status', 'active') == 'active']
        if act:
            st.set_all(x=xp.asarray(np.array([p['x'] for p in act], dtype=float)),
                       y=xp.asarray(np.array([p['y'] for p in act], dtype=float)),
                       u=xp.asarray(np.array([p['u'] for p in act], dtype=float)),
                       v=xp.asarray(np.array([p['v'] for p in act], dtype=float)),
                       d_nm=xp.asarray(np.array([p['d_nm'] for p in act], dtype=float)),
                       mass_kg=xp.asarray(np.array([p['mass_kg'] for p in act], dtype=float)))
        return st


def _find_candidate_pairs_xp(xp, x, y, cell_size=2.0):
    """Cell-list candidate pairs (i, j), i != j, over the 9 neighbouring
    cells -- single repeat() so only one host sync per call."""
    n = int(x.shape[0])
    cx = xp.trunc(x / cell_size).astype(xp.int64) + 2
    cy = xp.trunc(y / cell_size).astype(xp.int64) + 2
    M = int(cy.max()) + 4
    key = cx * M + cy
    order = xp.argsort(key)
    sk = key[order]
    los, cnts = [], []
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            nk = (cx + ox) * M + (cy + oy)
            lo = xp.searchsorted(sk, nk, side='left')
            hi = xp.searchsorted(sk, nk, side='right')
            los.append(lo)
            cnts.append(hi - lo)
    lo_all = xp.concatenate(los)
    cnt_all = xp.concatenate(cnts)
    ar_all = xp.tile(xp.arange(n, dtype=xp.int64), 9)
    tot = int(cnt_all.sum())
    if tot == 0:
        z = xp.zeros(0, dtype=xp.int64)
        return z, z
    starts = xp.cumsum(cnt_all) - cnt_all
    I = xp.repeat(ar_all, cnt_all)
    within = xp.arange(tot, dtype=xp.int64) - xp.repeat(starts, cnt_all)
    J = order[xp.repeat(lo_all, cnt_all) + within]
    keep = I != J
    return I[keep], J[keep]


def _neighbor_count_fields(xp, geometry, attachment_type_field, ATTACH_ROCK, Tmax):
    """Per-cell solid-neighbour counts for every distance shell d <= Tmax:
    returns (shell_d [host np array], cum_rock[S,nx,ny], cum_dep[S,nx,ny]).
    cum_*[s] = number of solid (rock / deposit) cells whose offset distance
    is <= shell_d[s]. Equivalent to the legacy per-particle double loop but
    computed once per cell. Cells outside the domain count as not-solid."""
    nx, ny = geometry.shape
    R = int(np.floor(Tmax + 1e-12))
    d2s = sorted({a * a + b * b for a in range(-R, R + 1) for b in range(-R, R + 1)
                  if (a, b) != (0, 0) and np.sqrt(float(a * a + b * b)) <= Tmax})
    solid = (geometry == 0)
    rock = (attachment_type_field == ATTACH_ROCK)
    Pr = xp.pad((solid & rock).astype(xp.int32), R)
    Pd = xp.pad((solid & ~rock).astype(xp.int32), R)
    shell_d = np.sqrt(np.array(d2s, dtype=float))
    cum_r = xp.zeros((len(d2s), nx, ny), dtype=xp.int32)
    cum_d = xp.zeros((len(d2s), nx, ny), dtype=xp.int32)
    acc_r = xp.zeros((nx, ny), dtype=xp.int32)
    acc_d = xp.zeros((nx, ny), dtype=xp.int32)
    for s, d2 in enumerate(d2s):
        for a in range(-R, R + 1):
            for b in range(-R, R + 1):
                if a * a + b * b == d2:
                    acc_r = acc_r + Pr[R + a:R + a + nx, R + b:R + b + ny]
                    acc_d = acc_d + Pd[R + a:R + a + nx, R + b:R + b + ny]
        cum_r[s] = acc_r
        cum_d[s] = acc_d
    return shell_d, cum_r, cum_d


def dem_step_device(store, backend, u, v, geometry, attachment_type_field, contact_angle_field,
                    curv_field, grad_Px, grad_Py, delta_deposit, C_dissolved_field,
                    reaction_force_x, reaction_force_y, uconv, oil, nu, tau_fluid, weights,
                    adhesion_model, theta_wet_coated_deg, gamma_rock_mult, gamma_self_mult,
                    ATTACH_ROCK, ATTACH_PRIMARY, ATTACH_SECONDARY, cell_oil_mass_kg,
                    M_exited_holder, M_trapped_holder, cell_size=2.0):
    """One DEM step for all active particles, entirely on the device. Same
    physics and same ordering as v25's dem_particle_step_vectorized: drag
    relaxation -> Hertz contacts -> advection + Brownian -> solid reflection
    -> two-way reaction force -> wall-proximity counts -> short-range wall
    attraction -> adhesion-vs-detachment deposition."""
    xp = store.xp
    nx, ny = geometry.shape
    if store.n == 0:
        return
    x, y, pu, pv, d_nm, mass = store.x, store.y, store.u, store.v, store.d_nm, store.mass_kg

    ix = xp.rint(x).astype(xp.int64)
    iy = xp.rint(y).astype(xp.int64)
    inb = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    M_exited_holder[0] = M_exited_holder[0] + xp.sum(xp.where(inb, 0.0, mass))
    sel = xp.nonzero(inb)[0]
    if sel.shape[0] == 0:
        store.set_all(x=x[:0], y=y[:0], u=pu[:0], v=pv[:0], d_nm=d_nm[:0], mass_kg=mass[:0])
        return
    x, y, pu, pv, d_nm, mass, ix, iy = (a[sel] for a in (x, y, pu, pv, d_nm, mass, ix, iy))
    n = int(x.shape[0])
    dx, dt = uconv.dx, uconv.dt

    # ---- drag (exact analytical relaxation) ----
    u_f, v_f = u[ix, iy], v[ix, iy]
    r_m = d_nm * 1e-9 / 2.0
    r_lattice = r_m / dx
    mu_physical = uconv.nu_physical * uconv.rho_physical
    du, dv = u_f - pu, v_f - pv
    rel = xp.sqrt(du ** 2 + dv ** 2) + 1e-30
    Re_p = rel * (d_nm * 1e-9 / dx) / max(nu, 1e-6)
    dcf = xp.where(Re_p < 1000, 1.0 + 0.15 * Re_p ** 0.687, 0.44 / 24.0 * Re_p)
    tau_p = mass / (6.0 * np.pi * mu_physical * r_m * dcf + 1e-300)
    omega_p = xp.minimum(1.0 - xp.exp(-dt / tau_p), 1.0)
    dvx, dvy = omega_p * du, omega_p * dv
    pu = pu + dvx
    pv = pv + dvy

    # ---- particle-particle Hertz contact ----
    I, J = _find_candidate_pairs_xp(xp, x, y, cell_size)
    if I.shape[0]:
        ddx_, ddy_ = x[J] - x[I], y[J] - y[I]
        dist = xp.sqrt(ddx_ ** 2 + ddy_ ** 2) + 1e-9
        ov_lat = (d_nm[I] + d_nm[J]) * 1e-9 / (2 * dx) - dist
        c = (ov_lat > 0) & ~((ddx_ == 0.0) & (ddy_ == 0.0))
        cidx = xp.nonzero(c)[0]
        if cidx.shape[0]:
            I, J, ddx_, ddy_, dist, ov_lat = I[cidx], J[cidx], ddx_[cidx], ddy_[cidx], dist[cidx], ov_lat[cidx]
            nxn, nyn = ddx_ / dist, ddy_ / dist
            v1n = (pu[I] * nxn + pv[I] * nyn) * dx / dt
            v2n = (pu[J] * nxn + pv[J] * nyn) * dx / dt
            R_eff = (r_m[I] * r_m[J]) / (r_m[I] + r_m[J])
            v1n_new = backend.hertz(mass[I], mass[J], v1n, v2n, ov_lat * dx, R_eff, oil.E_star_Pa, dt)
            dv1 = (v1n_new - v1n) * dt / dx
            ok = xp.isfinite(dv1) & (xp.abs(dv1) < 1.0)
            dv1 = xp.where(ok, dv1, 0.0)
            pu = pu + xp.bincount(I, weights=dv1 * nxn, minlength=n)
            pv = pv + xp.bincount(I, weights=dv1 * nyn, minlength=n)

    # ---- advection + Brownian motion ----
    D_brown = K_B * oil.T_res / (6.0 * np.pi * mu_physical * r_m + 1e-300)
    sigma = xp.minimum(xp.sqrt(2.0 * D_brown * dt) / dx, 0.5)
    x_old, y_old = x, y
    x = x + pu + xp.random.standard_normal(n) * sigma
    y = y + pv + xp.random.standard_normal(n) * sigma

    # ---- reflect from solid back to previous position ----
    ix2, iy2 = xp.rint(x).astype(xp.int64), xp.rint(y).astype(xp.int64)
    in2 = (ix2 >= 0) & (ix2 < nx) & (iy2 >= 0) & (iy2 < ny)
    ixc, iyc = xp.clip(ix2, 0, nx - 1), xp.clip(iy2, 0, ny - 1)
    hit = in2 & (geometry[ixc, iyc] == 0)
    x = xp.where(hit, x_old, x)
    y = xp.where(hit, y_old, y)
    pu = xp.where(hit, pu * -0.3, pu)
    pv = xp.where(hit, pv * -0.3, pv)

    # ---- two-way reaction force on the fluid ----
    s_minus_local = 1.0 / (TRT_MAGIC_LAMBDA / (tau_fluid - 0.5) + 0.5)
    denom = max((1.0 - 0.5 * s_minus_local) * uconv.rho_physical * dx ** 3 * (dx / dt), 1e-300)
    flat = ix * ny + iy
    reaction_force_x += xp.bincount(flat, weights=-mass * dvx * (dx / dt) / denom,
                                    minlength=nx * ny).reshape(nx, ny)
    reaction_force_y += xp.bincount(flat, weights=-mass * dvy * (dx / dt) / denom,
                                    minlength=nx * ny).reshape(nx, ny)

    # ---- wall proximity: solid-neighbour counts from precomputed shell fields ----
    T_p = r_lattice + 1.2
    Tmax = float(T_p.max())
    shell_d, cum_r, cum_d = _neighbor_count_fields(xp, geometry, attachment_type_field, ATTACH_ROCK, Tmax)
    S = int(shell_d.shape[0])
    kp = xp.searchsorted(xp.asarray(shell_d), T_p, side='right')
    sidx = xp.clip(kp - 1, 0, S - 1)
    n_rock = xp.where(kp > 0, cum_r[sidx, ix, iy], 0).astype(xp.int64)
    n_dep = xp.where(kp > 0, cum_d[sidx, ix, iy], 0).astype(xp.int64)
    n_tot = n_rock + n_dep
    near = n_tot > 0

    # ---- short-range attraction towards the nearest solid (particles not near a wall) ----
    min_d_f, anx_f, any_f = backend.attraction(geometry)
    md, anx, any_ = min_d_f[ix, iy], anx_f[ix, iy], any_f[ix, iy]
    pull = (~near) & (md < 3.0)
    s_att = 0.015 * (3.0 - md) / 3.0
    x = x + xp.where(pull, s_att * anx, 0.0)
    y = y + xp.where(pull, s_att * any_, 0.0)

    # ---- adhesion vs detachment -> deposition ----
    w_p, w_v, w_c = weights
    wfac = wettability_factor_from_angle(contact_angle_field[ix, iy])
    if adhesion_model == "JKR":
        F_adh = 1.5 * np.pi * (oil.gamma_surface_J_m2 * wfac) * r_m
    else:
        d_host = to_numpy(d_nm)
        F_adh = xp.asarray(np.array([dlvo_pulloff_force_N(oil, float(dd)) for dd in d_host])) * (0.3 + 0.7 * wfac)
    affinity = (n_rock * gamma_rock_mult + n_dep * gamma_self_mult) / xp.maximum(n_tot, 1)
    F_adh_eff = F_adh * (1.0 + w_c * curv_field[ix, iy]) * affinity * n_tot ** 0.7
    vel_ms = xp.sqrt(u_f ** 2 + v_f ** 2) * dx / dt
    F_shear = 6 * np.pi * (nu * dx ** 2 / dt * uconv.rho_physical) * r_m * vel_ms
    vol_m3 = (4.0 / 3.0) * np.pi * r_m ** 3
    gP = xp.sqrt(grad_Px[ix, iy] ** 2 + grad_Py[ix, iy] ** 2) * 1e7 / dx
    F_det = w_v * F_shear + w_p * gP * vol_m3
    dep = near & (F_adh_eff > F_det)

    kdep = xp.nonzero(dep)[0]
    if kdep.shape[0]:
        fcell = ix * ny + iy
        # v26 LEDGER FIX: the deposited volume is taken from the particle's
        # MASS (mass/1150), not from its diameter. They are identical for every
        # particle except those whose nucleation was limited by the dissolved
        # mass actually present in the cell (their diameter is the sampled one
        # but their mass is smaller); using the diameter there created a little
        # mass out of nothing. Volume that does not fit in a cell (delta > 1)
        # is booked into the 'trapped' term instead of silently vanishing.
        add = xp.bincount(fcell, weights=xp.where(dep, mass / 1150.0 / dx ** 3, 0.0),
                          minlength=nx * ny).reshape(nx, ny)
        touched = add > 0
        delta_raw = delta_deposit + add
        excess = xp.where(touched, xp.maximum(delta_raw - 1.0, 0.0), 0.0)
        M_trapped_holder[0] = M_trapped_holder[0] + xp.sum(excess) * dx ** 3 * 1150.0
        delta_new = xp.minimum(1.0, delta_raw)
        delta_deposit[...] = xp.where(touched, delta_new, delta_deposit)
        full = touched & (delta_deposit >= 1.0)
        M_trapped_holder[0] = M_trapped_holder[0] + xp.sum(xp.where(full, C_dissolved_field / 100.0 * cell_oil_mass_kg, 0.0))
        C_dissolved_field[...] = xp.where(full, 0.0, C_dissolved_field)
        geometry[...] = xp.where(full, 0, geometry)
        # attachment type: decided by the LAST depositing particle in each cell
        keys = fcell[kdep] * (n + 1) + kdep
        order = xp.argsort(keys)
        sk_cell = fcell[kdep][order]
        k_sorted = kdep[order]
        is_last = xp.concatenate([sk_cell[1:] != sk_cell[:-1], xp.ones(1, dtype=bool)])
        last_k = k_sorted[is_last]
        att = xp.where(n_rock[last_k] >= n_dep[last_k], ATTACH_PRIMARY, ATTACH_SECONDARY)
        attachment_type_field[ix[last_k], iy[last_k]] = att.astype(attachment_type_field.dtype)
        contact_angle_field[...] = xp.where(touched, theta_wet_coated_deg, contact_angle_field)

    keep = ~dep
    store.set_all(x=x[keep], y=y[keep], u=pu[keep], v=pv[keep], d_nm=d_nm[keep], mass_kg=mass[keep])


def nucleate_device(store, backend, oil, P_field, C_dissolved_field, geometry, nuc_rate_field,
                    cell_oil_mass_kg, max_active):
    """Vectorised nucleation: same rules as the v25 loop (row-major cell order,
    budget cap, mass limited by the dissolved mass actually present)."""
    xp = store.xp
    if store.n >= max_active:
        return
    nx, ny = geometry.shape
    mask = (geometry == 1) & (xp.random.random_sample((nx, ny)) < nuc_rate_field)
    idx = xp.nonzero(mask.ravel())[0]
    idx = idx[:max_active - store.n]
    if idx.shape[0] == 0:
        return
    xi, yi = idx // ny, idx % ny
    d_nm = oil.sample_particle_diameters_vec(P_field[xi, yi], xp)
    mass_new = (4.0 / 3.0) * np.pi * (d_nm * 1e-9 / 2.0) ** 3 * 1150.0
    mass_avail = (C_dissolved_field[xi, yi] / 100.0) * cell_oil_mass_kg
    mass_new = xp.minimum(mass_new, mass_avail)
    valid = mass_new > 0
    C_dissolved_field[xi, yi] = C_dissolved_field[xi, yi] - xp.where(valid, (mass_new / cell_oil_mass_kg) * 100.0, 0.0)
    xv, yv = xi[valid].astype(xp.float64), yi[valid].astype(xp.float64)
    zeros = xp.zeros(xv.shape[0])
    store.append(xv, yv, zeros, zeros, d_nm[valid], mass_new[valid])


def erode_device(store, geometry, original_geometry, delta_deposit, attachment_type_field,
                 C_dissolved_field, u, v, shear_stress_field, uconv, weights, tau_critical,
                 v_detach_crit, SECONDARY_DETACH_EASE, ATTACH_SECONDARY, M_exited_holder,
                 EROSION_RATE_PER_STEP=0.15, MIN_PARTICLE_DIAM_NM=2.0, backend=None):
    """Vectorised erosion: every eroding cell is independent, so the legacy
    cell-by-cell loop is exactly equivalent to this array form."""
    xp = store.xp
    w_p, w_v, w_c = weights
    curv = local_curvature_field(geometry, backend)
    deposit_mask = (original_geometry == 1) & (delta_deposit > 0)
    local_v = xp.sqrt(u ** 2 + v ** 2)
    ease = xp.where(attachment_type_field == ATTACH_SECONDARY, SECONDARY_DETACH_EASE, 1.0)
    eff_tau = tau_critical * (1.0 + w_c * curv) * ease
    eff_v = v_detach_crit * (1.0 + w_c * curv) * ease
    detach = deposit_mask & ((shear_stress_field > eff_tau) | (local_v > eff_v))
    removed = xp.where(detach, xp.minimum(delta_deposit, EROSION_RATE_PER_STEP), 0.0)
    delta_deposit -= removed
    removed_vol = removed * uconv.dx ** 3
    removed_mass = removed_vol * 1150.0
    valid = detach & (removed_mass > 0)
    d_eq_nm = 2.0 * (3.0 * removed_vol / (4.0 * np.pi)) ** (1.0 / 3.0) * 1e9
    small = valid & (d_eq_nm < MIN_PARTICLE_DIAM_NM)
    big = valid & ~small
    M_exited_holder[0] = M_exited_holder[0] + xp.sum(xp.where(small, removed_mass, 0.0))
    delta_deposit[...] = xp.where(small, 0.0, delta_deposit)
    geometry[...] = xp.where(small, 1, geometry)
    attachment_type_field[...] = xp.where(small, 0, attachment_type_field)
    bx, by = xp.nonzero(big)
    if bx.shape[0]:
        store.append(bx.astype(xp.float64), by.astype(xp.float64), u[bx, by], v[bx, by],
                     d_eq_nm[bx, by], removed_mass[bx, by])
    cleared = big & (delta_deposit <= 1e-9)
    geometry[...] = xp.where(cleared, 1, geometry)
    attachment_type_field[...] = xp.where(cleared, 0, attachment_type_field)


# Module-level knobs (tests shorten the warm-up; production values below).
STEADY_MIN_STEP = 800        # first step at which steady state may be declared
STEADY_TOL = 1e-6            # max |u - u_old| over 100 steps for steady state
HYDRO_VOL_BOOST = 5.0        # v23: amplify only the hydrodynamic effect of sub-cell deposits
MAX_ACTIVE_PARTICLES = 15000  # v10: hard cap on suspended particles
_STATE_LEN = 33              # length of the checkpoint state tuple (v24+ format)


def _to_dev(xp, a, dtype):
    return xp.ascontiguousarray(xp.array(np.asarray(a), dtype=dtype))   # always a private copy


def run_simulation(rock_class, oil: OilPVT, weights=(0.5, 0.35, 0.15),
                    max_iter=6000, v_detach_crit=0.02, tau_critical=5e-3,
                    F_body=1.5e-4, tau_fluid=1.0, seed=0,
                    adhesion_model="JKR", theta_wet_init_deg=90.0,
                    theta_wet_coated_deg=150.0,
                    out_dir=None, run_tag="run", uconv: UnitConverter = None,
                    snapshot_interval=5000, geom_realization=0, target_pvi=None,
                    checkpoint_path=None, max_wall_seconds=None, use_gpu=False,
                    vectorized_dem=True, grain_shape="circular", gpu_kernels=True):
    """v26: fully device-resident LBM-DEM run.

    use_gpu=True  -> every field, the LBM populations AND the particles live in
                     cupy arrays; the hot loops are fused CUDA kernels
                     (self-tested at start-up, automatic fallback per kernel);
                     nothing is copied to the host inside the time loop except
                     a few scalars at log time.
    use_gpu=False -> the same code runs on numpy (CPU).
    vectorized_dem is accepted for backward compatibility and ignored (the DEM
    is always the vectorised, device-resident implementation now).
    Geometry seed logic is unchanged (see geometry_seed_for)."""
    xp = cp if (use_gpu and gpu_is_available()) else np
    if use_gpu and xp is np:
        print(f"[{run_tag}] use_gpu=True requested but no CUDA GPU/cupy found -- falling back to CPU.")
    backend = get_backend(xp, use_kernels=gpu_kernels)
    on_gpu = xp is not np

    ATTACH_ROCK, ATTACH_PRIMARY, ATTACH_SECONDARY = 9, 1, 2
    GAMMA_ASPHALTENE_SELF_MULTIPLIER = 2.8   # v20
    GAMMA_ROCK_MULTIPLIER = 1.0
    SECONDARY_DETACH_EASE = 0.55

    _resumed = checkpoint_path is not None and os.path.exists(checkpoint_path)
    if _resumed:
        with open(checkpoint_path, 'rb') as _f:
            _ck = pickle.load(_f)
        _state_tuple = _ck['state']
        if len(_state_tuple) < _STATE_LEN:
            raise RuntimeError(
                f"[{run_tag}] Checkpoint at '{checkpoint_path}' was saved by an OLDER "
                f"version of this script (v23 or earlier, before the outlet "
                f"dissolved-mass-loss fix) and is not compatible with this state "
                f"format. Delete this .pkl checkpoint file and start that "
                f"combination fresh -- previously-logged CSV/PNG results are not "
                f"affected, only the in-progress run needs to restart from step 0."
            )
        (geometry_h, original_geometry_h, nx, ny, uconv, phi_0, K_0, nu,
         g_h, rfx_h, rfy_h, delta_h, theta_h,
         attach_h, C_h, cell_oil_mass_kg,
         mass_ledger_M0, M_exited_holder, M_in_holder, M_out_holder, M_trapped_holder, particles_h, steady_state_reached,
         u_old_h, Q_x_accum, Q_plane_accum, Q_x_count, damage_step, results_data,
         V_pore_real_m3, cumulative_volume_injected_m3, start_step, np_random_state) = _state_tuple
        np.random.set_state(np_random_state)
        if on_gpu:
            xp.random.seed(stable_seed(run_tag) + int(start_step))
        print(f"[{run_tag}] Resumed from checkpoint at step {start_step} "
              f"({len(results_data)} points already logged)")
        store = ParticleStore.from_any(particles_h, xp)
        M_exited_holder, M_in_holder = [float(M_exited_holder[0])], [float(M_in_holder[0])]
        M_out_holder, M_trapped_holder = [float(M_out_holder[0])], [float(M_trapped_holder[0])]
        Q_x_accum, Q_plane_accum = float(Q_x_accum), float(Q_plane_accum)
    else:
        geometry_h = generate_rock_geometry(rock_class, seed=geometry_seed_for(rock_class, geom_realization),
                                            grain_shape=grain_shape)
        nx, ny = geometry_h.shape
        original_geometry_h = geometry_h.copy()
        if uconv is None:
            uconv = UnitConverter(nx=nx, ny=ny)
        phi_0 = np.sum(geometry_h) / (nx * ny)
        K_0 = 1.0
        nu = D2Q9_CS2 * (tau_fluid - 0.5)

        g_h = np.zeros((nx, ny, 9))
        rfx_h = np.zeros((nx, ny)); rfy_h = np.zeros((nx, ny)); delta_h = np.zeros((nx, ny))
        theta_h = np.full((nx, ny), theta_wet_init_deg, dtype=float)
        attach_h = np.zeros((nx, ny), dtype=int)
        attach_h[geometry_h == 0] = ATTACH_ROCK
        C_h = np.full((nx, ny), oil.wt_asph, dtype=float)
        cell_oil_mass_kg = uconv.rho_physical * uconv.dx ** 3
        mass_ledger_M0 = [float(np.sum(C_h[geometry_h == 1] / 100.0 * cell_oil_mass_kg))]
        M_exited_holder = [0.0]
        M_in_holder = [0.0]
        M_out_holder = [0.0]   # v24 FIX: dissolved-phase mass lost through the outlet
        M_trapped_holder = [0.0]
        store = ParticleStore(xp)
        steady_state_reached = False
        u_old_h = np.zeros((nx, ny))
        Q_x_accum, Q_plane_accum, Q_x_count = 0.0, 0.0, 0
        damage_step = 0
        results_data = []
        start_step = 0
        V_pore_real_m3 = phi_0 * (nx * ny) * uconv.dx ** 3
        cumulative_volume_injected_m3 = 0.0
        if on_gpu:
            xp.random.seed(stable_seed(run_tag))

    # ---- everything below lives on the device (xp) ----
    geometry = _to_dev(xp, geometry_h, xp.int32)
    original_geometry = _to_dev(xp, original_geometry_h, xp.int32)
    g = _to_dev(xp, g_h, xp.float64)
    reaction_force_x = _to_dev(xp, rfx_h, xp.float64)
    reaction_force_y = _to_dev(xp, rfy_h, xp.float64)
    delta_deposit = _to_dev(xp, delta_h, xp.float64)
    contact_angle_field = _to_dev(xp, theta_h, xp.float64)
    attachment_type_field = _to_dev(xp, attach_h, xp.int32)
    C_dissolved_field = _to_dev(xp, C_h, xp.float64)
    u_old = _to_dev(xp, u_old_h, xp.float64)
    zero_sink = xp.zeros((nx, ny))
    g_buf = xp.empty_like(g)
    rho0 = 1.0
    t0_wall = time.time()
    u = v = p = None

    def _host_state(next_step):
        return (to_numpy(geometry).astype(np.int64), np.asarray(original_geometry_h), nx, ny, uconv, phi_0, K_0, nu,
                to_numpy(g), to_numpy(reaction_force_x), to_numpy(reaction_force_y), to_numpy(delta_deposit),
                to_numpy(contact_angle_field), to_numpy(attachment_type_field).astype(np.int64),
                to_numpy(C_dissolved_field), cell_oil_mass_kg,
                mass_ledger_M0, [float(M_exited_holder[0])], [float(M_in_holder[0])], [float(M_out_holder[0])],
                [float(M_trapped_holder[0])], store.to_list(), steady_state_reached,
                to_numpy(u_old), float(Q_x_accum), float(Q_plane_accum), int(Q_x_count), damage_step, results_data,
                V_pore_real_m3, cumulative_volume_injected_m3, next_step, np.random.get_state())

    def _save_checkpoint(next_step):
        _state = _host_state(next_step)
        assert len(_state) == _STATE_LEN
        with open(checkpoint_path, 'wb') as _f:
            pickle.dump({'state': _state}, _f)

    def _host_outputs():
        return (to_numpy(geometry).astype(original_geometry_h.dtype), np.asarray(original_geometry_h),
                store.to_list())

    for step in range(start_step, max_iter):
        # ---------------- LBM: fused collide (+ moments, shear, NT partial BB) and stream ----------------
        g_post, u, v, p, shear_stress_field = backend.collide(
            g, delta_deposit, geometry, reaction_force_x, reaction_force_y,
            F_body, tau_fluid, rho0, HYDRO_VOL_BOOST)
        g_new = backend.stream(g_post, geometry, g_buf)
        g_buf = g
        g = g_new
        reaction_force_x[...] = 0.0
        reaction_force_y[...] = 0.0

        if not steady_state_reached:
            if step % 100 == 0:
                err = float(xp.max(xp.abs(u - u_old)))
                u_old = u.copy()
                if step > STEADY_MIN_STEP and err < STEADY_TOL:
                    steady_state_reached = True
                    Q_x = float(xp.sum(xp.where(geometry == 1, u, 0.0)))
                    K_0 = (nu * Q_x) / (F_body * (nx * ny))
                    print(f"[{run_tag}] --- Steady State Reached. K_0 = {K_0:.4e} ---")
            if (checkpoint_path is not None and max_wall_seconds is not None
                    and step % 50 == 0 and (time.time() - t0_wall) > max_wall_seconds):
                _save_checkpoint(step + 1)
                print(f"[{run_tag}] Wall-time budget reached during warmup at step {step} "
                      f"-- checkpoint saved (steady_state_reached={steady_state_reached}).")
                geo_o, orig_o, parts_o = _host_outputs()
                return pd.DataFrame(results_data), geo_o, orig_o, parts_o
            continue

        # ---------------- thermodynamics + dissolved-phase transport ----------------
        P_field = oil.P_bubble + (p * 1e7)
        curv_field = local_curvature_field(geometry, backend)
        grad_Px_lbm, grad_Py_lbm = central_gradient(p, backend)
        nuc_rate_field = backend.nuc_rate(oil, P_field, C_dissolved_field)
        C_dissolved_field, inlet_injected_wt_sum, outlet_lost_wt_sum = advect_and_deplete_dissolved_field(
            C_dissolved_field, u, v, zero_sink, geometry, C_max=oil.wt_asph, backend=backend)
        M_in_holder[0] = M_in_holder[0] + (inlet_injected_wt_sum / 100.0) * cell_oil_mass_kg
        M_out_holder[0] = M_out_holder[0] + (outlet_lost_wt_sum / 100.0) * cell_oil_mass_kg

        # ---------------- particles: nucleation, DEM, erosion (all on the device) ----------------
        nucleate_device(store, backend, oil, P_field, C_dissolved_field, geometry, nuc_rate_field,
                        cell_oil_mass_kg, MAX_ACTIVE_PARTICLES)
        dem_step_device(
            store, backend, u, v, geometry, attachment_type_field, contact_angle_field, curv_field,
            grad_Px_lbm, grad_Py_lbm, delta_deposit, C_dissolved_field,
            reaction_force_x, reaction_force_y, uconv, oil, nu, tau_fluid, weights,
            adhesion_model, theta_wet_coated_deg, GAMMA_ROCK_MULTIPLIER, GAMMA_ASPHALTENE_SELF_MULTIPLIER,
            ATTACH_ROCK, ATTACH_PRIMARY, ATTACH_SECONDARY, cell_oil_mass_kg,
            M_exited_holder, M_trapped_holder)
        erode_device(
            store, geometry, original_geometry, delta_deposit, attachment_type_field, C_dissolved_field,
            u, v, shear_stress_field, uconv, weights, tau_critical, v_detach_crit,
            SECONDARY_DETACH_EASE, ATTACH_SECONDARY, M_exited_holder, backend=backend)

        # ---------------- flux accumulators (device scalars, no sync) ----------------
        Q_x_accum = Q_x_accum + xp.sum(xp.where(geometry == 1, u, 0.0))
        Q_plane_accum = Q_plane_accum + 0.5 * (xp.sum(xp.where(geometry[0, :] == 1, u[0, :], 0.0))
                                               + xp.sum(xp.where(geometry[-1, :] == 1, u[-1, :], 0.0)))
        Q_x_count += 1

        if step % 100 == 0:
            damage_step += 1
            pore_mask = (geometry == 1)
            phi_current_binary = float(xp.sum(geometry)) / (nx * ny)
            phi_current_eff = float(xp.sum(xp.where(original_geometry == 1, 1.0 - delta_deposit, 0.0))) / (nx * ny)
            Q_x_avg = float(Q_x_accum) / Q_x_count if Q_x_count > 0 else 0.0
            Q_plane_avg = float(Q_plane_accum) / Q_x_count if Q_x_count > 0 else 0.0
            Q_x_accum, Q_plane_accum, Q_x_count = 0.0, 0.0, 0

            # --- v23: robust permeability & PVI (no division-by-zero / NaN) ---
            if Q_x_avg > 1e-12 and np.isfinite(Q_x_avg) and K_0 > 0:
                K_current = (nu * Q_x_avg) / (F_body * (nx * ny))
                K_ratio = float(np.clip(K_current / K_0, 0.0, 1.5))
            else:
                K_current = 0.0
                K_ratio = 0.0

            phi_ratio = float(phi_current_eff / phi_0) if phi_0 > 0 else 0.0
            phi_ratio_binary = float(phi_current_binary / phi_0) if phi_0 > 0 else 0.0
            FDI_percent = (1.0 - K_ratio) * 100.0
            PPR_percent = (1.0 - phi_ratio) * 100.0

            Q_cross_section_lbm = Q_plane_avg if np.isfinite(Q_plane_avg) else 0.0
            Q_real_m3_s = Q_cross_section_lbm * (uconv.dx ** 3 / uconv.dt)
            delta_V_m3 = Q_real_m3_s * (100 * uconv.dt)
            if np.isfinite(delta_V_m3) and delta_V_m3 > 0:
                cumulative_volume_injected_m3 += delta_V_m3
            PVI = (cumulative_volume_injected_m3 / V_pore_real_m3
                   if (V_pore_real_m3 > 0 and np.isfinite(cumulative_volume_injected_m3)) else 0.0)
            reached_target_pvi = (target_pvi is not None) and (PVI >= target_pvi)

            n_deposited_binary = int(xp.sum((original_geometry == 1) & (geometry == 0)))
            n_suspended = store.n
            particle_concentration = (n_deposited_binary + n_suspended) / (nx * ny)
            deposited_volume_fraction = float(xp.sum(delta_deposit)) / (nx * ny)

            finite_pore = pore_mask & xp.isfinite(C_dissolved_field)
            n_fin = int(xp.sum(finite_pore))
            sum_C_pore = float(xp.sum(xp.where(finite_pore, C_dissolved_field, 0.0)))
            mean_dissolved_wt = sum_C_pore / n_fin if n_fin > 0 else 0.0

            M_dissolved_kg = sum_C_pore / 100.0 * cell_oil_mass_kg
            M_suspended_kg = float(xp.sum(store.mass_kg))
            M_deposited_kg = float(xp.sum(delta_deposit)) * uconv.dx ** 3 * 1150.0
            M_exited_kg = float(M_exited_holder[0])
            M_in_kg = float(M_in_holder[0])
            M_out_kg = float(M_out_holder[0])
            M_trapped_kg = float(M_trapped_holder[0])
            M_total_kg = M_dissolved_kg + M_suspended_kg + M_deposited_kg + M_exited_kg + M_out_kg + M_trapped_kg
            M_expected_kg = mass_ledger_M0[0] + M_in_kg
            mass_conservation_error_pct = (
                100.0 * (M_total_kg - M_expected_kg) / M_expected_kg
                if M_expected_kg and M_expected_kg > 0 and np.isfinite(M_total_kg) else 0.0)

            results_data.append({
                'RockClass': rock_class, 'Oil': oil.name, 'Step': step, 'Damage_Iteration': damage_step,
                'PVI': PVI,
                'Porosity_Ratio': phi_ratio, 'Porosity_Ratio_Binary': phi_ratio_binary,
                'Permeability_Ratio': K_ratio,
                'FDI_Percent': FDI_percent, 'PPR_Percent': PPR_percent,
                'Particle_Concentration': particle_concentration,
                'Deposited_Volume_Fraction': deposited_volume_fraction,
                'Mean_Dissolved_Asphaltene_wt': mean_dissolved_wt,
                'Suspended_Particles': n_suspended, 'Deposited_Cells': int(n_deposited_binary),
                'Mass_Dissolved_kg': M_dissolved_kg, 'Mass_Suspended_kg': M_suspended_kg,
                'Mass_Deposited_kg': M_deposited_kg, 'Mass_Exited_kg': M_exited_kg, 'Mass_In_kg': M_in_kg,
                'Mass_Out_Dissolved_kg': M_out_kg,
                'Mass_Trapped_kg': M_trapped_kg,
                'Mass_Conservation_Error_Percent': mass_conservation_error_pct,
            })
            print(f"[{run_tag}] Step {step:5d} | PVI={PVI:7.3f} | K/K0: {K_ratio:.4f} | FDI: {FDI_percent:5.2f}% "
                  f"| PPR: {PPR_percent:5.2f}% | Particles: {n_suspended} | Dissolved wt%: {mean_dissolved_wt:.3f} "
                  f"| Mass err: {mass_conservation_error_pct:+.2f}%")

            # --- v23: graceful stop when flow path is lost ---
            still_percolates = _percolates_x(to_numpy(geometry))
            flow_dead = (K_ratio < 0.02) or (Q_x_avg < 1e-10) or (not still_percolates)
            if flow_dead:
                print(f"[{run_tag}] Flow path lost at step {step} "
                      f"(K/K0={K_ratio:.4f}, percolates={still_percolates}, Q_x_avg={Q_x_avg:.2e}). "
                      f"Stopping gracefully with last valid state.")
                break

            if reached_target_pvi:
                print(f"[{run_tag}] Target PVI={target_pvi} reached at step {step} -- stopping.")
                break

        if out_dir is not None and step % snapshot_interval == 0:
            geo_o, orig_o, parts_o = _host_outputs()
            save_step_snapshot(geo_o, orig_o, parts_o, out_dir, step, run_tag)

        if (checkpoint_path is not None and max_wall_seconds is not None
                and step % 50 == 0 and (time.time() - t0_wall) > max_wall_seconds):
            _save_checkpoint(step + 1)
            print(f"[{run_tag}] Wall-time budget ({max_wall_seconds}s) reached at step {step} -- "
                  f"checkpoint saved, {len(results_data)} points logged so far. "
                  f"Re-invoke with the same checkpoint_path to resume.")
            geo_o, orig_o, parts_o = _host_outputs()
            return pd.DataFrame(results_data), geo_o, orig_o, parts_o

    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    geo_o, orig_o, parts_o = _host_outputs()
    df = pd.DataFrame(results_data)
    if out_dir is not None and len(df) > 0:
        save_run_curves(df, out_dir, run_tag)
        save_run_final_profile(geo_o, orig_o, parts_o, out_dir, run_tag)
        save_wettability_field(to_numpy(contact_angle_field), orig_o, out_dir, run_tag)
        save_psd_histogram(parts_o, out_dir, run_tag)
        save_attachment_type_map(geo_o, orig_o, to_numpy(attachment_type_field), out_dir, run_tag)

    return df, geo_o, orig_o, parts_o


# ==============================================================================
# 10. FUTURE-WORK HOOKS (بازدارنده شیمیایی -- فرضیه ۶؛ رینولدز مجزا -- فرضیه ۳)
# ==============================================================================
def evolutionary_calibration_hook(experimental_ppr_curve=None):
    if experimental_ppr_curve is None:
        print("[Future work] کالیبراسیون تکاملی وزن‌ها/پارامترها (gamma_surface_J_m2, "
              "E_star_Pa, weights) نیازمند داده تجربی است؛ فقط اسکلت آماده گذاشته شد.")
        return None
    raise NotImplementedError


def chemical_inhibitor_scenario_hook(inhibitor_efficiency=0.0):
    """فرضیه ۶ پروپوزال: بازدارنده شیمیایی باید پارامترهای برهم‌کنش سطحی را
    تغییر دهد. Placeholder: کاهش خطی gamma_surface_J_m2 و C_asph_scale
    متناسب با inhibitor_efficiency در [0,1]."""
    return {"gamma_scale": 1.0 - inhibitor_efficiency, "nucleation_scale": 1.0 - inhibitor_efficiency}


# ==============================================================================
# 11. MAIN
# ==============================================================================
if __name__ == "__main__":
    # ===================================================================
    # سوییچ GPU -- روی True بگذارید اگر cupy نصب و یک GPU واقعی CUDA در
    # دسترس است (مثل RTX 5080 شما). اگر cupy نصب نباشد یا GPU دیده نشود،
    # به‌طور خودکار و بی‌صدا روی CPU اجرا می‌شود (هیچ کرشی رخ نمی‌دهد).
    # FIX (صداقت مهم): من به GPU دسترسی ندارم و نتوانستم این مسیر را
    # روی سخت‌افزار واقعی تست کنم -- منطق backend-agnostic با numpy
    # اینجا کامل تست و تأیید شد، اما لطفاً قبل از یک اجرای طولانی، حتماً
    # همین بلوک اعتبارسنجی بالای این فایل (Poiseuille + دو-ذره) را با
    # USE_GPU=True هم یک‌بار اجرا کنید تا از صحت روی GPU خودتان مطمئن شوید.
    # ===================================================================
    USE_GPU = True

    # ===================================================================
    # حالت اجرا:
    #   "all"                      -> اجرای کامل قبلی (۹ ترکیب پشت‌سرهم + ensemble)
    #   ("low_quality", "light")   -> فقط همین یک ترکیب (برای اجرای موازی ۹ فایل)
    #   "combine"                  -> جمع‌کردن نتایج ۹ اجرای جدا + نمودارهای مقایسه‌ای
    # ===================================================================
    RUN_MODE = "all"

    if RUN_MODE != "all":
        import sys as _sys
        WEIGHTS = (0.5, 0.35, 0.15)
        ROCK_CLASSES_ALL = ["low_quality", "medium", "high_quality"]
        OIL_TYPES_ALL = ["light", "medium", "heavy"]
        MAX_ITER = 2000000
        SNAPSHOT_INTERVAL = 50000
        TARGET_PVI = 1.0
        MAX_WALL_SECONDS = 1800
        print(f"[PERF] numba JIT for Hertz contacts: {'ON' if _NUMBA_OK else 'OFF  (pip install numba  -> much faster)'}")
        if USE_GPU:
            print(f"[GPU] cupy imported: {_CUPY_IMPORTED}  |  GPU available: {gpu_is_available()}")

        if RUN_MODE == "combine":
            all_results, param_rows = [], []
            for oil_key in OIL_TYPES_ALL:
                for rc in ROCK_CLASSES_ALL:
                    tag = f"{oil_key}_{rc}"
                    f_res = os.path.join(OUTPUT_ROOT, tag, f"Results_{tag}.csv")
                    f_par = os.path.join(OUTPUT_ROOT, tag, f"Params_{tag}.csv")
                    if os.path.exists(f_res) and os.path.exists(f_par):
                        all_results.append(pd.read_csv(f_res))
                        param_rows.extend(pd.read_csv(f_par).to_dict('records'))
                        print(f"[combine] OK      {tag}")
                    else:
                        print(f"[combine] MISSING {tag}  (هنوز تمام نشده)")
            if all_results:
                df_all = pd.concat(all_results, ignore_index=True)
                df_all.to_csv(os.path.join(OUTPUT_ROOT, 'Formation_Damage_Results.csv'), index=False)
                param_df = pd.DataFrame(param_rows)
                param_df.to_csv(os.path.join(OUTPUT_ROOT, 'Damage_Model_Parameters.csv'), index=False)
                done_oils = sorted(set(df_all['Oil']))
                for oil_key in OIL_TYPES_ALL:
                    if OIL_LIBRARY[oil_key].name in done_oils:
                        try:
                            save_rock_class_comparison(df_all, oil_key, OIL_LIBRARY[oil_key].name, ROCK_CLASSES_ALL, OUTPUT_ROOT)
                        except Exception as e:
                            print(f"[combine] rock comparison for {oil_key} skipped: {e}")
                for rc in ROCK_CLASSES_ALL:
                    try:
                        save_oil_type_comparison_per_rock(df_all, rc, OIL_TYPES_ALL, OIL_LIBRARY, OUTPUT_ROOT)
                    except Exception as e:
                        print(f"[combine] oil comparison for {rc} skipped: {e}")
                try:
                    save_damage_parameter_summary(param_df, OUTPUT_ROOT)
                except Exception as e:
                    print(f"[combine] parameter summary skipped: {e}")
                print(f"\n[combine] {len(all_results)}/9 ترکیب جمع شد. خروجی‌ها در '{OUTPUT_ROOT}/'")
            else:
                print("[combine] هیچ نتیجهٔ کاملی پیدا نشد.")
            print("\n===== محاسبه مشخصات ذاتی رخساره‌ها (چند دقیقه طول می‌کشد) =====")
            facies_rows = [measure_intrinsic_rock_properties(rc, use_gpu=USE_GPU) for rc in ROCK_CLASSES_ALL]
            save_facies_characteristics_table(facies_rows, OUTPUT_ROOT)
            _sys.exit(0)

        rc, oil_key = RUN_MODE
        oil = OIL_LIBRARY[oil_key]
        run_tag = f"{oil_key}_{rc}"
        out_dir = os.path.join(OUTPUT_ROOT, run_tag)
        os.makedirs(out_dir, exist_ok=True)
        ckpt_path = os.path.join(OUTPUT_ROOT, f"checkpoint_{run_tag}.pkl")
        seed = stable_seed(run_tag)
        np.random.seed(seed)
        t_run0 = time.time()
        print(f"\n===== اجرای تکی: رخساره {rc} | نفت {oil.name} | هدف PVI={TARGET_PVI} | GPU={USE_GPU} =====")
        while True:
            df, geom, orig_geom, particles = run_simulation(
                rc, oil, weights=WEIGHTS, max_iter=MAX_ITER, seed=seed,
                out_dir=out_dir, run_tag=run_tag, snapshot_interval=SNAPSHOT_INTERVAL,
                target_pvi=TARGET_PVI, checkpoint_path=ckpt_path, max_wall_seconds=MAX_WALL_SECONDS,
                use_gpu=USE_GPU,
            )
            if not os.path.exists(ckpt_path):
                break
        if len(df) > 0:
            df.to_csv(os.path.join(out_dir, f"Results_{run_tag}.csv"), index=False)
            alpha, beta, flag = fit_civan_damage_model(df)
            n_power, r2_power = fit_power_law_damage_model(df)
            alpha_conc, r2_conc = fit_concentration_exp_model(df)
            alpha_sat, K_inf_sat, r2_sat, sat_status = fit_concentration_saturating_model(df)
            pd.DataFrame([{'Oil': oil_key, 'RockClass': rc,
                           'civan_alpha': alpha, 'civan_beta': beta, 'civan_status': flag,
                           'n_power_law': n_power, 'r2_power_law': r2_power,
                           'alpha_concentration': alpha_conc, 'r2_concentration': r2_conc,
                           'alpha_saturating': alpha_sat, 'K_inf_saturating': K_inf_sat,
                           'r2_saturating': r2_sat, 'saturating_status': sat_status}]).to_csv(
                os.path.join(out_dir, f"Params_{run_tag}.csv"), index=False)
        print(f"\n===== [{run_tag}] تمام شد در {(time.time()-t_run0)/3600:.1f} ساعت. "
              f"نتایج در '{out_dir}' =====")
        _sys.exit(0)

    print(f"[PERF] numba JIT for Hertz contacts: {'ON' if _NUMBA_OK else 'OFF  (pip install numba  -> much faster)'}")
    print("\n===== Running validation tests (بخش ۳-۵-۵ پروپوزال) =====")
    if USE_GPU:
        print(f"[GPU] cupy imported: {_CUPY_IMPORTED}  |  GPU available: {gpu_is_available()}")
    l2_err, u_num, u_ana = validate_poiseuille()
    print(f"[Validation] Poiseuille flow L2 relative error: {l2_err:.4%}")
    save_validation_poiseuille_plot(u_num, u_ana, l2_err, OUTPUT_ROOT)
    mom_err, en_err = validate_two_particle_elastic_collision()
    print(f"[Validation] Two-particle collision: momentum error={mom_err:.2e}, energy error={en_err:.2e}")

    WEIGHTS = (0.5, 0.35, 0.15)
    ROCK_CLASSES_ALL = ["low_quality", "medium", "high_quality"]
    OIL_TYPES_ALL = ["light", "medium", "heavy"]
    MAX_ITER = 2000000  # سقف ایمنی -- توقف واقعی با TARGET_PVI کنترل می‌شود
    SNAPSHOT_INTERVAL = 50000
    TARGET_PVI = 1.0
    MAX_WALL_SECONDS = 1800  # هر ۳۰ دقیقه چک‌پوینت خودکار -- در برابر قطعی/ری‌استارت مقاوم می‌کند؛ روی None بگذارید اگر مطمئنید اجرا بدون وقفه تا آخر ادامه می‌یابد
    N_REALIZATIONS = 5

    print("\n===== محاسبه مشخصات ذاتی رخساره‌ها (تخلخل/تراوایی/SSA/حجم) =====")
    facies_rows = []
    for rc in ROCK_CLASSES_ALL:
        props = measure_intrinsic_rock_properties(rc, use_gpu=USE_GPU)
        facies_rows.append(props)
        k_str = f"{props['Permeability_mD']:.2f}" if not np.isnan(props['Permeability_mD']) else "n/a"
        print(f"[Facies:{rc}] phi={props['Porosity']:.3f} | K={k_str} mD | "
              f"SSA={props['Specific_Surface_Area_1_per_m']:.3e} m^2/m^3")
    facies_df = save_facies_characteristics_table(facies_rows, OUTPUT_ROOT)

    # ---- ۹ ترکیب اصلی (۳ رخساره × ۳ نفت)، هرکدام با چک‌پوینت مستقل ----
    combos = [(rc, ok) for ok in OIL_TYPES_ALL for rc in ROCK_CLASSES_ALL]
    all_results, param_rows = [], []
    t_all0 = time.time()

    for idx, (rc, oil_key) in enumerate(combos):
        oil = OIL_LIBRARY[oil_key]
        run_tag = f"{oil_key}_{rc}"
        out_dir = os.path.join(OUTPUT_ROOT, run_tag)
        os.makedirs(out_dir, exist_ok=True)
        ckpt_path = os.path.join(OUTPUT_ROOT, f"checkpoint_{run_tag}.pkl")
        seed = stable_seed(run_tag)
        np.random.seed(seed)

        print(f"\n===== [{idx+1}/{len(combos)}] رخساره: {rc} | نفت: {oil.name} | "
              f"هدف PVI={TARGET_PVI} | GPU={USE_GPU} | زمان سپری‌شدهٔ کل: "
              f"{(time.time()-t_all0)/60:.1f} دقیقه =====")
        # FIX: با MAX_WALL_SECONDS محدود، run_simulation ممکن است زودتر
        # (قبل از رسیدن به target_pvi) برگردد -- تا زمانی که چک‌پوینت
        # همچنان وجود دارد (یعنی واقعاً تمام نشده)، دوباره و دوباره
        # resume می‌کنیم.
        while True:
            df, geom, orig_geom, particles = run_simulation(
                rc, oil, weights=WEIGHTS, max_iter=MAX_ITER, seed=seed,
                out_dir=out_dir, run_tag=run_tag, snapshot_interval=SNAPSHOT_INTERVAL,
                target_pvi=TARGET_PVI, checkpoint_path=ckpt_path, max_wall_seconds=MAX_WALL_SECONDS,
                use_gpu=USE_GPU,
            )
            if not os.path.exists(ckpt_path):
                break  # واقعاً تمام شد (target_pvi رسید یا max_iter تمام شد)

        if len(df) > 0:
            all_results.append(df)
            alpha, beta, flag = fit_civan_damage_model(df)
            n_power, r2_power = fit_power_law_damage_model(df)
            alpha_conc, r2_conc = fit_concentration_exp_model(df)
            alpha_sat, K_inf_sat, r2_sat, sat_status = fit_concentration_saturating_model(df)
            param_rows.append({'Oil': oil_key, 'RockClass': rc,
                                'civan_alpha': alpha, 'civan_beta': beta, 'civan_status': flag,
                                'n_power_law': n_power, 'r2_power_law': r2_power,
                                'alpha_concentration': alpha_conc, 'r2_concentration': r2_conc,
                                'alpha_saturating': alpha_sat, 'K_inf_saturating': K_inf_sat,
                                'r2_saturating': r2_sat, 'saturating_status': sat_status})

    if all_results:
        df_all = pd.concat(all_results, ignore_index=True)
        df_all.to_csv(os.path.join(OUTPUT_ROOT, 'Formation_Damage_Results.csv'), index=False)
        param_df = pd.DataFrame(param_rows)
        param_df.to_csv(os.path.join(OUTPUT_ROOT, 'Damage_Model_Parameters.csv'), index=False)
        for oil_key in OIL_TYPES_ALL:
            save_rock_class_comparison(df_all, oil_key, OIL_LIBRARY[oil_key].name, ROCK_CLASSES_ALL, OUTPUT_ROOT)
        for rc in ROCK_CLASSES_ALL:
            save_oil_type_comparison_per_rock(df_all, rc, OIL_TYPES_ALL, OIL_LIBRARY, OUTPUT_ROOT)
        save_damage_parameter_summary(param_df, OUTPUT_ROOT)
        print(f"\n۹ ترکیب اصلی کامل شد در {(time.time()-t_all0)/60:.1f} دقیقه.")
    else:
        print("هیچ نتیجه‌ای تولید نشد.")

    # ---- ۳ مطالعهٔ Ensemble (یک رخساره ثابت، نفت سنگین، ۵ واقعیت) ----
    print(f"\n===== شروع ۳ مطالعهٔ Ensemble (زمان سپری‌شدهٔ کل: "
          f"{(time.time()-t_all0)/60:.1f} دقیقه) =====")
    for rc in ROCK_CLASSES_ALL:
        ens_ckpt_dir = os.path.join(OUTPUT_ROOT, f"ensemble_{rc}_ckpt")
        os.makedirs(ens_ckpt_dir, exist_ok=True)
        print(f"\n----- Ensemble: {rc} + heavy (۵ واقعیت) -----")
        ensemble_df, facies_ens_df = run_facies_ensemble_study(
            "heavy", [rc], N_REALIZATIONS, MAX_ITER,
            weights=WEIGHTS, out_dir=OUTPUT_ROOT, save_per_run_plots=False,
            target_pvi=TARGET_PVI, checkpoint_dir=ens_ckpt_dir, max_wall_seconds=MAX_WALL_SECONDS,
            use_gpu=USE_GPU)

    print(f"\n===== هر ۱۲ ترکیب کامل شد در {(time.time()-t_all0)/60:.1f} دقیقه کل. "
          f"خروجی‌ها در '{OUTPUT_ROOT}/' =====")

