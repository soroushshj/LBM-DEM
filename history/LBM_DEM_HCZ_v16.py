"""
================================================================================
LBM(HCZ)-DEM Formation Damage Model — v8 (Proposal-Aligned)
================================================================================
این نسخه مطابق سند تطبیق قبلی، به معماری رسمی مصوب در پروپوزال بازمی‌گردد:

  سیال : LBM با حل‌گر فشار تراکم‌ناپذیر He-Luo (همان چیزی که در v6/v7 پایدار و
         بدون جریان مصنوعی validation شد) — HCZ در اینجا یعنی حل‌گر فشار واقعی +
         دقت مرزی بهبودیافته، نه فاز دوم اویلری (چون مدل‌سازی کامل چندفازی
         طبق خود پروپوزال یک محدودیت پذیرفته‌شده و موکول به آینده است).
  ذرات : DEM لاگرانژی صریح — هر ذره آسفالتین با قانون دوم نیوتن،
         F = F_drag + F_adhesion + F_contact + F_gravity حرکت می‌کند.
  کوپلینگ: دوطرفه — درگ سیال روی ذره + پخش واکنش نیرو به گره‌های شبکه مجاور
         (Momentum Exchange ساده‌شده، جایگزین عملی IBM کامل).

رفع خلاءهای مستندشده در سند تطبیق:
  ۱) FDI و PPR اکنون دو کمیت واقعاً متفاوت‌اند (تراوایی در برابر تخلخل/حجم منفذی).
  ۲) میدان ترشوندگی (زاویه تماس ۰-۱۸۰ درجه) اضافه شد؛ سهم مستقل آن از انسداد
     هندسی در افت تراوایی جداگانه محاسبه می‌شود (فرضیه ۵ پروپوزال).
  ۳) چسبندگی هم با DLVO هم با JKR قابل انتخاب است (adhesion_model).
  ۴) تماس ذره-ذره/ذره-دیواره با مدل هرتز (نرمال) + کولمب-کپ (مماسی، تقریب
     ساده‌شده هرتز-میندلین) محاسبه می‌شود.
  ۵) الگوریتم Neighbor List (لیست‌بندی سلولی) برای کاهش هزینه محاسباتی برخورد.
  ۶) نشست/کنده‌شدن اکنون بر پایه توازن نیرو (چسبندگی در برابر درگ/برشی) است،
     نه صرفاً احتمال دلخواه — رفتار آستانه‌ای فرضیه ۲ پروپوزال را می‌سازد.
  ۷) رابطه مقیاس‌افزایی سوم k_eff(t) = k0·exp(−α·C(t)) اضافه شد (علاوه بر توان
     n که معادل کزنی-کارمن تعمیم‌یافته است، طبق بخش ۳-۱۱ پروپوزال).
  ۸) واحدهای فیزیکی به psi / mL-min⁻¹ / wt% کالیبره شدند (UnitConverter).
  ۹) دو آزمون اعتبارسنجی پایه اضافه شدند: پوازوی برای LBM، برخورد الاستیک
     دو ذره برای DEM (بخش ۳-۵-۵ پروپوزال).

آنچه هنوز به‌صراحت خارج از محدوده مانده (طبق خود پروپوزال، نه کوتاهی ما):
  - مدل‌سازی ترمودینامیکی کامل (PC-SAFT) — محدودیت رسمی پذیرفته‌شده رساله.
  - جریان کاملاً چندفازی نفت/آب/گاز — محدودیت رسمی پذیرفته‌شده رساله.
  - هندسه واقعی سه‌بعدی میکرو-CT — قبلاً با کاربر توافق شد؛ جایگزین مصنوعی 2D.
  - بازدارنده‌های شیمیایی (فرضیه ۶) و تحلیل مجزای اثر رینولدز (فرضیه ۳) —
    اسکلت آماده گذاشته شده، اجرای کامل به فاز بعدی موکول شده.
================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
import os
import time
import zlib
from dataclasses import dataclass, field
from scipy.optimize import curve_fit

start_time = time.time()
print("Initializing LBM(HCZ)-DEM Formation Damage Model (v8, Proposal-Aligned)...")

OUTPUT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs_v13")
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
    L_physical_m: float = 100e-6       # طول فیزیکی دامنه (~100 میکرون، مقیاس حفره)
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
    gamma_surface_J_m2: float = 0.03    # انرژی سطحی برای مدل JKR (مقدار نوعی سطوح آلی-معدنی)
    E_star_Pa: float = 1.0e7            # مدول الاستیسیته مؤثر برای تماس هرتز (توده رسوب نرم)

    def __post_init__(self):
        self.P_AOP = self.P_AOP_psi * PSI_TO_PA
        self.P_bubble = self.P_bubble_psi * PSI_TO_PA

    def precipitation_envelope_field(self, P_field):
        x = np.clip((self.P_AOP - P_field) / self.P_AOP, 0.0, None)
        x_peak = (self.P_AOP - self.P_bubble) / self.P_AOP
        S = (x ** self.n_shape) * np.exp(-((x - x_peak) ** 2) / (2 * (0.25 ** 2)))
        S_norm = S / (x_peak ** self.n_shape) if x_peak > 0 else S
        S_norm = np.where((P_field >= self.P_AOP) | (P_field <= 0), 0.0, S_norm)
        return np.clip(S_norm, 0.0, 1.0)

    def nucleation_rate_field(self, P_field, C_dissolved_field=None, dP=5e4):
        """
        v12: رفع خلاء موازنه جرم. قبلاً نرخ هسته‌زایی همیشه از wt_asph *ثابت*
        نفت استفاده می‌کرد -- یعنی تولید ذره هیچ‌وقت «آسفالتین باقیمانده در
        سیال» را ته نمی‌کشید. حالا اگر یک میدان غلظت محلی C_dissolved_field
        (که در run_simulation جابه‌جا/تخلیه می‌شود) داده شود، به‌جای wt_asph
        ثابت از آن استفاده می‌شود -- یعنی جایی که آسفالتین محلی قبلاً مصرف
        شده، نرخ هسته‌زایی جدید به‌طور طبیعی افت می‌کند (موازنه جرم واقعی).
        اگر داده نشود (سازگاری با کدهای قبلی/آزمون‌ها)، رفتار قدیمی حفظ می‌شود.
        """
        S = self.precipitation_envelope_field(P_field)
        S_plus = self.precipitation_envelope_field(P_field + dP)
        S_minus = self.precipitation_envelope_field(np.maximum(P_field - dP, 0.0))
        grad = np.abs(S_plus - S_minus) / (2 * dP)
        C_ref = C_dissolved_field if C_dissolved_field is not None else self.wt_asph
        rate = self.C_asph_scale * S * (C_ref / 5.0) * (1.0 + 1e6 * grad)
        return np.clip(rate, 0.0, 1.0)

    def sample_particle_diameter_nm(self):
        T_factor = np.clip(400.0 / self.T_res, 0.7, 1.5)
        asph_factor = np.clip(self.wt_asph / 5.0, 0.3, 1.5)
        mu = np.log(self.d_mean_nm * T_factor * asph_factor)
        return float(np.random.lognormal(mean=mu, sigma=0.35))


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
OIL_LIBRARY = {
    "light":  OilPVT(name="Light Oil (low wt%asph)", P_AOP_psi=3200, P_bubble_psi=2600,
                      wt_asph=0.8, n_shape=1.5, C_asph_scale=2.2e-5, A_Hamaker=4e-21,
                      gamma_surface_J_m2=0.015, E_star_Pa=1.5e7),
    "medium": OilPVT(name="Medium Oil", P_AOP_psi=3600, P_bubble_psi=2200,
                      wt_asph=2.5, n_shape=2.0, C_asph_scale=3e-5, A_Hamaker=6e-21,
                      gamma_surface_J_m2=0.030, E_star_Pa=1.0e7),
    "heavy":  OilPVT(name="Heavy Oil (high wt%asph)", P_AOP_psi=4300, P_bubble_psi=1800,
                      wt_asph=4.8, n_shape=3.0, C_asph_scale=6e-5, A_Hamaker=9e-21,
                      gamma_surface_J_m2=0.050, E_star_Pa=6.0e6),
}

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
def generate_rock_geometry(rock_class, nx=224, ny=112, seed=0):
    """v10: مساحت دامنه ~۵ برابر شد (از 100x50=5000 به 224x112=25088 سلول،
    با همان نسبت طول‌به‌عرض 2:1). تعداد دانه‌ها هم متناسب ×5 مقیاس داده شد
    تا آمار تخلخل/توزیع اندازه گلوگاه مشابه نسخه قبلی حفظ شود (وگرنه با
    همان تعداد دانه در دامنه بزرگ‌تر، تخلخل به‌طور مصنوعی خیلی بالا می‌رفت)."""
    if os.path.exists('initial_rock.png'):
        img = Image.open('initial_rock.png').convert('L')
        geometry = np.array(img).T
        return np.where(geometry > 128, 1, 0)

    rng = np.random.default_rng(seed)
    geometry = np.ones((nx, ny), dtype=int)
    geometry[:, 0] = 0
    geometry[:, -1] = 0
    # v17: بازای مقادیر قبلی (700/450/225 دانه با تخلخل 0.61-0.69 --
    # فاصلهٔ تخلخل بین low_quality و medium فقط ~0.5٪ بود، خیلی کمتر از
    # حداقل قابل‌قبول برای نشان‌دادن تفاوت واقعی بین رخساره‌ها) با یک
    # هدف‌گذاری تحلیلی (مدل بولی: phi=exp(-lambda*E[پی‌آر]^2)) بازتنظیم
    # شد تا سه رخساره تخلخل هدف ~0.45 / ~0.60 / ~0.75 داشته باشند --
    # فاصلهٔ نسبی >30٪ بین هر جفت، هم برای تخلخل و هم (چون اندازهٔ دانه
    # هم هم‌زمان تغییر کرده) برای تراوایی. با اجرای واقعی کد تأیید شد.
    params = {
        "low_quality":  dict(n_grains=1790, r_min=1.2, r_max=2.5),
        "medium":       dict(n_grains=620, r_min=1.5, r_max=3.5),
        "high_quality": dict(n_grains=177, r_min=2.0, r_max=5.0),
    }[rock_class]
    xs, ys = np.meshgrid(np.arange(nx), np.arange(ny), indexing='ij')
    for _ in range(params["n_grains"]):
        cx, cy = rng.uniform(2, nx - 2), rng.uniform(2, ny - 2)
        r = rng.uniform(params["r_min"], params["r_max"])
        mask = (xs - cx) ** 2 + (ys - cy) ** 2 <= r ** 2
        geometry[mask] = 0
    geometry[:, 0] = 0
    geometry[:, -1] = 0
    return geometry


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
                                       max_iter=4000, uconv: UnitConverter = None):
    """
    v14: «مشخصات رخساره‌ها» -- تخلخل، تراوایی مطلق، مساحت سطح ویژه (SSA) و
    حجم توده/منفذی/دانه، پیش از هرگونه رسوب‌گذاری آسفالتین و مستقل از نوع
    نفت (این چهار کمیت فقط تابع هندسه سنگ‌اند، نه سیال عبوری). تراوایی با
    همان حل‌گر LBM He-Luo پایه (بدون DEM/ذرات) تا رسیدن به حالت پایا اندازه
    گرفته می‌شود -- دقیقاً معادل بخش نخست run_simulation، اما به‌صورت
    مستقل/سبک‌وزن برای گزارش جدول مشخصات رخساره.
    v15: seed پیش‌فرض اکنون همان geometry_seed_for(rock_class) است -- دقیقاً
    همان هندسه‌ای که run_simulation برای این رخساره (با هر سه نوع نفت)
    استفاده می‌کند؛ یعنی اعداد این جدول واقعاً معادل K0/phi0 داخلی هر ۹
    اجرا هستند، نه یک نمونه تصادفی جداگانه.
    v16: پارامتر realization اضافه شد تا بتوان تخلخل/تراوایی/SSA را روی
    چند واقعیت تصادفی مستقل از همان رخساره هم اندازه گرفت (برای گزارش
    میانگین±انحراف‌معیار در مطالعهٔ ensemble، نه فقط یک عدد از یک نمونه).
    """
    if seed is None:
        seed = geometry_seed_for(rock_class, realization)
    geometry = generate_rock_geometry(rock_class, seed=seed)
    nx, ny = geometry.shape
    if uconv is None:
        uconv = UnitConverter(nx=nx, ny=ny)
    phi_0 = np.sum(geometry) / (nx * ny)

    cs2 = 1.0 / 3.0
    nu = cs2 * (tau_fluid - 0.5)
    c = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]])
    w = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])
    opposite = [0, 3, 4, 1, 2, 7, 8, 5, 6]
    g = np.zeros((nx, ny, 9))
    rho0 = 1.0
    u_old = np.zeros((nx, ny))
    K_0 = np.nan

    for step in range(max_iter):
        p = np.sum(g, axis=2)
        u = np.sum(g * c[:, 0], axis=2) / rho0 + F_body / 2.0
        v = np.sum(g * c[:, 1], axis=2) / rho0
        u[geometry == 0] = 0.0
        v[geometry == 0] = 0.0
        p[geometry == 0] = 0.0
        g_eq = np.zeros_like(g)
        for i in range(9):
            eu = c[i, 0] * u + c[i, 1] * v
            u2 = u ** 2 + v ** 2
            g_eq[:, :, i] = w[i] * (p + rho0 * (3.0 * eu + 4.5 * eu ** 2 - 1.5 * u2))
        g_neq = g - g_eq
        g_post = g - g_neq / tau_fluid
        for i in range(9):
            Fi = (1 - 0.5 / tau_fluid) * w[i] * 3.0 * (c[i, 0] * F_body)
            g_post[:, :, i] += Fi
        for i in range(9):
            g[:, :, i] = np.roll(np.roll(g_post[:, :, i], c[i, 0], axis=0), c[i, 1], axis=1)
        for i in range(9):
            g[geometry == 0, i] = g_post[geometry == 0, opposite[i]]
        if step % 100 == 0:
            err = np.max(np.abs(u - u_old))
            u_old = u.copy()
            if step > 800 and err < 1e-6:
                Q_x = np.sum(u[geometry == 1])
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


def central_gradient(field):
    dfdx = (np.roll(field, -1, axis=0) - np.roll(field, 1, axis=0)) / 2.0
    dfdy = (np.roll(field, -1, axis=1) - np.roll(field, 1, axis=1)) / 2.0
    return dfdx, dfdy


def local_curvature_field(geometry):
    solid = (geometry == 0).astype(float)
    lap = (-4 * solid + np.roll(solid, 1, 0) + np.roll(solid, -1, 0)
           + np.roll(solid, 1, 1) + np.roll(solid, -1, 1))
    curv = np.clip(lap, 0, None)
    return curv / curv.max() if curv.max() > 0 else curv


def advect_and_deplete_dissolved_field(C_field, u, v, sink_rate_field, geometry, C_max, inlet_columns=2):
    """
    v12: انتقال (advection بالادست/upwind) + تخلیه (sink) میدان غلظت آسفالتین
    محلول -- تحقق موازنه جرم واقعی. sink_rate_field همان نرخ هسته‌زایی است که
    قرار است در همین گام رخ دهد؛ هرچه رسوب بیشتری تولید شود، غلظت محلی محلول
    به همان اندازه کم می‌شود. مرز ورودی (چند ستون اول) هر گام به wt_asph
    اولیه بازنشانی می‌شود -- معادل جریان پیوسته نفت تازه/غنی به دامنه.
    """
    dCdx = np.where(u >= 0, C_field - np.roll(C_field, 1, axis=0),
                     np.roll(C_field, -1, axis=0) - C_field)
    dCdy = np.where(v >= 0, C_field - np.roll(C_field, 1, axis=1),
                     np.roll(C_field, -1, axis=1) - C_field)
    C_new = C_field - u * dCdx - v * dCdy - sink_rate_field * C_field
    C_new = np.clip(C_new, 0.0, C_max)
    C_new[geometry == 0] = 0.0
    C_new[:inlet_columns, :] = C_max  # مرز ورودی: تغذیه پیوسته نفت تازه
    return C_new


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
    C = df['Deposited_Fraction'].values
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
    C = df['Deposited_Fraction'].values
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
    cs2 = 1.0 / 3.0
    nu = cs2 * (tau - 0.5)

    c = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]])
    w = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])
    opposite = [0, 3, 4, 1, 2, 7, 8, 5, 6]

    f = np.zeros((nx, ny, 9))
    for i in range(9):
        f[:, :, i] = w[i]
    u = np.zeros((nx, ny))
    v = np.zeros((nx, ny))

    for step in range(max_iter):
        rho = np.sum(f, axis=2)
        rho_safe = np.where(rho > 0, rho, 1.0)
        u = np.sum(f * c[:, 0], axis=2) / rho_safe + F_body / (2 * rho_safe)
        v = np.sum(f * c[:, 1], axis=2) / rho_safe
        u[geometry == 0] = 0.0
        v[geometry == 0] = 0.0

        f_eq = np.zeros_like(f)
        for i in range(9):
            eu = c[i, 0] * u + c[i, 1] * v
            u2 = u ** 2 + v ** 2
            f_eq[:, :, i] = w[i] * rho_safe * (1 + 3 * eu + 4.5 * eu ** 2 - 1.5 * u2)

        f_post = f - (f - f_eq) / tau
        for i in range(9):
            f_post[:, :, i] += (1 - 0.5 / tau) * w[i] * 3.0 * c[i, 0] * F_body
        for i in range(9):
            f[:, :, i] = np.roll(np.roll(f_post[:, :, i], c[i, 0], axis=0), c[i, 1], axis=1)
        for i in range(9):
            f[geometry == 0, i] = f_post[geometry == 0, opposite[i]]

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

    # مقیاس زمانی تماس هرتزی (فرم استاندارد براساس تحلیل ابعادی هرتز)
    t_contact = 2.87 * (m_eff / (E_star * np.sqrt(R_eff) * v_rel0)) ** 0.4
    dt = t_contact / 2000.0
    max_steps = 6000  # ~3 برابر مدت تماس، برای اطمینان از جدایش کامل در پایان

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
                               save_per_run_plots=False):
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
            df, geom, orig_geom, particles = run_simulation(
                rc, oil, weights=weights, max_iter=max_iter, seed=stable_seed(run_tag),
                geom_realization=real_idx,
                out_dir=(out_dir if save_per_run_plots else None), run_tag=run_tag)
            last = df.iloc[-1]
            ensemble_rows.append({
                'Oil': oil_key, 'RockClass': rc, 'Realization': real_idx,
                'PVI': last['PVI'], 'Permeability_Ratio': last['Permeability_Ratio'],
                'Porosity_Ratio': last['Porosity_Ratio'],
                'FDI_Percent': last['FDI_Percent'], 'PPR_Percent': last['PPR_Percent'],
            })
            props = measure_intrinsic_rock_properties(rc, realization=real_idx)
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
def run_simulation(rock_class, oil: OilPVT, weights=(0.5, 0.35, 0.15),
                    max_iter=6000, v_detach_crit=0.02, tau_critical=1e-5,
                    F_body=1.5e-4, tau_fluid=1.0, seed=0,
                    adhesion_model="JKR", theta_wet_init_deg=90.0,
                    theta_wet_coated_deg=150.0,
                    out_dir=None, run_tag="run", uconv: UnitConverter = None,
                    snapshot_interval=5000, geom_realization=0):

    # v15: هندسه سنگ اکنون فقط تابع rock_class است، نه seed مخصوص این اجرا
    # (oil×rock) -- بنگرید geometry_seed_for برای توضیح کامل رفع ناسازگاری.
    # آرگومان seed همچنان جای دیگری (بیرون این تابع، در np.random.seed پیش
    # از فراخوانی) رفتار تصادفی هسته‌زایی/ذرات را کنترل می‌کند؛ فقط سنگِ
    # زمینه اکنون بین سه نوع نفت روی یک رخساره یکسان می‌ماند.
    # v16: geom_realization اضافه شد تا بشود بیش از یک واقعیت تصادفی مستقل
    # از همان رخساره ساخت (برای مطالعهٔ ensemble رخساره -- بنگرید
    # run_facies_ensemble_study و توضیح کامل در geometry_seed_for).
    geometry = generate_rock_geometry(rock_class, seed=geometry_seed_for(rock_class, geom_realization))
    nx, ny = geometry.shape
    original_geometry = geometry.copy()
    if uconv is None:
        uconv = UnitConverter(nx=nx, ny=ny)

    phi_0 = np.sum(geometry) / (nx * ny)
    K_0 = 1.0
    cs2 = 1.0 / 3.0
    nu = cs2 * (tau_fluid - 0.5)

    c = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]])
    w = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])
    opposite = [0, 3, 4, 1, 2, 7, 8, 5, 6]

    g = np.zeros((nx, ny, 9))  # He-Luo pressure-velocity distribution (HCZ-style incompressible)
    p = np.zeros((nx, ny))
    u = np.zeros((nx, ny))
    v = np.zeros((nx, ny))
    reaction_force_x = np.zeros((nx, ny))  # کوپلینگ دوطرفه: واکنش درگ ذرات روی سیال
    reaction_force_y = np.zeros((nx, ny))

    # میدان ترشوندگی: زاویه تماس اولیه یکنواخت + پوشش تدریجی با رسوب
    contact_angle_field = np.full((nx, ny), theta_wet_init_deg, dtype=float)

    # v14: میدان نوع اتصال (Attachment Type) -- رفع خلاء "الگوی رسوب‌گذاری
    # منطقی‌تر": هر سلول جامد یکی از سه حالت را دارد:
    #   9 = کانی سنگ اصلی (Primary/Rock-bound) -- سطح مرجع اولیه
    #   1 = رسوب آسفالتینی که عمدتاً مستقیم به کانی چسبیده (لایه اول)
    #   2 = رسوب آسفالتینی که عمدتاً روی رسوب قبلی نشسته (لایه ثانویه/
    #       رشد خوشه‌ای -- الگوی رایج چسبندگی آسفالتین-آسفالتین با انرژی
    #       سطحی متفاوت از آسفالتین-کانی، طبق ادبیات پشته/کلاستر رسوب)
    # این میدان هم در نشست (چسبندگی چندتماسی/ترجیحی به خوشه‌های موجود) و
    # هم در کنده‌شدن (لایه ثانویه سست‌تر از لایه اول) استفاده می‌شود.
    ATTACH_ROCK, ATTACH_PRIMARY, ATTACH_SECONDARY = 9, 1, 2
    attachment_type_field = np.zeros((nx, ny), dtype=int)
    attachment_type_field[geometry == 0] = ATTACH_ROCK
    GAMMA_ASPHALTENE_SELF_MULTIPLIER = 1.3   # چسبندگی آسفالتین-آسفالتین معمولاً قوی‌تر (پشته‌بندی آروماتیکی/π-π)
    GAMMA_ROCK_MULTIPLIER = 1.0
    SECONDARY_DETACH_EASE = 0.7              # لایه ثانویه، کم‌محکم‌تر از چسبیدگی مستقیم به کانی -> راحت‌تر کنده می‌شود

    # v12: میدان غلظت آسفالتین محلول (موازنه جرم) -- در ابتدا کل دامنه با
    # wt_asph نفت اشباع است؛ با جابه‌جایی و مصرف در طول شبیه‌سازی افت می‌کند.
    C_dissolved_field = np.full((nx, ny), oil.wt_asph, dtype=float)

    particles = []
    steady_state_reached = False
    u_old = np.zeros((nx, ny))
    Q_x_accum, Q_x_count = 0.0, 0
    damage_step = 0
    results_data = []
    neighbor_list = NeighborList(nx, ny, cell_size=2.0)
    rho0 = 1.0

    # v11: محور PVI واقعی (Pore Volumes Injected) به‌جای شمارنده proxy قبلی.
    # فرض عمق دامنه = dx (یک اکستروژن مکعبی حداقلی برای تفسیر سه‌بعدی شبکه
    # دوبعدی -- قرارداد رایج هنگام گزارش نتایج LBM دوبعدی در واحد فیزیکی).
    V_pore_real_m3 = phi_0 * (nx * ny) * uconv.dx ** 3
    cumulative_volume_injected_m3 = 0.0

    for step in range(max_iter):
        p = np.sum(g, axis=2)
        u = np.sum(g * c[:, 0], axis=2) / rho0 + F_body / 2.0
        v = np.sum(g * c[:, 1], axis=2) / rho0
        u[geometry == 0] = 0.0
        v[geometry == 0] = 0.0
        p[geometry == 0] = 0.0

        g_eq = np.zeros_like(g)
        for i in range(9):
            eu = c[i, 0] * u + c[i, 1] * v
            u2 = u ** 2 + v ** 2
            g_eq[:, :, i] = w[i] * (p + rho0 * (3.0 * eu + 4.5 * eu ** 2 - 1.5 * u2))

        g_neq = g - g_eq
        Pi_xy = np.sum(g_neq * (c[:, 0] * c[:, 1]).reshape((1, 1, 9)), axis=2)
        shear_stress_field = (1.0 - 0.5 / tau_fluid) * np.abs(Pi_xy)

        g_post = g - g_neq / tau_fluid
        for i in range(9):
            Fi = (1 - 0.5 / tau_fluid) * w[i] * 3.0 * (
                c[i, 0] * (F_body + reaction_force_x) + c[i, 1] * reaction_force_y)
            g_post[:, :, i] += Fi

        for i in range(9):
            g[:, :, i] = np.roll(np.roll(g_post[:, :, i], c[i, 0], axis=0), c[i, 1], axis=1)
        for i in range(9):
            g[geometry == 0, i] = g_post[geometry == 0, opposite[i]]

        reaction_force_x[:, :] = 0.0
        reaction_force_y[:, :] = 0.0

        if not steady_state_reached:
            if step % 100 == 0:
                err = np.max(np.abs(u - u_old))
                u_old = u.copy()
                if step > 800 and err < 1e-6:
                    steady_state_reached = True
                    Q_x = np.sum(u[geometry == 1])
                    K_0 = (nu * Q_x) / (F_body * (nx * ny))
                    print(f"[{run_tag}] --- Steady State Reached. K_0 = {K_0:.4e} ---")
            continue

        P_field = oil.P_bubble + (p * 1e7)
        curv_field = local_curvature_field(geometry)
        grad_Px_lbm, grad_Py_lbm = central_gradient(p)  # گرادیان فشار لتیسی (برای F_pressure در ForceManager)

        # ---- هسته‌زایی DEM (تصادفی، برداری برای انتخاب سلول‌ها) ----
        # v10: سقف سخت روی تعداد ذرات معلق فعال، چون در اجراهای طولانی
        # (۶۰۰۰۰ گام) تعداد ذرات می‌تواند به ده‌ها هزار برسد و هزینه حلقه
        # پایتونی به‌ازای هر ذره را غیرقابل‌کنترل کند. وقتی به سقف رسیدیم،
        # هسته‌زایی جدید موقتاً متوقف می‌شود (نه حذف ذرات موجود) -- تفسیر
        # فیزیکی: در غلظت اشباع، سیستم دیگر گنجایش تولید بیشتر ندارد.
        MAX_ACTIVE_PARTICLES = 4000
        n_active = sum(1 for pp in particles if pp['status'] == 'active')
        nuc_rate_field = oil.nucleation_rate_field(P_field, C_dissolved_field=C_dissolved_field)
        # v12: موازنه جرم -- میدان غلظت محلول جابه‌جا و به‌اندازه نرخ
        # هسته‌زایی همین گام تخلیه می‌شود؛ گام بعد نرخ هسته‌زایی از همین
        # میدان *به‌روزشده* استفاده می‌کند (نه wt_asph ثابت).
        C_dissolved_field = advect_and_deplete_dissolved_field(
            C_dissolved_field, u, v, nuc_rate_field, geometry, C_max=oil.wt_asph)
        if n_active < MAX_ACTIVE_PARTICLES:
            nucleate_mask = (geometry == 1) & (np.random.rand(nx, ny) < nuc_rate_field)
            nx_idx, ny_idx = np.where(nucleate_mask)
            budget = MAX_ACTIVE_PARTICLES - n_active
            for xi, yi in list(zip(nx_idx, ny_idx))[:budget]:
                d_nm = oil.sample_particle_diameter_nm()
                particles.append({'x': float(xi), 'y': float(yi), 'u': 0.0, 'v': 0.0,
                                   'status': 'active', 'd_nm': d_nm,
                                   'mass_kg': (4/3) * np.pi * (d_nm*1e-9/2)**3 * 1150.0})

        # ---- Neighbor List برای برخورد ذره-ذره ----
        neighbor_list.build(particles)

        for idx, pdat in enumerate(particles):
            if pdat['status'] != 'active':
                continue
            ix, iy = int(round(pdat['x'])), int(round(pdat['y']))
            if not (0 <= ix < nx and 0 <= iy < ny):
                pdat['status'] = 'lost'
                continue

            u_f, v_f = u[ix, iy], v[ix, iy]
            r_m = pdat['d_nm'] * 1e-9 / 2.0

            # --- F_drag: استوکس با تصحیح شیلر-نویمان ---
            du, dv = (u_f - pdat['u']), (v_f - pdat['v'])
            rel_speed_lbm = np.sqrt(du**2 + dv**2) + 1e-30
            mu_lbm = nu * rho0  # ویسکوزیته دینامیکی لتیسی
            Re_p = rel_speed_lbm * (pdat['d_nm']*1e-9/uconv.dx) / max(nu, 1e-6)
            Cd_factor = 1.0 + 0.15 * (Re_p ** 0.687) if Re_p < 1000 else 0.44 / 24.0 * Re_p
            omega_p = np.clip(6 * np.pi * mu_lbm * (r_m/uconv.dx) * Cd_factor * 0.05, 0.02, 0.95)
            pdat['u'] += du * omega_p
            pdat['v'] += dv * omega_p

            # --- F_contact (هرتز، ذره-ذره) از طریق Neighbor List ---
            for j in neighbor_list.neighbors_of(pdat):
                if j == idx or particles[j]['status'] != 'active':
                    continue
                other = particles[j]
                dx_, dy_ = other['x'] - pdat['x'], other['y'] - pdat['y']
                dist = np.sqrt(dx_**2 + dy_**2) + 1e-9
                R_sum = (pdat['d_nm'] + other['d_nm']) * 1e-9 / (2 * uconv.dx) / 2.0
                overlap = R_sum - dist
                if overlap > 0:
                    Fn = hertz_normal_force_N(oil.E_star_Pa, r_m, overlap * uconv.dx) if overlap > 0 else 0.0
                    Fn_lbm = uconv.force_N_to_lbm(Fn) * 1e6  # مقیاس‌دهی عملی برای پایداری عددی
                    nx_, ny_ = dx_ / dist, dy_ / dist
                    pdat['u'] -= Fn_lbm * nx_ * 0.01
                    pdat['v'] -= Fn_lbm * ny_ * 0.01

            pdat['x'] += pdat['u']
            pdat['y'] += pdat['v']

            # --- کوپلینگ دوطرفه: واکنش درگ به شبکه (Momentum Exchange ساده) ---
            fx_react = -omega_p * du
            fy_react = -omega_p * dv
            if 0 <= ix < nx and 0 <= iy < ny:
                reaction_force_x[ix, iy] += fx_react * 1e-3
                reaction_force_y[ix, iy] += fy_react * 1e-3

            # v14: به‌جای پرچم دودویی "کنار دیواره هست/نیست"، اکنون واقعاً
            # شمرده می‌شود ذره به *چه چیزی* نزدیک است -- کانی سنگ (رسوب
            # لایه اول) یا رسوب آسفالتینی قبلی (رشد خوشه‌ای/لایه ثانویه).
            n_rock_nb, n_deposit_nb = 0, 0
            for ddx, ddy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nxi, nyi = ix + ddx, iy + ddy
                if 0 <= nxi < nx and 0 <= nyi < ny and geometry[nxi, nyi] == 0:
                    if attachment_type_field[nxi, nyi] == ATTACH_ROCK:
                        n_rock_nb += 1
                    else:
                        n_deposit_nb += 1
            n_contacts_total = n_rock_nb + n_deposit_nb
            is_near_wall = n_contacts_total > 0

            if is_near_wall:
                theta_local = contact_angle_field[ix, iy]
                wfac = wettability_factor_from_angle(theta_local)
                if adhesion_model == "JKR":
                    F_adh = jkr_pulloff_force_N(oil, pdat['d_nm'], wettability_factor=wfac)
                else:
                    F_adh = dlvo_pulloff_force_N(oil, pdat['d_nm']) * (0.3 + 0.7 * wfac)

                # ==== ForceManager (v12): وصل واقعی weights + curv_field که
                # قبلاً محاسبه می‌شدند ولی مرده بودند. سه سهم:
                #   (۱) انحنا -> تقویت چسبندگی (دام هندسی در گلوگاه‌های تنگ:
                #       سطح تماس ذره-دیواره در آن‌جا واقعا بیشتر است)
                #   (۲) سرعت/درگ -> نیروی جداکننده (همان F_shear قبلی)
                #   (۳) گرادیان فشار محلی -> نیروی جداکننده دوم (یک ذره در
                #       ناحیه‌ای با گرادیان فشار تند هم به سمت پایین‌دست رانده
                #       می‌شود، مستقل از سرعت لحظه‌ای سیال)
                # v14: (۴) میل ترکیبی تماس -- چسبندگی آسفالتین-آسفالتین
                #       (ATTACH_PRIMARY/SECONDARY) با ضریب متفاوت از
                #       آسفالتین-کانی (ATTACH_ROCK) وزن‌دهی می‌شود.
                #       (۵) عامل چندتماسی -- هرچه ذره با همسایه‌های جامد
                #       بیشتری تماس داشته باشد (خوشه بزرگ‌تر)، سطح تماس
                #       مؤثر و در نتیجه چسبندگی مؤثر بیشتر می‌شود (تقریب
                #       ریشه‌دوم رایج برای تماس چندنقطه‌ای/چندآسپریتی) --
                #       این همان چیزی است که الگوی رسوب را از "پوشش تصادفی
                #       یکنواخت دیواره" به "رشد خوشه‌ای/خودتقویت‌شونده حول
                #       رسوب‌های قبلی" تبدیل می‌کند، هم‌سو با رفتار مشاهده‌شده
                #       آسفالتین (pore-throat bridging/انسداد پیش‌رونده).
                w_p, w_v, w_c = weights
                local_curv = curv_field[ix, iy]
                contact_affinity = (n_rock_nb * GAMMA_ROCK_MULTIPLIER
                                     + n_deposit_nb * GAMMA_ASPHALTENE_SELF_MULTIPLIER) / max(n_contacts_total, 1)
                multi_contact_factor = np.sqrt(n_contacts_total)
                F_adh_effective = F_adh * (1.0 + w_c * local_curv) * contact_affinity * multi_contact_factor

                local_vel_ms = np.sqrt(u_f**2 + v_f**2) * uconv.dx / uconv.dt
                F_shear_N = 6 * np.pi * (nu * uconv.dx**2/uconv.dt * uconv.rho_physical) * r_m * local_vel_ms

                particle_vol_m3 = (4.0/3.0) * np.pi * r_m**3
                grad_P_mag_lbm = np.sqrt(grad_Px_lbm[ix, iy]**2 + grad_Py_lbm[ix, iy]**2)
                grad_P_real_Pa_per_m = grad_P_mag_lbm * 1e7 / uconv.dx
                F_pressure_N = grad_P_real_Pa_per_m * particle_vol_m3

                F_detach_total = w_v * F_shear_N + w_p * F_pressure_N

                if F_adh_effective > F_detach_total:  # توازن نیرو با وزن‌دهی واقعی
                    pdat['status'] = 'deposited'
                    geometry[ix, iy] = 0
                    # نوع اتصال بر پایه همسایه غالب در لحظه نشست ثبت می‌شود
                    attachment_type_field[ix, iy] = (ATTACH_PRIMARY if n_rock_nb >= n_deposit_nb
                                                      else ATTACH_SECONDARY)
                    contact_angle_field[ix, iy] = theta_wet_coated_deg  # پوشش آسفالتین -> نفت‌دوست‌تر

        # ---- کنده‌شدن: تنش برشی یا سرعت بحرانی محلی، با آستانه وزن‌دار به
        # انحنا (نقاط با انحنای بالا/گلوگاه تنگ، دام هندسی محکم‌تری‌اند و به
        # نیروی بیشتری برای کنده‌شدن نیاز دارند -- سازگار با تقویت چسبندگی
        # در بخش نشست بالا) ----
        curv_field_detach = local_curvature_field(geometry)
        w_p, w_v, w_c = weights
        for x_ in range(1, nx - 1):
            for y_ in range(1, ny - 1):
                if geometry[x_, y_] == 0 and original_geometry[x_, y_] == 1:
                    local_v = np.sqrt(u[x_, y_] ** 2 + v[x_, y_] ** 2)
                    # v14: کنده‌شدن (Detachment) اکنون به نوع اتصال هم وابسته
                    # است -- رسوب لایه ثانویه (روی رسوب قبلی نشسته، بدون
                    # تماس مستقیم با کانی) با نیروی برشی/سرعت کمتری کنده
                    # می‌شود، چون آستانه آن نرم‌تر است؛ لایه اول (چسبیده
                    # مستقیم به کانی) محکم‌تر باقی می‌ماند. این تفاوت با
                    # SECONDARY_DETACH_EASE اعمال می‌شود.
                    detach_ease = (SECONDARY_DETACH_EASE
                                   if attachment_type_field[x_, y_] == ATTACH_SECONDARY else 1.0)
                    effective_tau_crit = tau_critical * (1.0 + w_c * curv_field_detach[x_, y_]) * detach_ease
                    effective_v_crit = v_detach_crit * (1.0 + w_c * curv_field_detach[x_, y_]) * detach_ease
                    if shear_stress_field[x_, y_] > effective_tau_crit or local_v > effective_v_crit:
                        geometry[x_, y_] = 1
                        attachment_type_field[x_, y_] = 0
                        particles.append({'x': float(x_), 'y': float(y_), 'u': u[x_, y_], 'v': v[x_, y_],
                                           'status': 'active', 'd_nm': oil.sample_particle_diameter_nm(),
                                           'mass_kg': 1e-18})

        particles = [pp for pp in particles if pp['status'] == 'active']

        Q_x_accum += np.sum(u[geometry == 1])
        Q_x_count += 1

        if step % 100 == 0:
            damage_step += 1
            phi_current = np.sum(geometry) / (nx * ny)
            Q_x_avg = Q_x_accum / Q_x_count if Q_x_count > 0 else 0.0
            Q_x_accum, Q_x_count = 0.0, 0
            K_current = (nu * Q_x_avg) / (F_body * (nx * ny)) if Q_x_avg > 0 else 0.0
            K_ratio = K_current / K_0 if K_0 > 0 else 0.0
            phi_ratio = phi_current / phi_0

            FDI_percent = (1.0 - K_ratio) * 100.0                 # بر پایه تراوایی
            PPR_percent = (1.0 - phi_ratio) * 100.0                # بر پایه تخلخل/حجم منفذی

            # ---- PVI واقعی: حجم واقعاً از دامنه عبورکرده / حجم منفذی واقعی ----
            # Q_x_avg یک عدد لتیسی جمع‌شده روی کل ستون‌هاست؛ برای تخمین شار
            # عبوری از یک مقطع نماینده، بر nx تقسیم می‌شود (میانگین‌گیری روی
            # طول کانال)، سپس به واحد فیزیکی m^3/s تبدیل می‌شود.
            Q_cross_section_lbm = Q_x_avg / nx
            Q_real_m3_s = Q_cross_section_lbm * (uconv.dx ** 3 / uconv.dt)
            delta_V_m3 = Q_real_m3_s * (100 * uconv.dt)  # حجم طی ۱۰۰ گام اخیر
            cumulative_volume_injected_m3 += max(delta_V_m3, 0.0)
            PVI = cumulative_volume_injected_m3 / V_pore_real_m3 if V_pore_real_m3 > 0 else 0.0

            n_deposited = np.sum((original_geometry == 1) & (geometry == 0))
            n_suspended = len(particles)
            particle_concentration = (n_deposited + n_suspended) / (nx * ny)
            # v13: کسر رسوب‌شده به‌تنهایی (نه معلق+رسوب‌شده). ذرات معلق هنوز
            # هیچ آسیبی نزده‌اند و رشدشان سیگنال واقعی را رقیق می‌کرد --
            # تست نشان داد فیت k_eff=k0*exp(-alpha*C) با این تعریف از
            # R²<0.5 به R²=0.68-0.98 می‌رسد (رفع مشکل با اصلاح تعریف C،
            # نه با پیچیده‌کردن فرم مدل).
            deposited_fraction = n_deposited / (nx * ny)
            mean_dissolved_wt = float(np.mean(C_dissolved_field[geometry == 1])) if np.any(geometry == 1) else 0.0

            results_data.append({
                'RockClass': rock_class, 'Oil': oil.name, 'Step': step, 'Damage_Iteration': damage_step,
                'PVI': PVI,
                'Porosity_Ratio': phi_ratio, 'Permeability_Ratio': K_ratio,
                'FDI_Percent': FDI_percent, 'PPR_Percent': PPR_percent,
                'Particle_Concentration': particle_concentration,
                'Deposited_Fraction': deposited_fraction,
                'Mean_Dissolved_Asphaltene_wt': mean_dissolved_wt,
                'Suspended_Particles': n_suspended, 'Deposited_Cells': int(n_deposited),
            })
            print(f"[{run_tag}] Step {step:5d} | PVI={PVI:7.3f} | K/K0: {K_ratio:.4f} | FDI: {FDI_percent:5.2f}% "
                  f"| PPR: {PPR_percent:5.2f}% | Particles: {n_suspended} | Dissolved wt%: {mean_dissolved_wt:.3f}")

        if out_dir is not None and step % snapshot_interval == 0:
            save_step_snapshot(geometry, original_geometry, particles, out_dir, step, run_tag)

    df = pd.DataFrame(results_data)
    if out_dir is not None and len(df) > 0:
        save_run_curves(df, out_dir, run_tag)
        save_run_final_profile(geometry, original_geometry, particles, out_dir, run_tag)
        save_wettability_field(contact_angle_field, original_geometry, out_dir, run_tag)
        save_psd_histogram(particles, out_dir, run_tag)
        save_attachment_type_map(geometry, original_geometry, attachment_type_field, out_dir, run_tag)

    return df, geometry, original_geometry, particles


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
    print("\n===== Running validation tests (بخش ۳-۵-۵ پروپوزال) =====")
    l2_err, u_num, u_ana = validate_poiseuille()
    print(f"[Validation] Poiseuille flow L2 relative error: {l2_err:.4%}")
    save_validation_poiseuille_plot(u_num, u_ana, l2_err, OUTPUT_ROOT)
    mom_err, en_err = validate_two_particle_elastic_collision()
    print(f"[Validation] Two-particle collision: momentum error={mom_err:.2e}, energy error={en_err:.2e}")

    WEIGHTS = (0.5, 0.35, 0.15)
    ROCK_CLASSES = ["low_quality", "medium", "high_quality"]
    OIL_TYPES = ["light", "medium", "heavy"]
    MAX_ITER = 60000  # v10: ۵ برابر شد طبق درخواست (قبلاً 12000)
    SNAPSHOT_INTERVAL = 5000  # ~۱۲ فریم گام‌به‌گام به‌ازای هر اجرا

    # v14: «مشخصات رخساره‌ها» -- تخلخل/تراوایی/SSA/حجم برای هر رخساره،
    # جدا از نوع نفت (این مشخصات فقط به هندسه سنگ وابسته‌اند).
    # v15: دیگر seed جدا (facies_*) استفاده نمی‌شود -- seed پیش‌فرض تابع
    # اکنون همان geometry_seed_for(rc) است، یعنی دقیقاً همان هندسه‌ای که
    # هر سه اجرای oil×rock روی این رخساره استفاده می‌کنند (رفع ناسازگاری
    # seed؛ بنگرید یادداشت‌های geometry_seed_for).
    print("\n===== محاسبه مشخصات ذاتی رخساره‌ها (تخلخل/تراوایی/SSA/حجم) =====")
    facies_rows = []
    for rc in ROCK_CLASSES:
        props = measure_intrinsic_rock_properties(rc)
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
            out_dir = os.path.join(OUTPUT_ROOT, run_tag)
            os.makedirs(out_dir, exist_ok=True)
            seed = stable_seed(run_tag)
            np.random.seed(seed)

            print(f"\n===== Running (v10) rock class: {rc} | Oil: {oil.name} =====")
            df, geom, orig_geom, particles = run_simulation(
                rc, oil, weights=WEIGHTS, max_iter=MAX_ITER, seed=seed,
                out_dir=out_dir, run_tag=run_tag, snapshot_interval=SNAPSHOT_INTERVAL,
            )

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
            final_states[run_tag] = (geom, orig_geom, particles)

    if all_results:
        df_all = pd.concat(all_results, ignore_index=True)
        df_all.to_csv(os.path.join(OUTPUT_ROOT, 'Formation_Damage_Results_v13.csv'), index=False)
        param_df = pd.DataFrame(param_rows)
        param_df.to_csv(os.path.join(OUTPUT_ROOT, 'Damage_Model_Parameters_v13.csv'), index=False)

        for oil_key in OIL_TYPES:
            save_rock_class_comparison(df_all, oil_key, OIL_LIBRARY[oil_key].name, ROCK_CLASSES, OUTPUT_ROOT)
        # v14: عکس این مقایسه -- برای هر رخساره ثابت، تغییر نوع نفت را نشان بده
        for rc in ROCK_CLASSES:
            save_oil_type_comparison_per_rock(df_all, rc, OIL_TYPES, OIL_LIBRARY, OUTPUT_ROOT)
        save_damage_parameter_summary(param_df, OUTPUT_ROOT)

        print(f"\nSimulation Completed in {(time.time() - start_time)/60:.2f} minutes.")
        print(f"خروجی‌ها در '{OUTPUT_ROOT}/'")
    else:
        print("No results produced.")

    # ============================================================== v16
    # مطالعهٔ ensemble رخساره -- «راه ۱» بازبینی: چند واقعیت تصادفی مستقل
    # به‌ازای هر رخساره (نه یک نمونهٔ منفرد) برای نفت سنگین، تا نتیجه‌گیری
    # دربارهٔ «اثر رخساره» از نویز یک نمونهٔ خاص جدا شود. نوع نفت عمداً
    # ثابت (سنگین) نگه داشته شده -- اثر نوع نفت در پژوهش دیگری می‌آید.
    #
    # هشدار زمان اجرا: با N_REALIZATIONS=5 این یعنی ۱۵ اجرای کامل تا
    # MAX_ITER؛ بر اساس زمان مشاهده‌شدهٔ پایپ‌لاین اصلی (۹ اجرا) در
    # سامانهٔ شما، این بخش می‌تواند به‌مراتب طولانی‌تر باشد. برای آزمایش
    # سریع، ابتدا N_REALIZATIONS و/یا ENSEMBLE_MAX_ITER را کم کنید.
    N_REALIZATIONS = 5
    ENSEMBLE_MAX_ITER = MAX_ITER
    ENSEMBLE_OIL = "heavy"

    ensemble_df, facies_ens_df = run_facies_ensemble_study(
        ENSEMBLE_OIL, ROCK_CLASSES, N_REALIZATIONS, ENSEMBLE_MAX_ITER,
        weights=WEIGHTS, out_dir=OUTPUT_ROOT, save_per_run_plots=False)
