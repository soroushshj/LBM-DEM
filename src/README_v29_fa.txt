LBM-DEM نسخهٔ v29 — کمپین نهایی ۱۶ حالته
=========================================

حالت‌ها: ۸ هندسه × ۲ نفت (سبک، سنگین) = ۱۶ اجرا، هرکدام تا PVI = 5
هندسه‌ها (geometry_library_v29.npz، تأییدشده و ثابت):
  stag_circle__phi24   stag_circle__phi40
  circular__phi24      circular__phi40
  elliptical__phi24    elliptical__phi40
  random_circular__phi24  random_circular__phi40

سناریوی فشار (LBM_DEPRESS، پیش‌فرض "1.0,0.05,300,0.5"):
  ۱) سیال با فشار AOP + 300 psi وارد می‌شود تا فضای منفذی یک بار کامل پر شود (PVI = 1). بالای AOP هیچ رسوبی تشکیل نمی‌شود.
  ۲) سپس فشار کل دامنه، یکنواخت در مکان، در طول 0.05 PVI به  P_bubble + 0.5 (P_AOP - P_bubble)  می‌رسد:
       نفت سبک 3500 psi (AOP 4400، حباب 2600) ، نفت سنگین 2400 psi (AOP 3000، حباب 1800)
  ۳) جریان تا PVI = 5 ادامه دارد.
  سیال ورودی هم پس از عبور فشار از AOP به همان اندازهٔ زمان (حداکثر T_up = 714 s) زیر AOP بوده و همان سینتیک
  مرتبهٔ اول (τp = 600 s) را دارد.

اجرا (یک فرمان، با ادامهٔ خودکار از نقطهٔ ذخیره):
  python run_campaign_v29.py 2          (عدد = تعداد اجرای هم‌زمان؛ روی یک GPU معمولاً 2 یا 3)
  یک حالت تنها:   python run_case_v29.py heavy stag_circle__phi40
  اگر برق رفت یا قطع شد: همان فرمان را دوباره بزنید؛ حالت‌های تمام‌شده رد می‌شوند و بقیه از آخرین checkpoint ادامه می‌یابند.

خروجی‌ها: outputs_v28_v29/<oil>__<geometry>/  (Results_*.csv، summary.json، تصاویر)
وضعیت کل: outputs_v28_v29/campaign_status.txt
ستون‌های جدید در Results: Pressure_psi, Inlet_f_pre, Births_above_AOP (باید همیشه 0 باشد), Births_below_AOP, Lab_time_s
