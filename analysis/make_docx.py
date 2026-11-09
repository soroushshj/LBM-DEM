import sys, csv
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
R=sys.argv[1]; OUT=sys.argv[2]
FONT="Vazirmatn"
d=Document()
for s in d.sections: s.left_margin=s.right_margin=Cm(2); s.top_margin=s.bottom_margin=Cm(2)
st=d.styles['Normal']; st.font.name=FONT; st.font.size=Pt(11)
st.element.rPr.rFonts.set(qn('w:cs'),FONT)
def rtl(p):
    pPr=p._p.get_or_add_pPr(); b=OxmlElement('w:bidi'); pPr.append(b); p.alignment=WD_ALIGN_PARAGRAPH.RIGHT
def P(t,bold=False,size=None,color=None):
    p=d.add_paragraph(); rtl(p); r=p.add_run(t); r.bold=bold
    r._r.get_or_add_rPr().append(OxmlElement('w:rtl'))
    r.font.name=FONT; r._r.rPr.rFonts.set(qn('w:cs'),FONT)
    if size: r.font.size=Pt(size)
    if color: r.font.color.rgb=RGBColor(*color)
    return p
def H(t): P(t,True,14,(0x14,0x30,0x5e))
def B(t): P("• "+t)
P("گزارش به‌روزرسانی ـ شبیه‌سازی LBM-DEM رسوب آسفالتین",True,18,(0x14,0x30,0x5e))
P("وضعیت در تاریخ ۲۰۲۶-۱۱-۰۹ (مدل v28 / v28.1) ـ فقط نتایج دیده‌شده و تأییدشده؛ هیچ نتیجه‌ای برای حالت‌های اجرانشده برون‌یابی نشده است.")
H("۱. نتایج پذیرفته‌شده")
rows=list(csv.DictReader(open(R+"/summary_accepted.csv")))
fa={"light":"سبک","medium":"متوسط","heavy":"سنگین"}
t=d.add_table(rows=1,cols=8); t.style='Table Grid'
for i,h in enumerate(["هندسه","رخساره","نفت","PVI","K/K0","FDI %","PPR %","وضعیت"]):
    t.rows[0].cells[i].text=h
for r in rows:
    c=t.add_row().cells
    vals=[r['geometry'],r['facies'],fa[r['oil']],r['PVI'],r['K_K0'],r['FDI_pct'],r['PPR_pct'],"معتبر" if r['status'].startswith('valid') else "جزئی (در حال اجرا)"]
    for i,v in enumerate(vals): c[i].text=v
d.add_paragraph()
H("۲. شکل‌ها")
for f,cap in [("figs/circ_medium_oils.png","بسته‌بندی دایروی، رخساره متوسط: سه نفت (K/K0، FDI، PPR)"),
              ("figs/ell_light_facies.png","ذرات بیضوی، نفت سبک: رخساره کم‌کیفیت و پرکیفیت تا PVI=2"),
              ("images/circ_light_medium_step650000.png","فضای منفذی نفت سبک، دایروی، گام ۶۵۰٬۰۰۰"),
              ("images/circ_medium_medium_step800000.png","فضای منفذی نفت متوسط، دایروی، گام ۸۰۰٬۰۰۰")]:
    d.add_picture(R+"/"+f,width=Cm(15.5)); d.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER; P(cap)
H("۳. تفسیر محتاطانه")
B("دایروی/متوسط: در PVI≈4.27 نفت سنگین 0.72، سبک 0.74 و متوسط 0.45 ← نفت متوسط بیشترین آسیب را می‌زند (مطابق هندسه مدرج). اما نفت سنگین با کسر خوراک 0.3 اجرا شده و بقیه 0.8 (با 0.8 سنگین NaN داد)، پس رتبه‌بندی بین نفت‌ها هنوز از نظر فیزیکی قطعی نیست.")
B("بیضوی/نفت سبک: هر دو رخساره به PVI=2 رسیدند (نه به انسداد): K/K0=0.890 (کم‌کیفیت) و 0.906 (پرکیفیت)؛ تفاوت کوچک و منحنی‌ها یکدیگر را قطع می‌کنند؛ در PVI=2 هنوز نتیجه‌گیری نمی‌شود.")
B("بیضوی/نفت متوسط: فقط اجراهای جزئی (کم‌کیفیت PVI 0.85، متوسط 0.21)؛ نتیجه نهایی ندارند.")
H("۴. هشدارها و موارد توضیح‌نداده")
B("نفت سبک دایروی: افت ۴٪ در K/K0 در PVI≈0.10 بدون هیچ سلول رسوب؛ علت شناسایی نشده.")
B("نفت متوسط دایروی: یک افزایش +0.012 در K/K0 نزدیک PVI 3.5؛ بررسی نشده.")
B("پارامترهای ترمودینامیکی کالیبره نیستند؛ داده آزمایشگاهی استفاده نشده و فقط ادبیات مرجع است.")
B("نتایج v28 و v28.1 مستقیماً قابل مقایسه نیستند (اتصال ضمنی ذره–سیال در v28.1).")
B("همگرایی نسبت به وزن بسته‌ها (W=5) آزمون نشده است.")
B("بیضوی روی CPU به‌دلیل هزینه (حدود ۲۸۳هزار گام به‌ازای هر PVI برای کم‌کیفیت و ۵۱۰هزار برای متوسط) فقط تا PVI 2 اجرا شد.")
H("۵. ناپایداری عددی در بسته‌بندی‌های تصادفی")
B("دایروی: ۹ اجرا، ۳ معتبر (رخساره متوسط)، ۶ واگرایی (همه کم‌کیفیت و پرکیفیت).")
B("بیضوی: ۵ شروع، ۲ معتبر + ۲ در حال اجرا، ۱ واگرایی (نفت سبک، رخساره متوسط، PVI 0.95).")
B("زاویه‌دار: ۱ شروع، ۱ واگرایی (PVI 0.30، کد قدیمی‌تر).")
B("هیچ نتیجه‌ای از اجراهای واگرا استفاده نشده است.")
B("مشاهده: یک مود سرعت متناوب در جهت x (شبیه 2dx) در ستون‌های ورودی رشد نمایی دارد. دو نوع شکست: (الف) K/K0 ابتدا از ۱ بالاتر می‌رود و بعد واگرا می‌شود؛ (ب) K/K0 به ۰٫۵–۰٫۶ می‌رسد و جریان از بین می‌رود.")
B("اتصال ضمنی v28.1 واگرایی را به تأخیر انداخت (گام ۴۴هزار → ۶۰هزار+) ولی حذف نکرد.")
B("علت ریشه‌ای هنوز مشخص نیست. فقط فرضیه: عملگر گردآوری سرعت (CIC) الحاقیِ پخش نیرو (CIC^T + هسته ۱-۲-۱) نیست. آزمون تشخیصی (v28.2 با گردآوری الحاقی، و اجرای بدون نیروی واکنش) هنوز انجام نشده است. اجراهای واگراشده پس از رفع باید دوباره اجرا شوند.")
H("۶. وضعیت ماتریس ۵۴ حالته")
B("stag_circle: سبک/کم‌کیفیت معتبر تا 20.7؛ متوسط/کم‌کیفیت معتبر 6.8؛ سنگین/کم‌کیفیت مسدود 13.3؛ متوسط/متوسط معتبر 8.9؛ سنگین/پرکیفیت مسدود 19.4؛ دو مورد توقف زودهنگام (PVI 3.9 و 3.6). بقیه اجرا نشده.")
B("stag_square، elongated_angular: اجرا نشده.")
B("بیشتر از حدود ۴۰ حالت هنوز اجرا نشده و برای آن‌ها هیچ عددی ارائه نمی‌شود؛ اجرای آن‌ها به GPU یا هفته‌ها CPU نیاز دارد.")
d.save(OUT)
