# Persian News Classifier | دسته‌بندی اخبار فارسی

این پروژه از متن خبر، یکی از هشت دستهٔ **اجتماعی، اقتصادی، بین‌الملل، سیاسی، علمی فناوری، فرهنگی هنری، ورزشی و پزشکی** را پیش‌بینی می‌کند. نوت‌بوک [analysis.ipynb](analysis.ipynb) تحلیل داده، پیش‌پردازش، آموزش و مقایسهٔ سه مدل را یک‌جا اجرا می‌کند. مدل منتخب در اجرای ثبت‌شده، **TF‑IDF + Logistic Regression**، روی مجموعهٔ آزمون به **دقت ۸۸٫۰۸٪** و **Macro‑F1 برابر ۰٫۸۸۲۷** رسید.

## نصب و راه‌اندازی

از **Python 3.11** استفاده کنید. نسخهٔ PyTorch در requirements برای Windows (x86‑64)، Linux (x86‑64 و ARM64) و macOS (Apple Silicon) بستهٔ آماده دارد. دستورها را در پوشهٔ اصلی مخزن اجرا کنید.

```bash
git clone https://github.com/farzadhashemi1/persian-news-classifier.git
cd persian-news-classifier
```

**Linux و macOS**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

برای اجرای CPU در Windows و Linux، می‌توانید ابتدا نسخهٔ CPU پایتورچ را نصب کنید تا بسته‌های CUDA دانلود نشوند.

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
```

وابستگی‌های [requirements.txt](requirements.txt) را در همان محیط نصب کنید. نوت‌بوک در صورت دسترسی به CUDA از GPU استفاده می‌کند و در بقیهٔ حالت‌ها روی CPU اجرا می‌شود.

```bash
python -m pip install -r requirements.txt
```

## آماده‌سازی داده

1. آرشیو **Persian News** را دانلود و استخراج کنید. فایل‌های `train.csv`، `dev.csv` و `test.csv` را مستقیماً در پوشهٔ `data/` بگذارید. [صفحهٔ رسمی دیتاست Hooshvare Lab](https://hooshvare.github.io/docs/datasets/tc#persian-news) · [دانلود آرشیو](https://drive.google.com/file/d/1B6xotfXCcW9xS1mYSBQos7OCg0ratzKC/view)
2. برای مسیر LSTM، فایل **GloVe فارسی ۵۰بعدی** را دانلود کنید و با نام `glove-vectors-farsi-dedup.txt` در همان پوشه بگذارید. حجم فایل حدود ۶۹۳ مگابایت است. [دانلود GloVe از Hugging Face](https://huggingface.co/taesiri/PersianWordVecs/resolve/5fda8ac88e0bf280cd243ba11e8713f71aa0c5cb/glove-vectors-farsi-dedup.txt)

| فایل | کاربرد | ستون‌های موردنیاز |
| --- | --- | --- |
| `data/train.csv` | آموزش مدل‌ها و ساخت واژگان | `Unnamed: 0`، `content`، `label` |
| `data/dev.csv` | مقایسهٔ مدل‌ها و انتخاب بهترین دورهٔ آموزش LSTM | `content`، `label` |
| `data/test.csv` | ارزیابی نهایی مدل منتخب | `content`، `label` |

فایل‌های ورودی با وجود پسوند `.csv` با **Tab** جدا شده‌اند و متن آن‌ها UTF‑8 است. سلول آغازین تحلیل، ستون `Unnamed: 0` را از فایل آموزش حذف می‌کند. ستون `label_id` در فایل‌های اصلی وجود دارد و مدل‌ها از `label` استفاده می‌کنند. پوشهٔ `data/` در Git نادیده گرفته می‌شود.

## اجرای نوت‌بوک

```bash
python -m notebook analysis.ipynb
```

در Jupyter کرنل **Python 3** مربوط به محیط `.venv` را انتخاب کنید و **Run All** را بزنید. برای اجرای مدل‌های کلاسیک بدون دانلود GloVe، از ابتدای نوت‌بوک تا سلول ذخیره‌سازی مدل و قبل از تیتر `using GloVe & NN (lstm)` پیش بروید. این مسیر نتایج اعتبارسنجی دو مدل کلاسیک و فایل مدل Logistic Regression را تولید می‌کند. ارزیابی نهایی و تابع پیش‌بینی پایین نوت‌بوک به متغیرهای مسیر اجرای کامل وابسته‌اند.

## روند پردازش و آموزش

1. **تحلیل داده** — توزیع کلاس‌ها، متن‌های خالی و تکراری، طول خبرها و عبارت‌هایی در ابتدای متن بررسی می‌شوند که ممکن است دستهٔ خبر را لو بدهند.
2. **پاک‌سازی متن** — الگوهای مشخصی از پیشوند «به گزارش … باشگاه خبرنگاران» حذف می‌شوند. شکل حروف عربیِ منتخب، ارقام فارسی و عربی و فاصله‌ها یکدست می‌شود.
3. **مدل‌های کلاسیک** — بردارساز `TfidfVectorizer(min_df=2)` فقط روی مجموعهٔ آموزش برازش می‌شود. `MultinomialNB` و `LogisticRegression(max_iter=1000)` با همین ویژگی‌ها آموزش می‌بینند.
4. **مدل LSTM** — مدل از GloVe با بردارهای قابل‌آموزش ۵۰بعدی، واژه‌نامهٔ حداکثر ۲۰٬۰۰۰ شناسه و توالی‌های حداکثر ۳۸۴ توکنی استفاده می‌کند. آموزش سه دوره دارد و بهترین وزن‌ها با Macro‑F1 اعتبارسنجی انتخاب می‌شوند.
5. **آزمون نهایی** — کد Macro‑F1 اعتبارسنجی Logistic Regression و بهترین دورهٔ LSTM را مقایسه و مدل منتخب را روی مجموعهٔ آزمون ارزیابی می‌کند. Naive Bayes مدل پایهٔ مقایسه روی مجموعهٔ اعتبارسنجی است.

## نتایج ثبت‌شده

اعداد از خروجی‌های ذخیره‌شده در نوت‌بوک گرفته شده‌اند. دیتاست شامل ۱۳٬۳۱۴ خبر برای آموزش، ۱٬۴۸۰ خبر برای اعتبارسنجی و ۱٬۶۴۴ خبر برای آزمون است.

| مدل | دقت اعتبارسنجی | Macro‑F1 اعتبارسنجی | دقت آزمون | Macro‑F1 آزمون |
| --- | ---: | ---: | ---: | ---: |
| TF‑IDF + Multinomial Naive Bayes | 81.49% | 0.814 | — | — |
| **TF‑IDF + Logistic Regression** | **87.09%** | **0.8723** | **88.08%** | **0.8827** |
| GloVe + LSTM (دورهٔ ۳) | 69.73% | 0.7007 | — | — |

Macro‑F1 میانگین سادهٔ F1 هشت کلاس است و به هر کلاس وزن یکسان می‌دهد. خط تیره یعنی برای آن مدل نتیجهٔ آزمون در نوت‌بوک ثبت نشده است.

در اجرای بررسی با نسخه‌های مشخص‌شده در requirements، Logistic Regression روی همان مجموعهٔ آزمون به دقت **۸۸٫۳۲٪** و Macro‑F1 برابر **۰٫۸۸۵۱** رسید. جدول بالا خروجی اجرای ثبت‌شده در مخزن را نشان می‌دهد.

## پیش‌بینی و خروجی مدل

بعد از اجرای کامل نوت‌بوک، یک سلول جدید اضافه کنید و تابع `predict_news` را صدا بزنید.

```python
predict_news("تیم ملی والیبال ایران در دیدار پایانی سه بر یک پیروز شد.")
# ورزشی
```

سلول ذخیره‌سازی فایل `khabarsanj/news_model.joblib` را می‌سازد. این فایل بردارساز TF‑IDF، طبقه‌بند Logistic Regression و تنظیمات پاک‌سازی متن را در خود دارد. همان سلول `khabarsanj/requirements.txt` را هم برای اجرای برنامهٔ دسکتاپ می‌سازد. فایل [requirements.txt](requirements.txt) در ریشهٔ مخزن برای اجرای نوت‌بوک و آموزش مدل‌هاست. کد رابط دسکتاپ `khabarsanj_windows.py` و پوشهٔ `khabarsanj/` در تنظیمات Git نادیده گرفته می‌شوند.

## رفع خطاهای رایج

| خطا | بررسی |
| --- | --- |
| `FileNotFoundError` برای فایل‌های داده | Jupyter را از ریشهٔ مخزن باز کنید و نام و جای فایل را در `data/` بررسی کنید. |
| خطای مربوط به `Unnamed: 0` یا `usecols` | از فایل‌های اصلی آرشیو استفاده کنید و بررسی کنید جداکنندهٔ فایل Tab باشد. |
| `ModuleNotFoundError` | کرنل محیط `.venv` را انتخاب کنید و نصب requirements را در همان محیط انجام دهید. |
| هشدار `DeprecationWarning` هنگام خواندن GloVe | نسخهٔ NumPy را مطابق requirements نگه دارید. بعضی خطوط GloVe در نسخه‌های جدید NumPy ممکن است خطا بدهند. |

## منابع

- دیتاست Persian News از Hooshvare Lab. [صفحهٔ دیتاست](https://hooshvare.github.io/docs/datasets/tc#persian-news) · [مقالهٔ ParsBERT](https://arxiv.org/abs/2005.12515)
- بردارهای ازپیش‌آموزش‌دیدهٔ GloVe فارسی. [PersianWordVecs](https://huggingface.co/taesiri/PersianWordVecs)
