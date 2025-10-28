import json
import os
from docx import Document
from docx.shared import Inches

# Paths (project root)
ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DOCX = os.path.join(ROOT, 'BSM401_Hafta4_Enes_Gündüz_ornek.docx')
OUT_DOCX = os.path.join(ROOT, 'BSM401_Hafta4_Enes_Gündüz_ornek_sonuclar.docx')
EVAL_JSON = os.path.join(ROOT, 'evaluation_results.json')
CLASSES_JSON = os.path.join(ROOT, 'class_indices.json')
HISTORY_PNG = os.path.join(ROOT, 'training_history.png')
CM_PNG = os.path.join(ROOT, 'confusion_matrix.png')
PDF_REPORT = os.path.join(ROOT, 'TSL_model_report.pdf')

if not os.path.exists(SRC_DOCX):
    raise SystemExit(f"Kaynak docx bulunamadı: {SRC_DOCX}")

# Load existing docx
doc = Document(SRC_DOCX)

# Helper to add a heading even if the document has no built-in Heading styles
def add_heading_safe(document, text, level=1):
    try:
        document.add_heading(text, level=level)
    except Exception:
        # fallback to a bold paragraph if the style is missing
        p = document.add_paragraph()
        run = p.add_run(text)
        run.bold = True


# Add a page break to start results on its own page
try:
    doc.add_page_break()
except Exception:
    pass

# Title
add_heading_safe(doc, 'Sonuçlar', level=1)

# Load evaluation
if os.path.exists(EVAL_JSON):
    with open(EVAL_JSON, 'r', encoding='utf-8') as f:
        eval_data = json.load(f)
    test_loss = eval_data.get('test_loss')
    test_acc = eval_data.get('test_accuracy')
    n_test = eval_data.get('num_samples_test')
    n_classes = eval_data.get('num_classes')

    doc.add_paragraph(f"Test set üzerindeki örnek sayısı: {n_test}")
    doc.add_paragraph(f"Sınıf sayısı (model): {n_classes}")
    doc.add_paragraph(f"Test Loss: {test_loss:.4f}")
    doc.add_paragraph(f"Test Accuracy: {test_acc:.4f}")
else:
    doc.add_paragraph('evaluation_results.json dosyası bulunamadı.')

# Add model artifacts note
add_heading_safe(doc, 'Üretilen dosyalar', level=2)
files = []
for fn in ['turkish_sign_language_model.h5', 'class_indices.json', 'training_history.png', 'confusion_matrix.png', 'TSL_model_report.pdf']:
    path = os.path.join(ROOT, fn)
    if os.path.exists(path):
        files.append(fn)
        doc.add_paragraph(f'- {fn}')

if not files:
    doc.add_paragraph('Beklenen çıktı dosyaları proje kökünde bulunamadı.')

# Insert training graphs if present
if os.path.exists(HISTORY_PNG):
    add_heading_safe(doc, 'Eğitim - Eğitim/Kayıp Grafiği', level=3)
    try:
        doc.add_picture(HISTORY_PNG, width=Inches(6))
    except Exception as e:
        doc.add_paragraph(f'Training grafiği eklenirken hata: {e}')

if os.path.exists(CM_PNG):
    add_heading_safe(doc, 'Confusion Matrix', level=3)
    try:
        doc.add_picture(CM_PNG, width=Inches(6))
    except Exception as e:
        doc.add_paragraph(f'Confusion matrix eklenirken hata: {e}')

# Classes table
if os.path.exists(CLASSES_JSON):
    with open(CLASSES_JSON, 'r', encoding='utf-8') as f:
        classes = json.load(f)
    # Convert to sorted list by index
    items = sorted(((int(k), v) for k, v in classes.items()), key=lambda x: x[0])
    add_heading_safe(doc, 'Sınıf listesi (index -> label)', level=2)
    table = doc.add_table(rows=1, cols=2)
    hdr = table.rows[0].cells
    hdr[0].text = 'Index'
    hdr[1].text = 'Label'
    for idx, label in items:
        row = table.add_row().cells
        row[0].text = str(idx)
        row[1].text = str(label)
else:
    doc.add_paragraph('class_indices.json bulunamadı; sınıf listesi eklenemiyor.')

# PDF report note
if os.path.exists(PDF_REPORT):
    add_heading_safe(doc, 'PDF Rapor', level=2)
    doc.add_paragraph('Detaylı rapor PDF olarak proje kökünde kaydedildi:')
    doc.add_paragraph(PDF_REPORT)
    doc.add_paragraph('Not: Word içine doğrudan PDF gömme yerine dosya yolunu verdim. İstersen PDF i manuel olarak Word içine ekleyebilirsin.')

# Save
doc.save(OUT_DOCX)
print('Yeni DOCX oluşturuldu:', OUT_DOCX)
