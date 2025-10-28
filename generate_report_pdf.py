from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import sys
import json
import os

OUT_PDF = 'TSL_model_report.pdf'

def load_json(path):
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None


def main():
    # Register a Unicode TTF font (Arial) for proper Turkish character rendering.
    # Fallback: try common Windows font paths; if not found, try DejaVu.
    font_registered = False
    possible_fonts = [
        r'C:\Windows\Fonts\arial.ttf',
        r'C:\Windows\Fonts\ARIAL.TTF',
        r'C:\Windows\Fonts\DejaVuSans.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    ]
    for fp in possible_fonts:
        if os.path.exists(fp):
            try:
                pdfmetrics.registerFont(TTFont('CustomSans', fp))
                font_registered = True
                break
            except Exception:
                continue
    if not font_registered:
        # last resort: register default and hope for best
        try:
            pdfmetrics.registerFont(TTFont('CustomSans', 'arial.ttf'))
            font_registered = True
        except Exception:
            print('Warning: Could not register a TTF font; Turkish characters may not render correctly.', file=sys.stderr)

    # load resources
    eval_res = load_json('evaluation_results.json')
    class_map = load_json('class_indices.json')

    doc = SimpleDocTemplate(OUT_PDF, pagesize=A4,
                            rightMargin=2*cm,leftMargin=2*cm,
                            topMargin=2*cm,bottomMargin=2*cm)
    styles = getSampleStyleSheet()
    # Override base styles to use the registered TTF font for Unicode support
    normal = ParagraphStyle('NormalUnicode', parent=styles['Normal'], fontName='CustomSans')
    h1 = ParagraphStyle('Heading1Unicode', parent=styles['Heading1'], fontName='CustomSans', fontSize=18)
    h2 = ParagraphStyle('Heading2Unicode', parent=styles['Heading2'], fontName='CustomSans', fontSize=14)
    center = ParagraphStyle(name='center', parent=h2, alignment=TA_CENTER, fontName='CustomSans')

    story = []
    story.append(Paragraph('Turkish Sign Language (TSL) — Model Değerlendirme Raporu', h1))
    story.append(Spacer(1, 12))

    # metadata
    story.append(Paragraph('<b>Tarih:</b> 2025-10-13', normal))
    story.append(Spacer(1, 6))

    # summary
    story.append(Paragraph('<b>1. Kısa Özet</b>', h2))
    if eval_res:
        acc = eval_res.get('test_accuracy', None)
        loss = eval_res.get('test_loss', None)
        story.append(Paragraph(f'Test accuracy: <b>{acc:.4f}</b> (yani %{acc*100:.2f})' if acc is not None else 'Test accuracy: -', normal))
        story.append(Paragraph(f'Test loss: <b>{loss:.4f}</b>' if loss is not None else 'Test loss: -', normal))
    else:
        story.append(Paragraph('Test sonuçları dosyası bulunamadı.', normal))
    story.append(Spacer(1, 12))

    # method
    story.append(Paragraph('<b>2. Kullanılan Yöntem ve Model</b>', h2))
    story.append(Paragraph('Transfer learning kullanıldı. Base model: MobileNetV2 (ImageNet ön-eğitimli). Head: Flatten -> Dense(512, relu) -> Dropout(0.5) -> Dense(num_classes, softmax). Girdi boyutu 128x128.', normal))
    story.append(Spacer(1, 12))

    # data
    story.append(Paragraph('<b>3. Veri ve Ön İşleme</b>', h2))
    story.append(Paragraph('Görüntüler tsl_dataset/Images klasöründen yüklendi. Görüntüler 128x128 formatına getirildi ve MobileNetV2 preprocess_input ile ön-işleme uygulanmıştır. Etiket çıkarımı dosya isimlerinden yapılmıştır; sonuçta 29 sınıf elde edilmiştir (A..Z ve bazı noktalama/alt çizgi sınıfları).', normal))
    story.append(Spacer(1, 12))

    # class list
    story.append(Paragraph('<b>4. Sınıf Listesi (class_indices.json)</b>', h2))
    if class_map:
        # class_map may be dict index->class
        try:
            items = [(int(k), v) for k,v in class_map.items()]
            items.sort()
            lines = []
            for i,v in items:
                lines.append(f'{i}: {v}')
            # join into paragraphs with 8 per line
            for i in range(0, len(lines), 8):
                story.append(Paragraph(', '.join(lines[i:i+8]), normal))
        except Exception:
            story.append(Paragraph(str(class_map), normal))
    else:
        story.append(Paragraph('class_indices.json bulunamadı.', normal))
    story.append(Spacer(1, 12))

    # images: training_history, confusion
    def add_image(path, caption=None, max_width=15*cm):
        if os.path.exists(path):
            try:
                img = Image(path)
                # scale preserving aspect ratio
                w, h = img.wrap(0,0)
                if w > max_width:
                    ratio = max_width / w
                    img._restrictSize(max_width, h*ratio)
                story.append(img)
                if caption:
                    story.append(Paragraph(caption, ParagraphStyle('cap', parent=normal, alignment=TA_CENTER)))
                story.append(Spacer(1, 12))
            except Exception as e:
                story.append(Paragraph(f'Görsel eklenemedi: {path} ({e})', normal))
        else:
            story.append(Paragraph(f'Görsel bulunamadı: {path}', normal))

    story.append(Paragraph('<b>5. Eğitim Grafikleri</b>', h2))
    add_image('training_history.png', 'Eğitim geçmişi: doğruluk ve kayıp grafikleri')

    story.append(Paragraph('<b>6. Confusion Matrix</b>', h2))
    add_image('confusion_matrix.png', 'Confusion matrix (test set)')

    # conclusions
    story.append(Paragraph('<b>7. Sonuç ve Öneriler</b>', h2))
    story.append(Paragraph('Test doğruluğu yüksek (%96 seviyesinde). Ancak veri kümesinde bazı noktalama karakterleri sınıf olarak yer alıyor; eğer amaç yalnızca A..Z ise veri temizliği (etiket normalizasyonu) yapılarak yeniden eğitim önerilir. Ayrıca G, "," ve V sınıflarında performans düşük olan örnekler görülmüştür; augmentasyon ve/veya fine-tuning ile iyileşme sağlanabilir.', normal))

    story.append(PageBreak())
    story.append(Paragraph('Ekler', h1))
    story.append(Paragraph('Oluşturulan dosyalar:', h2))
    story.append(Paragraph('- turkish_sign_language_model.h5 (eğitilmiş model)', normal))
    story.append(Paragraph('- training_history.png (eğitim grafikleri)', normal))
    story.append(Paragraph('- confusion_matrix.png (confusion matrix)', normal))
    story.append(Paragraph('- class_indices.json (sınıf eşleşmesi)', normal))
    story.append(Paragraph('- evaluation_results.json (kısa özet)', normal))

    doc.build(story)
    print('PDF oluşturuldu:', OUT_PDF)

if __name__ == '__main__':
    main()
