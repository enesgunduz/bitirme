import os
import json
from datetime import datetime

def human_size(n):
    for unit in ['B','KB','MB','GB']:
        if n < 1024.0:
            return f"{n:.1f}{unit}"
        n /= 1024.0
    return f"{n:.1f}TB"

base = os.path.abspath('.')
files = ['turkish_sign_language_model.h5', 'training_history.png', 'confusion_matrix.png', 'class_indices.json']

print('Working dir:', base)
for f in files:
    p = os.path.join(base, f)
    exists = os.path.exists(p)
    if exists:
        stat = os.stat(p)
        m = datetime.fromtimestamp(stat.st_mtime).isoformat()
        print(f"{f}: EXISTS, size={human_size(stat.st_size)}, modified={m}")
    else:
        print(f"{f}: MISSING")

# load class indices
ci_path = os.path.join(base, 'class_indices.json')
if os.path.exists(ci_path):
    try:
        with open(ci_path, 'r', encoding='utf-8') as fh:
            ci = json.load(fh)
        # ci is mapping index->class
        classes = [ci[str(i)] if str(i) in ci else ci.get(i) for i in range(len(ci))]
        print('\nclass_indices.json loaded. classes (sorted by index):')
        for i,c in enumerate(classes):
            print(f"  {i}: {c}")
        print(f"Total classes: {len(classes)}")
    except Exception as e:
        print('Failed to read class_indices.json:', e)

# inspect images
try:
    from PIL import Image
except Exception as e:
    Image = None
    print('\nPillow not available:', e)

for img in ['training_history.png', 'confusion_matrix.png']:
    p = os.path.join(base, img)
    if os.path.exists(p) and Image is not None:
        try:
            im = Image.open(p)
            print(f"{img}: mode={im.mode}, size={im.size}, format={im.format}")
            im.close()
        except Exception as e:
            print(f"Failed to open {img}: {e}")

# load model summary
model_path = os.path.join(base, 'turkish_sign_language_model.h5')
if os.path.exists(model_path):
    print('\nAttempting to load Keras model (this may take a moment)...')
    try:
        import tensorflow as tf
        from tensorflow.keras.models import load_model
        m = load_model(model_path)
        print('Model loaded. Summary:')
        m.summary()
        total = m.count_params()
        trainable = sum([tf.keras.backend.count_params(w) for w in m.trainable_weights])
        nontrainable = total - trainable
        print(f"Total params: {total}, Trainable: {trainable}, Non-trainable: {nontrainable}")
    except Exception as e:
        print('Failed to load model:', e)
else:
    print('\nModel file not found; skipping model inspection.')

print('\nDone.')
