import os
import json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, List

SEPARATORS = [' ', '_', '-', '.']

def infer_label_from_filename(fname):
    base = os.path.splitext(fname)[0]
    for sep in SEPARATORS:
        if sep in base:
            return base.split(sep)[0]
    return base


def load_images_from_flat_dir(images_dir, img_size=(128,128)):
    files = [f for f in os.listdir(images_dir) if f.lower().endswith(('.png','.jpg','.jpeg','.bmp'))]
    X = []
    labels = []
    paths = []
    for f in files:
        p = os.path.join(images_dir, f)
        try:
            img = load_img(p, target_size=img_size)
            arr = img_to_array(img)
            arr = preprocess_input(arr)
            X.append(arr)
            labels.append(infer_label_from_filename(f))
            paths.append(p)
        except Exception as e:
            print('Warning: could not load', p, e)
    return np.array(X, dtype=np.float32), labels, paths


def load_images_from_dir_auto(images_dir: str, img_size=(128,128)) -> Tuple[np.ndarray, List[str], List[str]]:
    """Load images from a directory that is either flat (all images) or has class subfolders.
    Returns (X, labels, paths). If subfolders exist, labels come from folder names.
    """
    # detect if there are subdirectories (classes)
    entries = [e for e in os.listdir(images_dir) if not e.startswith('.')]
    has_subdirs = any(os.path.isdir(os.path.join(images_dir, e)) for e in entries)
    X = []
    labels = []
    paths = []
    if has_subdirs:
        # each subdir is a class
        class_names = sorted([d for d in entries if os.path.isdir(os.path.join(images_dir, d))])
        for class_name in class_names:
            class_dir = os.path.join(images_dir, class_name)
            for f in os.listdir(class_dir):
                if not f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    continue
                p = os.path.join(class_dir, f)
                try:
                    img = load_img(p, target_size=img_size)
                    arr = img_to_array(img)
                    arr = preprocess_input(arr)
                    X.append(arr)
                    labels.append(class_name)
                    paths.append(p)
                except Exception as e:
                    print('Warning: could not load', p, e)
    else:
        X, labels, paths = load_images_from_flat_dir(images_dir, img_size=img_size)

    return np.array(X, dtype=np.float32), labels, paths


def load_class_map(path='class_indices.json'):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    # mapping index->class
    items = [(int(k), v) for k,v in data.items()]
    items.sort()
    classes = [v for _,v in items]
    class_to_index = {v:i for i,v in enumerate(classes)}
    return classes, class_to_index


def main(images_dir='tsl_dataset/Images', model_path='turkish_sign_language_model.h5', output_dir=None):
    if not os.path.exists(images_dir):
        raise SystemExit('Images dir not found: '+images_dir)
    # attempt to locate class_indices.json: prefer cwd, then model folder
    class_map_candidates = [os.path.join(os.getcwd(), 'class_indices.json')]
    model_dir = os.path.dirname(model_path) or '.'
    class_map_candidates.append(os.path.join(model_dir, 'class_indices.json'))
    class_map_path = None
    for c in class_map_candidates:
        if os.path.exists(c):
            class_map_path = c
            break
    if class_map_path is None:
        raise SystemExit('class_indices.json not found (looked in CWD and next to the model file)')
    if not os.path.exists(model_path):
        raise SystemExit('model file not found: '+model_path)

    print('Loading class indices from:', class_map_path)
    classes, class_to_index = load_class_map(class_map_path)
    print('Classes:', classes)

    # prepare output directory for evaluation artifacts
    if output_dir:
        outdir = output_dir
    else:
        from datetime import datetime
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        outdir = os.path.join('eval_runs', f'run_{ts}')
    os.makedirs(outdir, exist_ok=True)
    print(f'Evaluation outputs will be saved to: {outdir}')

    print('Loading images...')
    X, labels, paths = load_images_from_dir_auto(images_dir, img_size=(128,128))
    print('Total images loaded:', len(X))

    # map labels to indices; if label not in class map, try to normalize (first alphabetic char)
    y_idx = []
    missing = set()
    for lbl in labels:
        if lbl in class_to_index:
            y_idx.append(class_to_index[lbl])
        else:
            # try find first alphabetic
            import re
            m = re.search(r'[A-Za-z]', lbl)
            if m:
                candidate = m.group(0).upper()
                if candidate in class_to_index:
                    y_idx.append(class_to_index[candidate])
                    continue
            missing.add(lbl)
            # assign -1
            y_idx.append(-1)
    if missing:
        print('Warning: some labels not found in class map (will be removed):', missing)
    # filter out missing
    idxs = [i for i,v in enumerate(y_idx) if v != -1]
    X = X[idxs]
    y_idx = [y_idx[i] for i in idxs]
    paths = [paths[i] for i in idxs]

    y = np.array(y_idx)
    y_cat = to_categorical(y, num_classes=len(classes))

    # split (try stratified; fallback to non-stratified if not possible)
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y_cat, test_size=0.2, stratify=y, random_state=42)
    except ValueError as e:
        print('Warning: stratified split failed (perhaps few samples per class). Falling back to non-stratified split. Details:', e)
        X_train, X_test, y_train, y_test = train_test_split(X, y_cat, test_size=0.2, random_state=42)

    # load model
    from tensorflow.keras.models import load_model
    print('Loading model...')
    model = load_model(model_path)

    print('Evaluating on test set...')
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f'Test loss: {loss:.4f}, Test accuracy: {acc:.4f}')

    # predictions
    preds = model.predict(X_test)
    y_pred = preds.argmax(axis=1)
    y_true = y_test.argmax(axis=1)

    # classification report
    from sklearn.metrics import classification_report, confusion_matrix
    report = classification_report(y_true, y_pred, target_names=classes, zero_division=0)
    print('\nClassification report:\n')
    print(report)

    # save classification report to text and JSON
    report_txt = os.path.join(outdir, 'classification_report.txt')
    with open(report_txt, 'w', encoding='utf-8') as fh:
        fh.write(report)
    # also store as JSON per-class
    try:
        from sklearn.metrics import precision_recall_fscore_support
        p, r, f, s = precision_recall_fscore_support(y_true, y_pred, zero_division=0)
        per_class = {c: {'precision': float(p[i]), 'recall': float(r[i]), 'f1-score': float(f[i]), 'support': int(s[i])} for i, c in enumerate(classes)}
        with open(os.path.join(outdir, 'classification_report.json'), 'w', encoding='utf-8') as fh:
            json.dump(per_class, fh, indent=2, ensure_ascii=False)
    except Exception:
        pass

    # confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print('Confusion matrix shape:', cm.shape)

    # save confusion matrix plot
    try:
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title('Confusion Matrix')
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, 'confusion_matrix.png'))
        plt.close()
        print('Saved confusion matrix to', os.path.join(outdir, 'confusion_matrix.png'))
    except Exception as e:
        print('Warning: could not save confusion matrix plot:', e)

    # confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print('Confusion matrix shape:', cm.shape)

    # save results
    out = {
        'test_loss': float(loss),
        'test_accuracy': float(acc),
        'num_samples_test': int(X_test.shape[0]),
        'num_classes': len(classes)
    }
    eval_path = os.path.join(outdir, 'evaluation_results.json')
    with open(eval_path, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=2)
    print('Saved summary to', eval_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--images', default='tsl_dataset/Images')
    parser.add_argument('--model', default='turkish_sign_language_model.h5')
    parser.add_argument('--output', '-o', default=None, help='Output directory to save evaluation artifacts')
    args = parser.parse_args()
    main(images_dir=args.images, model_path=args.model, output_dir=args.output)
