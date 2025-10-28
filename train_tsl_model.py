import os
import zipfile
import json
import argparse
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import Flatten, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.utils import to_categorical, img_to_array, load_img
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping


"""
train_tsl_model.py

Self-contained script to train a Turkish Sign Language (finger spelling)
classifier using transfer learning (MobileNetV2).

Usage: python train_tsl_model.py

The script expects a ZIP file named
`turkish-sign-languagefinger-spelling.zip` in the same directory. It will
extract the archive to `tsl_dataset/` (if not already extracted) and then
proceed to load images from `tsl_dataset/Turkish Sign Language/<CLASS>/*.jpg`.

Outputs produced in the working directory:
- training_history.png
- confusion_matrix.png
- turkish_sign_language_model.h5
- class_indices.json (mapping from numeric label to class name)
"""

# 1. Dataset configuration (can be overridden by CLI or env)
DATASET_ZIP = 'turkish-sign-languagefinger-spelling.zip'
EXTRACTED_DIR = 'tsl_dataset'
# Note: DATASET_DIR will be resolved at runtime; the script will search
# inside EXTRACTED_DIR for a reasonable dataset folder (several archives
# use different top-level names).
DATASET_DIR = None

# Training hyperparameters (now with improvements)
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 30  # Daha fazla epoch, EarlyStopping ile kontrol

# Note: dataset extraction and detection are performed at runtime in main().

# 2. Load and preprocess images
def load_images_and_labels(dataset_dir, img_size=IMG_SIZE, verbose=True):
    """Load images and labels from dataset_dir.

    Returns:
        X: numpy array of shape (N, H, W, 3)
        y: numpy array of text labels (N,)
        class_names: sorted list of class folder names
    """
    images = []
    labels = []
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"Expected dataset directory not found: {dataset_dir}")

    # Determine whether dataset_dir contains class subfolders or flat images
    entries = os.listdir(dataset_dir)
    has_subdirs = any(os.path.isdir(os.path.join(dataset_dir, e)) for e in entries)

    if has_subdirs:
        # Only take directories (classes)
        class_names = sorted([d for d in entries if os.path.isdir(os.path.join(dataset_dir, d))])
        for class_name in class_names:
            class_dir = os.path.join(dataset_dir, class_name)
            # iterate image files (basic filtering)
            for img_file in os.listdir(class_dir):
                if not img_file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    continue
                img_path = os.path.join(class_dir, img_file)
                try:
                    img = load_img(img_path, target_size=img_size)
                    arr = img_to_array(img)
                    # Use MobileNetV2's preprocess_input for consistent preprocessing
                    arr = preprocess_input(arr)
                    images.append(arr)
                    labels.append(class_name)
                except Exception as e:
                    if verbose:
                        print(f'Warning: Could not process {img_path}: {e}')
    else:
        # Flat images directory: infer class/label from filename.
        # Common filename patterns: 'A (1).png', 'B_12.jpg', 'C-3.png'
        for img_file in entries:
            if not img_file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                continue
            img_path = os.path.join(dataset_dir, img_file)
            # infer label from leading token before space/underscore/hyphen
            base = os.path.splitext(img_file)[0]
            # split on common separators
            label = None
            for sep in [' ', '_', '-', '.']:
                if sep in base:
                    label = base.split(sep)[0]
                    break
            if label is None:
                label = base
            # normalize label: prefer the first alphabetic character (A-Z) in the whole filename base
            m = re.search(r'[A-Za-z]', base)
            if m:
                label = m.group(0).upper()
            else:
                label = label.strip()
            try:
                img = load_img(img_path, target_size=img_size)
                arr = img_to_array(img)
                arr = preprocess_input(arr)
                images.append(arr)
                labels.append(label)
            except Exception as e:
                if verbose:
                    print(f'Warning: Could not process {img_path}: {e}')
        # build class_names from inferred labels
        class_names = sorted(list(set(labels)))

    if len(images) == 0:
        raise RuntimeError(f'No images were loaded from {dataset_dir}. Check dataset structure and image formats.')

    return np.array(images, dtype=np.float32), np.array(labels), class_names

def extract_zip_if_needed(zip_path, extracted_dir, verbose=True):
    """Ensure extracted_dir contains extracted data; if zip_path exists, extract into extracted_dir."""
    if os.path.isdir(extracted_dir):
        if verbose:
            print('Dataset directory already exists.')
        return

    if not os.path.exists(zip_path):
        # nothing to extract
        return

    print('Unzipping data...')
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extracted_dir)
    print('Data unzipped successfully.')


def extract_nested_zips(extracted_dir, verbose=True):
    """If there are zip files inside extracted_dir, extract them in place.

    This handles archives that contain another archive (some datasets do).
    """
    for root, _, files in os.walk(extracted_dir):
        for f in files:
            if f.lower().endswith('.zip'):
                zip_path = os.path.join(root, f)
                try:
                    if verbose:
                        print(f'Found nested zip {zip_path}, extracting...')
                    with zipfile.ZipFile(zip_path, 'r') as z:
                        z.extractall(root)
                except Exception as e:
                    if verbose:
                        print(f'Warning: failed to extract nested zip {zip_path}: {e}')


def find_dataset_dir(extracted_dir, prefer_names=None):
    """Try to locate the actual dataset directory inside extracted_dir.

    Strategy:
    - If prefer_names provided, check them first (joined with extracted_dir).
    - Look for a top-level directory that contains subdirectories which themselves
      contain image files (class folders).
    - If none found, return None.
    """
    if prefer_names is None:
        prefer_names = ['Turkish Sign Language', 'TSL Finger Spelling', 'tsl_dataset', 'dataset']

    # 1) preferred names
    for name in prefer_names:
        candidate = os.path.join(extracted_dir, name)
        if os.path.isdir(candidate):
            return candidate

    # 1.b) common single-folder case: 'Images' folder containing images
    images_folder = os.path.join(extracted_dir, 'Images')
    if os.path.isdir(images_folder):
        # check for image files directly inside
        for fname in os.listdir(images_folder):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                return images_folder

    # 2) search for a directory with class subfolders containing images
    if not os.path.isdir(extracted_dir):
        return None

    for entry in sorted(os.listdir(extracted_dir)):
        path = os.path.join(extracted_dir, entry)
        if not os.path.isdir(path):
            continue
        # check for subdirs with images
        subdirs = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
        for sd in subdirs:
            sd_path = os.path.join(path, sd)
            # look for any image files inside the subdir
            for fname in os.listdir(sd_path):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    return path

    return None


def load_dataset_from_config(zip_path, extracted_dir, dataset_dir_override=None):
    """Prepare dataset: extract archives (including nested), locate dataset dir, and return path.

    Returns resolved dataset_dir (str) or raises FileNotFoundError with helpful info.
    """
    # 1) extract top-level zip if present
    extract_zip_if_needed(zip_path, extracted_dir)

    # 2) if there are nested zips, extract them
    extract_nested_zips(extracted_dir)

    # 3) explicit override
    if dataset_dir_override:
        if os.path.isdir(dataset_dir_override):
            return dataset_dir_override
        # allow relative paths inside extracted_dir
        candidate = os.path.join(extracted_dir, dataset_dir_override)
        if os.path.isdir(candidate):
            return candidate

    # 4) try to find dataset dir automatically
    detected = find_dataset_dir(extracted_dir)
    if detected:
        return detected

    # 5) nothing found; raise a helpful error listing contents
    contents = os.listdir(extracted_dir) if os.path.isdir(extracted_dir) else []
    msg = (
        f"Expected dataset directory not found inside '{extracted_dir}'.\n"
        f"Looked for common names and scanned for class folders but none matched.\n"
        f"Contents of '{extracted_dir}': {contents}\n"
        "If you have a dataset folder elsewhere, pass it via --dataset-dir or set the DATASET_DIR environment variable."
    )
    raise FileNotFoundError(msg)

# The dataset will be prepared, loaded, and split inside main().

# 5. Build model with transfer learning
def build_model(input_shape=(128, 128, 3), num_classes=2):
    print('Building model...')
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
    base_model.trainable = False

    x = Flatten()(base_model.output)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    output = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs=base_model.input, outputs=output)

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model


# 6. Train model
def plot_history(history, outpath='training_history.png'):
    print('Saving training history plot...')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(history.history.get('accuracy', []), label='Train Acc')
    ax1.plot(history.history.get('val_accuracy', []), label='Val Acc')
    ax1.set_title('Accuracy vs. Epochs')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()

    ax2.plot(history.history.get('loss', []), label='Train Loss')
    ax2.plot(history.history.get('val_loss', []), label='Val Loss')
    ax2.set_title('Loss vs. Epochs')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()

    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def save_confusion_matrix(y_true, y_pred, labels, outpath='confusion_matrix.png'):
    print('Generating confusion matrix...')
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.savefig(outpath)
    plt.close()


def main(dataset_zip, extracted_dir, dataset_dir_override=None, output_dir=None):
    # 1) Prepare dataset (extract and detect)
    resolved = load_dataset_from_config(dataset_zip, extracted_dir, dataset_dir_override=dataset_dir_override)
    print(f'Loading images from: {resolved}')

    # prepare output directory
    if output_dir:
        outdir = output_dir
    else:
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        outdir = os.path.join('runs', f'run_{ts}')
    os.makedirs(outdir, exist_ok=True)
    print(f'Outputs will be saved to: {outdir}')

    # 2) Load images
    X, y, class_names = load_images_and_labels(resolved)
    print(f'Total images loaded: {len(X)} across {len(class_names)} classes')

    # 3) Encode labels
    print('Encoding labels...')
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    y_categorical = to_categorical(y_encoded)
    num_classes = len(le.classes_)

    # save class mapping to json for later inference
    class_indices_path = os.path.join(outdir, 'class_indices.json')
    with open(class_indices_path, 'w', encoding='utf-8') as f:
        json.dump({int(i): c for i, c in enumerate(le.classes_)}, f, ensure_ascii=False, indent=2)

    print(f'Number of classes: {num_classes}')

    # 4) Train-test split (stratified)
    print('Splitting dataset...')
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_categorical, test_size=0.2, stratify=y_encoded, random_state=42
    )


    # 5) Data Augmentation (ImageDataGenerator)
    train_datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    val_datagen = ImageDataGenerator()

    train_generator = train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE)
    val_generator = val_datagen.flow(X_test, y_test, batch_size=BATCH_SIZE)

    # 6) Build model
    model = build_model(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3), num_classes=num_classes)

    # 7) Callbacks
    callbacks = [
        ModelCheckpoint(
            filepath=os.path.join(outdir, 'best_model.keras'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        )
    ]

    # 8) Train the model (with generators and callbacks)
    print('Training model...')
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )


    # 9) Evaluate
    print('Evaluating model on test set...')
    loss, accuracy = model.evaluate(val_generator, verbose=0)
    print(f'Final test accuracy: {accuracy * 100:.2f}%')

    # 10) Plots
    history_path = os.path.join(outdir, 'training_history.png')
    plot_history(history, outpath=history_path)
    print(f'Saved training history to {history_path}')

    # Predictions for confusion matrix
    y_pred = model.predict(val_generator)
    y_pred_labels = np.argmax(y_pred, axis=1)
    y_true_labels = np.argmax(y_test, axis=1)
    cm_path = os.path.join(outdir, 'confusion_matrix.png')
    save_confusion_matrix(y_true_labels, y_pred_labels, labels=le.classes_.tolist(), outpath=cm_path)
    print(f'Saved confusion matrix to {cm_path}')

    # 9) Save the model
    print('Saving trained model...')
    model_path_h5 = os.path.join(outdir, 'turkish_sign_language_model.h5')
    model_path_keras = os.path.join(outdir, 'turkish_sign_language_model.keras')
    model.save(model_path_keras)
    print(f'Model saved successfully as {model_path_keras} (.keras format, önerilen)')
    # Ayrıca backward compatibility için .h5 formatında da kaydet
    model.save(model_path_h5)
    print(f'Model (legacy) .h5 formatında da kaydedildi: {model_path_h5}')
    print(f'Class indices saved at: {class_indices_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train TSL finger-spelling classifier')
    parser.add_argument('--zip', default=os.environ.get('DATASET_ZIP', DATASET_ZIP), help='Dataset zip filename')
    parser.add_argument('--dataset-dir', default=os.environ.get('DATASET_DIR', None), help='Explicit dataset directory (overrides auto-detection)')
    parser.add_argument('--dry-run', action='store_true', help='Only extract and load images; do not train')
    parser.add_argument('--output', '-o', default=None, help='Output directory to save run artifacts (default: runs/run_TIMESTAMP)')
    args = parser.parse_args()

    if args.dry_run:
        # Just extract and load images, then print a small summary and exit
        try:
            resolved = load_dataset_from_config(args.zip, EXTRACTED_DIR, dataset_dir_override=args.dataset_dir)
            print(f'Resolved dataset directory: {resolved}')
            X, y, class_names = load_images_and_labels(resolved)
            print(f'Total images loaded: {len(X)}')
            # show counts per inferred label (top 10)
            from collections import Counter
            counts = Counter(y)
            for lbl, cnt in counts.most_common(20):
                print(f'  {lbl}: {cnt}')
            print('Dry run complete. No training was performed.')
            if args.output:
                os.makedirs(args.output, exist_ok=True)
                print(f'Note: output directory prepared at {args.output}')
            # mark todo progress will be updated by the agent
        except Exception as e:
            print('Dry-run failed:', e)
    else:
        main(dataset_zip=args.zip, extracted_dir=EXTRACTED_DIR, dataset_dir_override=args.dataset_dir, output_dir=args.output)
