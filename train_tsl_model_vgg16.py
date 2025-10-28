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
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg16_preprocess
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.utils import to_categorical, img_to_array, load_img
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 30

def load_images_and_labels(dataset_dir, img_size=IMG_SIZE, verbose=True):
    images = []
    labels = []
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"Expected dataset directory not found: {dataset_dir}")
    entries = os.listdir(dataset_dir)
    has_subdirs = any(os.path.isdir(os.path.join(dataset_dir, e)) for e in entries)
    if has_subdirs:
        class_names = sorted([d for d in entries if os.path.isdir(os.path.join(dataset_dir, d))])
        for class_name in class_names:
            class_dir = os.path.join(dataset_dir, class_name)
            for img_file in os.listdir(class_dir):
                if not img_file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    continue
                img_path = os.path.join(class_dir, img_file)
                try:
                    img = load_img(img_path, target_size=img_size)
                    arr = img_to_array(img)
                    arr = vgg16_preprocess(arr)
                    images.append(arr)
                    labels.append(class_name)
                except Exception as e:
                    if verbose:
                        print(f'Warning: Could not process {img_path}: {e}')
    else:
        for img_file in entries:
            if not img_file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                continue
            img_path = os.path.join(dataset_dir, img_file)
            base = os.path.splitext(img_file)[0]
            label = None
            for sep in [' ', '_', '-', '.']:
                if sep in base:
                    label = base.split(sep)[0]
                    break
            if label is None:
                label = base
            m = re.search(r'[A-Za-z]', base)
            if m:
                label = m.group(0).upper()
            else:
                label = label.strip()
            try:
                img = load_img(img_path, target_size=img_size)
                arr = img_to_array(img)
                arr = vgg16_preprocess(arr)
                images.append(arr)
                labels.append(label)
            except Exception as e:
                if verbose:
                    print(f'Warning: Could not process {img_path}: {e}')
        class_names = sorted(list(set(labels)))
    if len(images) == 0:
        raise RuntimeError(f'No images were loaded from {dataset_dir}. Check dataset structure and image formats.')
    return np.array(images, dtype=np.float32), np.array(labels), class_names

def build_vgg16_model(input_shape=(128, 128, 3), num_classes=2):
    print('Building model with backbone: VGG16')
    base_model = VGG16(weights='imagenet', include_top=False, input_shape=input_shape)
    base_model.trainable = False
    x = GlobalAveragePooling2D()(base_model.output)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.5)(x)
    output = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs=base_model.input, outputs=output)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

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

def main(dataset_dir, output_dir=None):
    if output_dir:
        outdir = output_dir
    else:
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        outdir = os.path.join('runs', f'vgg16_run_{ts}')
    os.makedirs(outdir, exist_ok=True)
    print(f'Outputs will be saved to: {outdir}')
    X, y, class_names = load_images_and_labels(dataset_dir)
    print(f'Total images loaded: {len(X)} across {len(class_names)} classes')
    print('Encoding labels...')
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    y_categorical = to_categorical(y_encoded)
    num_classes = len(le.classes_)
    class_indices_path = os.path.join(outdir, 'class_indices.json')
    with open(class_indices_path, 'w', encoding='utf-8') as f:
        json.dump({int(i): c for i, c in enumerate(le.classes_)}, f, ensure_ascii=False, indent=2)
    print(f'Number of classes: {num_classes}')
    print('Splitting dataset...')
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_categorical, test_size=0.2, stratify=y_encoded, random_state=42
    )
    # Data augmentation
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

    model = build_vgg16_model(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3), num_classes=num_classes)

    # Callbacks: save best model and stop early if no improvement
    callbacks = [
        ModelCheckpoint(
            filepath=os.path.join(outdir, 'best_model_vgg16.keras'),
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

    print('Training model...')
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
    print('Evaluating model on test set...')
    loss, accuracy = model.evaluate(val_generator, verbose=0)
    print(f'Final test accuracy: {accuracy * 100:.2f}%')

    history_path = os.path.join(outdir, 'training_history.png')
    plot_history(history, outpath=history_path)
    print(f'Saved training history to {history_path}')

    y_pred = model.predict(val_generator)
    y_pred_labels = np.argmax(y_pred, axis=1)
    y_true_labels = np.argmax(y_test, axis=1)
    cm_path = os.path.join(outdir, 'confusion_matrix.png')
    save_confusion_matrix(y_true_labels, y_pred_labels, labels=le.classes_.tolist(), outpath=cm_path)
    print(f'Saved confusion matrix to {cm_path}')

    print('Saving trained model...')
    model_path_keras = os.path.join(outdir, 'turkish_sign_language_model_vgg16.keras')
    model.save(model_path_keras)
    # also save legacy h5 for compatibility
    model_path_h5 = os.path.join(outdir, 'turkish_sign_language_model_vgg16.h5')
    model.save(model_path_h5)
    print(f'Model saved successfully as {model_path_keras} and legacy {model_path_h5}')
    print(f'Class indices saved at: {class_indices_path}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train TSL finger-spelling classifier with VGG16 backbone')
    parser.add_argument('--dataset-dir', required=True, help='Dataset directory (class subfolders or flat)')
    parser.add_argument('--output', '-o', default=None, help='Output directory for this run. If omitted a timestamped folder is created under ./runs/')
    args = parser.parse_args()
    main(dataset_dir=args.dataset_dir, output_dir=args.output)
