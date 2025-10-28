import os
import json
import argparse
import time

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


def load_class_map(path='class_indices.json'):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    # ensure index order
    items = [(int(k), v) for k, v in data.items()]
    items.sort()
    return [v for _, v in items]


def preprocess_frame(frame, img_size=(128, 128)):
    # frame: BGR from OpenCV, convert to RGB and resize
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, img_size)
    arr = np.asarray(img, dtype=np.float32)
    arr = preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)
    return arr


def main(model_path, class_map_path, camera=0, roi_size=300, smoothing=5, conf_thres=0.3):
    if not os.path.exists(model_path):
        print('Model file not found:', model_path)
        return
    if not os.path.exists(class_map_path):
        print('Class indices file not found:', class_map_path)
        return

    print('Loading model...')
    model = load_model(model_path)
    print('Model loaded.')
    class_map = load_class_map(class_map_path)
    print('Classes:', class_map)

    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        print('Cannot open camera', camera)
        return

    pred_buffer = []

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            h, w = frame.shape[:2]
            # center roi
            cx, cy = w // 2, h // 2
            rs = roi_size // 2
            x1, y1 = max(0, cx - rs), max(0, cy - rs)
            x2, y2 = min(w, cx + rs), min(h, cy + rs)
            roi = frame[y1:y2, x1:x2]

            inp = preprocess_frame(roi, img_size=(128, 128))
            preds = model.predict(inp)
            top_idx = int(np.argmax(preds[0]))
            top_conf = float(preds[0][top_idx])
            top_label = class_map[top_idx]

            # smoothing
            pred_buffer.append((top_label, top_conf))
            if len(pred_buffer) > smoothing:
                pred_buffer.pop(0)
            # aggregate: choose most common label in buffer
            labels = [p[0] for p in pred_buffer]
            most = max(set(labels), key=labels.count)
            # average confidence for that label
            confs = [p[1] for p in pred_buffer if p[0] == most]
            avg_conf = sum(confs) / len(confs) if confs else 0.0

            # draw roi rect
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            text = f'{most} {avg_conf*100:.1f}%'
            if avg_conf < conf_thres:
                text = f'Unknown {avg_conf*100:.1f}%'

            # overlay text
            cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)

            cv2.imshow('Realtime TSL Inference', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='turkish_sign_language_model.h5')
    parser.add_argument('--classes', default='class_indices.json')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--roi-size', type=int, default=300)
    parser.add_argument('--smoothing', type=int, default=5)
    parser.add_argument('--conf-thres', type=float, default=0.3)
    args = parser.parse_args()

    main(args.model, args.classes, camera=args.camera, roi_size=args.roi_size, smoothing=args.smoothing, conf_thres=args.conf_thres)
