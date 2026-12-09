"""Preprocessing & inferensi untuk dashboard Deteksi Mutu Telur.
Konstanta HARUS identik dengan skrip training (Colab)."""
import pickle
import time

import cv2
import numpy as np
from skimage.feature import hog

CLASS_NAMES  = ['mutu_1', 'mutu_2', 'mutu_3']
CLASS_LABELS = {0: 'Mutu I', 1: 'Mutu II', 2: 'Mutu III'}
CLASS_COLORS = {'mutu_1': '#2ecc71', 'mutu_2': '#3498db', 'mutu_3': '#e74c3c'}
CLASS_COLORS_BGR = {0: (113, 204, 46), 1: (219, 152, 52), 2: (60, 76, 231)}  # BGR

HOG_SIZE, HOG_CELLS, HOG_BLOCK, HOG_ORIENT = (128, 128), (8, 8), (2, 2), 9
UK = 160


# ── Preprocessing ───────────────────────────────────────────────────────────
def pil_ke_bgr(pil_image):
    return cv2.cvtColor(np.array(pil_image.convert('RGB')), cv2.COLOR_RGB2BGR)


def ekstrak_hog(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, HOG_SIZE)
    return hog(gray, orientations=HOG_ORIENT, pixels_per_cell=HOG_CELLS,
               cells_per_block=HOG_BLOCK).reshape(1, -1)


def siapkan_untuk_nn(img_bgr):
    rgb = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), (UK, UK))
    return np.expand_dims(rgb, 0).astype(np.float32)  # Rescaling ada di dalam model


# ── Load model ──────────────────────────────────────────────────────────────
def muat_svm(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def muat_keras(path):
    import tensorflow as tf
    return tf.keras.models.load_model(path)


def muat_yolo(path):
    from ultralytics import YOLO
    return YOLO(str(path))


# ── Inferensi ───────────────────────────────────────────────────────────────
def _hasil_klasifikasi(nama, prob, t0):
    kls = int(np.argmax(prob))
    return {
        'model': nama, 'kelas': CLASS_NAMES[kls], 'label': CLASS_LABELS[kls],
        'confidence': float(prob[kls]),
        'prob': {CLASS_NAMES[i]: float(prob[i]) for i in range(3)},
        'waktu_ms': round((time.time() - t0) * 1000, 1),
    }


def prediksi_svm(model, img_bgr, nama='SVM (HOG)'):
    t0 = time.time()
    prob = model.predict_proba(ekstrak_hog(img_bgr))[0]
    return _hasil_klasifikasi(nama, prob, t0)


def prediksi_keras(model, img_bgr, nama):
    t0 = time.time()
    prob = model.predict(siapkan_untuk_nn(img_bgr), verbose=0)[0]
    return _hasil_klasifikasi(nama, prob, t0)


def prediksi_yolo(model, img_bgr, conf_thresh=0.25):
    t0 = time.time()
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    hasil = model.predict(source=rgb, conf=conf_thresh, verbose=False)[0]
    durasi = round((time.time() - t0) * 1000, 1)

    if len(hasil.boxes) == 0:
        return {'model': 'YOLOv8s', 'kelas': None, 'label': 'Tidak terdeteksi',
                'confidence': 0.0, 'prob': {}, 'waktu_ms': durasi,
                'img_annotated': img_bgr.copy(), 'deteksi': []}

    boxes = sorted(hasil.boxes, key=lambda b: float(b.conf), reverse=True)
    best = boxes[0]
    kls, conf = int(best.cls), float(best.conf)

    img_ann = img_bgr.copy()
    tebal = max(2, img_bgr.shape[1] // 300)
    skala = max(0.6, img_bgr.shape[1] / 900)
    for b in boxes:
        k, c = int(b.cls), float(b.conf)
        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
        cv2.rectangle(img_ann, (x1, y1), (x2, y2), CLASS_COLORS_BGR[k], tebal)
        cv2.putText(img_ann, f'{CLASS_LABELS[k]} {c:.0%}', (x1 + 5, max(y1 + 30, 30)),
                    cv2.FONT_HERSHEY_SIMPLEX, skala, CLASS_COLORS_BGR[k], tebal)

    return {
        'model': 'YOLOv8s', 'kelas': CLASS_NAMES[kls], 'label': CLASS_LABELS[kls],
        'confidence': conf, 'prob': {}, 'waktu_ms': durasi,
        'img_annotated': img_ann,
        'deteksi': [{'kelas': CLASS_LABELS[int(b.cls)],
                     'confidence': round(float(b.conf), 3),
                     'bbox': [round(v) for v in b.xyxy[0].tolist()]} for b in boxes],
    }
