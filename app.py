from collections import Counter
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import Image

from utils import (CLASS_COLORS, CLASS_LABELS, CLASS_NAMES, muat_keras,
                   muat_svm, muat_yolo, pil_ke_bgr, prediksi_keras,
                   prediksi_svm, prediksi_yolo)

matplotlib.use('Agg')

st.set_page_config(page_title='Deteksi Mutu Telur', page_icon='🥚',
                   layout='wide', initial_sidebar_state='expanded')

st.markdown("""
<style>
.kartu {border-radius:12px;padding:1rem 1.4rem;margin-bottom:.4rem;
        border-left:5px solid;background:rgba(128,128,128,.08)}
.kartu .nm {font-size:.8rem;opacity:.7}
.kartu .lb {font-size:1.9rem;font-weight:700}
.kartu .cf {font-size:1rem;opacity:.8}
</style>""", unsafe_allow_html=True)

MODEL_DIR = Path(__file__).parent / 'models'
FILE_MODEL = {
    'SVM (HOG)':        'svm_telur.pkl',
    'CNN dari nol':     'cnn_telur.keras',
    'MobileNetV2 (TL)': 'mobilenetv2_telur.keras',
    'YOLOv8s':          'yolov8s_telur_best.pt',
}
tersedia = [n for n, f in FILE_MODEL.items() if (MODEL_DIR / f).exists()]


@st.cache_resource(show_spinner='Memuat SVM ...')
def load_svm():
    return muat_svm(MODEL_DIR / FILE_MODEL['SVM (HOG)'])


@st.cache_resource(show_spinner='Memuat CNN ...')
def load_cnn():
    return muat_keras(MODEL_DIR / FILE_MODEL['CNN dari nol'])


@st.cache_resource(show_spinner='Memuat MobileNetV2 ...')
def load_mobilenet():
    return muat_keras(MODEL_DIR / FILE_MODEL['MobileNetV2 (TL)'])


@st.cache_resource(show_spinner='Memuat YOLOv8s ...')
def load_yolo():
    return muat_yolo(MODEL_DIR / FILE_MODEL['YOLOv8s'])


def jalankan(nama, img_bgr, conf):
    if nama == 'SVM (HOG)':
        return prediksi_svm(load_svm(), img_bgr)
    if nama == 'CNN dari nol':
        return prediksi_keras(load_cnn(), img_bgr, nama)
    if nama == 'MobileNetV2 (TL)':
        return prediksi_keras(load_mobilenet(), img_bgr, nama)
    return prediksi_yolo(load_yolo(), img_bgr, conf)


# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('## ⚙️ Pengaturan')
    if not tersedia:
        st.error('Folder `models/` kosong. Salin file model dari Colab (lihat models/README.txt).')
    model_dipilih = st.multiselect('Model yang digunakan', tersedia, default=tersedia)
    conf_thresh = st.slider('Confidence threshold (YOLO)', 0.05, 0.9, 0.25, 0.05)
    st.divider()
    st.markdown("""
**Referensi mutu (SNI 3926:2023):**
- 🟢 **Mutu I** — kantung udara < 0.5 cm
- 🔵 **Mutu II** — kantung udara 0.5–0.9 cm
- 🔴 **Mutu III** — kantung udara ≥ 1 cm
""")

st.title('🥚 Deteksi Mutu Telur Ayam Konsumsi')
st.caption('SVM · CNN · MobileNetV2 · YOLOv8s — SNI 3926:2023')

tab_deteksi, tab_banding, tab_tentang = st.tabs(
    ['🔍 Deteksi', '📊 Perbandingan Model', 'ℹ️ Tentang'])

# ── Tab Deteksi ─────────────────────────────────────────────────────────────
with tab_deteksi:
    col_up, col_hasil = st.columns([1, 1.6], gap='large')
    hasil_semua = {}

    with col_up:
        st.markdown('### 📤 Upload Gambar Telur')
        file_upload = st.file_uploader('JPG / PNG', type=['jpg', 'jpeg', 'png'],
                                       label_visibility='collapsed')
        if file_upload:
            pil_img = Image.open(file_upload)
            st.image(pil_img, caption=file_upload.name, width='stretch')
            st.caption(f'Ukuran asli: {pil_img.size[0]} × {pil_img.size[1]} px')

    with col_hasil:
        if not file_upload:
            st.info('⬅️ Upload gambar telur untuk memulai deteksi.')
        elif not model_dipilih:
            st.warning('Pilih minimal satu model di sidebar.')
        else:
            img_bgr = pil_ke_bgr(pil_img)
            with st.spinner('Menjalankan inferensi ...'):
                for nama in model_dipilih:
                    hasil_semua[nama] = jalankan(nama, img_bgr, conf_thresh)

            st.markdown('### 🎯 Hasil Prediksi')
            for nama, h in hasil_semua.items():
                warna = CLASS_COLORS.get(h['kelas'], '#999')
                st.markdown(f"""
<div class="kartu" style="border-color:{warna}">
  <div class="nm">{nama}</div>
  <div class="lb" style="color:{warna}">{h['label']}</div>
  <div class="cf">Confidence <b>{h['confidence']:.1%}</b> · ⏱ {h['waktu_ms']} ms</div>
</div>""", unsafe_allow_html=True)
                for c_name, p in h['prob'].items():
                    a, b = st.columns([2, 5])
                    a.caption(CLASS_LABELS[CLASS_NAMES.index(c_name)])
                    b.progress(float(p), text=f'{p:.1%}')

            if 'YOLOv8s' in hasil_semua:
                hy = hasil_semua['YOLOv8s']
                st.markdown('#### 📦 Deteksi YOLO')
                st.image(cv2.cvtColor(hy['img_annotated'], cv2.COLOR_BGR2RGB),
                         width='stretch')
                if hy['deteksi']:
                    df = pd.DataFrame(hy['deteksi'])
                    df.index += 1
                    st.dataframe(df, width='stretch')
                else:
                    st.warning('Tidak ada objek terdeteksi di atas threshold.')

    st.session_state['hasil_semua'] = hasil_semua

# ── Tab Perbandingan ────────────────────────────────────────────────────────
with tab_banding:
    hasil = st.session_state.get('hasil_semua') or {}
    if not hasil:
        st.info('Jalankan deteksi di tab 🔍 terlebih dahulu.')
    else:
        st.markdown('### 📊 Perbandingan Hasil Semua Model')
        df = pd.DataFrame([{'Model': n, 'Prediksi': h['label'],
                            'Confidence': f"{h['confidence']:.1%}",
                            'Waktu (ms)': h['waktu_ms']} for n, h in hasil.items()])
        st.dataframe(df.set_index('Model'), width='stretch')

        fig, ax = plt.subplots(figsize=(8, 3.2))
        bars = ax.barh(list(hasil), [h['confidence'] for h in hasil.values()],
                       color=[CLASS_COLORS.get(h['kelas'], '#aaa') for h in hasil.values()],
                       height=0.5)
        ax.bar_label(bars, labels=[f"{h['confidence']:.1%}" for h in hasil.values()],
                     padding=4)
        ax.set_xlim(0, 1.15)
        ax.invert_yaxis()
        ax.set_title('Confidence tiap model', fontweight='bold')
        ax.spines[['top', 'right']].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        vote = Counter(h['label'] for h in hasil.values() if h['kelas'])
        if vote:
            menang, n = vote.most_common(1)[0]
            seri = [k for k, v in vote.items() if v == n]
            st.markdown('#### 🗳️ Majority Vote')
            if len(seri) > 1:
                st.warning(f"Suara seri antara {', '.join(seri)} ({n}× masing-masing).")
            else:
                st.success(f'**{menang}** — {n} dari {sum(vote.values())} model')
            st.caption(', '.join(f'{k}: {v}×' for k, v in vote.items()))

# ── Tab Tentang ─────────────────────────────────────────────────────────────
with tab_tentang:
    st.markdown("""
### Tentang Sistem
Deteksi mutu telur ayam konsumsi (Mutu I/II/III, SNI 3926:2023) dengan empat pendekatan:

| Model | Pendekatan | Tugas |
|---|---|---|
| **SVM (HOG)** | ML klasik | Klasifikasi |
| **CNN dari nol** | Deep learning | Klasifikasi |
| **MobileNetV2** | Transfer learning (ImageNet) | Klasifikasi |
| **YOLOv8s** | Transfer learning (COCO) | Deteksi + klasifikasi |

**Catatan:** satu telur per gambar, pencahayaan cukup. Label YOLO dilatih dengan
bounding box satu gambar penuh (tanpa anotasi manual), sehingga YOLO di sini
berperan sebagai klasifier berbasis detektor.
""")
