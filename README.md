# Dashboard Deteksi Mutu Telur (Streamlit)

## 1. Siapkan model
Salin 4 file hasil download Colab ke folder `models/`:
`svm_telur.pkl`, `cnn_telur.keras`, `mobilenetv2_telur.keras`, `yolov8s_telur_best.pt`
(model yang tidak ada otomatis dilewati).

## 2. Jalankan lokal
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py             # buka http://localhost:8501
```
Gunakan Python 3.10 - 3.12. Jika SVM gagal dimuat, samakan versi scikit-learn
dengan versi di Colab (`!pip show scikit-learn`, lalu `pip install scikit-learn==<versi>`).

## 3. Deploy

### A. Streamlit Community Cloud (gratis, paling mudah)
1. Buat repo GitHub, push seluruh isi folder ini (termasuk `models/`;
   file < 100 MB aman, jika lebih besar pakai Git LFS).
2. Buka https://share.streamlit.io, login GitHub, klik **Create app**.
3. Pilih repo, branch, **Main file path: `app.py`**.
4. Advanced settings, pilih Python 3.11, lalu Deploy.
Catatan: RAM gratis terbatas (~1 GB). TensorFlow + PyTorch (YOLO) sekaligus bisa
kehabisan memori. Jika crash, hapus model di `models/` yang tidak perlu
(mis. CNN) atau pakai opsi B.

### B. Hugging Face Spaces (gratis, RAM 16 GB, disarankan)
1. https://huggingface.co/new-space, SDK **Docker**, hardware CPU basic.
2. Upload semua file (Dockerfile sudah ada). Tambahkan di awal README Space:
   ```
   ---
   title: Deteksi Mutu Telur
   sdk: docker
   app_port: 8501
   ---
   ```
3. Space akan build otomatis. File model besar: upload lewat Git LFS.

### C. Docker (server/VPS sendiri)
```bash
docker build -t telur-dashboard .
docker run -p 8501:8501 telur-dashboard
```
