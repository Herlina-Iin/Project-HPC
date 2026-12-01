# Optimasi Inferensi CNN untuk Skrining Awal Tuberkulosis dari Rontgen Dada

Proyek mata kuliah **High Performance Computing**

Proyek ini mengukur dan mempercepat inferensi CNN (PyTorch) yang memberi skor kemungkinan TB pada citra rontgen dada, sehingga antrean ratusan sampai ribuan citra dapat diprioritaskan dengan cepat, bahkan pada perangkat terjangkau (CPU saja atau GPU NVIDIA kelas konsumen). Fokusnya adalah siklus HPC: **baseline → profiling → optimasi berbasis bottleneck → pembuktian terukur**.

> **Penafian:** sistem ini adalah prototipe pembelajaran sebagai alat bantu prioritisasi. Sistem tidak divalidasi secara klinis dan tidak ditujukan untuk diagnosis atau penggunaan klinis.

## Isi repositori

| Berkas | Fungsi |
|---|---|
| `TB_HPC_PyTorch_revisi.ipynb` | Training, evaluasi kualitas, benchmark (Eksperimen A–E), profiling, optimasi, dan Grad-CAM |
| `demo/app.py`, `demo/engine.py` | Aplikasi demo Streamlit: antrean skrining langsung, daftar prioritas, panel monitoring, mode satu citra |
| `demo/requirements.txt`, `demo/requirements-cpu.txt` | Dependensi (dengan CUDA / CPU saja) |
| `hasil/` | Keluaran notebook: bobot model, `meta_demo.json`, tabel CSV, dan grafik |

## Pendekatan

- **Dataset:** Tuberculosis (TB) Chest X-ray Database (Rahman et al., 2020): 3.500 citra normal dan 700 citra TB (versi Kaggle).
- **Split:** 70:15:15 stratified dengan seed tetap; ketidakseimbangan kelas ditangani dengan `pos_weight`.
- **Model:** CNN kecil, DenseNet121 (pra-latih ImageNet), dan ResNet-50 (pra-latih ImageNet), masing-masing fine-tuning.
- **Metrik kualitas:** recall kelas TB sebagai metrik utama, ditambah precision, F1, akurasi, dan AUC. Threshold dipilih dari validation set agar recall memenuhi target.
- **Metrik performa:** waktu penyelesaian antrean, latensi (p50/p95), throughput, speedup, parallel efficiency, RAM, VRAM, dan utilisasi.

### Eksperimen

| Kode | Pertanyaan |
|---|---|
| A | CPU 1/2/4/8 thread vs GPU CUDA |
| B | Pengaruh batch size (1, 16, 32, 64, 128) |
| C | Pengaruh kompleksitas model |
| D | Training (forward + backward) vs inference |
| E | Sebelum vs sesudah optimasi pada tiga ukuran antrean |

### Profiling dan optimasi

Profiling memakai breakdown tahap pipeline (baca/decode, preprocessing, transfer CPU→GPU, forward) dan `torch.profiler`. Optimasi yang dipertimbangkan, dipilih berdasarkan hasil profiling:

- **Pipeline data:** cache hasil resize, worker DataLoader, `pin_memory` dan transfer asinkron.
- **GPU:** mixed precision (FP16), `channels_last`, pemilihan batch size.
- **CPU:** pengaturan jumlah thread dan worker, `channels_last`, opsional `torch.compile`.

## Target kinerja

| Skenario antrean | Jumlah citra | Batas waktu |
|---|---|---|
| Kecil | 500 | ≤ 60 detik |
| Sedang | 2.000 | ≤ 3 menit |
| Besar | seluruh dataset (4.200) | ≤ 10 menit |

Target tambahan: latensi satu citra ≤ 1 detik, dan recall TB setelah optimasi turun tidak lebih dari 1 poin persentase dibanding sebelum optimasi. Angka ini adalah target awal dan dikalibrasi ulang setelah baseline terukur.

## Hasil

> Isi bagian ini setelah notebook dijalankan di perangkat asli. Cantumkan spesifikasi perangkat (`hasil/spesifikasi_perangkat.json`).

| Perangkat | Versi | Waktu antrean 500 | Waktu antrean 2.000 | Seluruh dataset | Recall TB |
|---|---|---|---|---|---|
| CPU 1 thread | baseline | – | – | – | – |
| CPU 1 thread | optimasi | – | – | – | – |
| CPU multi-thread | baseline | – | – | – | – |
| CPU multi-thread | optimasi | – | – | – | – |
| GPU | baseline | – | – | – | – |
| GPU | optimasi | – | – | – | – |

## Cara menjalankan

### 1. Notebook (Kaggle atau Colab, disarankan GPU)

- **Kaggle:** tambahkan dataset *Tuberculosis (TB) Chest X-ray Database*, aktifkan GPU, lalu *Run All*.
- **Colab:** unggah notebook, pilih runtime T4 GPU, unduh dataset dengan Kaggle API ke `/content/data`, lalu *Run all*. Simpan `OUT_DIR` ke Google Drive agar hasil tidak hilang.
- Uji cepat: set `TB_QUICK=1` (subset kecil, 1 epoch).

Keluaran tersimpan di `hasil/`: bobot `*_best.pt`, `meta_demo.json`, tabel CSV tiap eksperimen, dan grafik.

### 2. Aplikasi demo

```bash
cd demo
# Laptop dengan GPU NVIDIA: pasang PyTorch CUDA dari https://pytorch.org
# Laptop tanpa GPU NVIDIA:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-cpu.txt     # atau requirements.txt untuk versi CUDA
streamlit run app.py
```

Letakkan folder `hasil/` di samping `app.py`. Backend GPU hanya muncul bila CUDA terdeteksi.

## Fitur aplikasi demo

- Pilih folder antrean citra dan ukuran antrean, lalu mulai.
- Daftar prioritas terurut berdasarkan skor TB, terus bertambah selama antrean diproses.
- Panel monitoring: citra/detik, sisa antrean, perkiraan selesai, RAM, VRAM.
- Pemilih backend (CPU 1 thread, CPU multi-thread, GPU CUDA) dan versi (baseline atau optimasi).
- Mode satu citra dengan Grad-CAM opsional.
- Tab perbandingan: speedup sesi demo dan hasil benchmark dari notebook.

## Keterbatasan

- Prototipe pembelajaran, belum divalidasi secara klinis.
- Dataset publik dengan sumber campuran; performa pada citra dari alat lain belum diuji.
- Hasil performa bergantung pada perangkat keras yang dipakai.

## Tim

Atha Putra Fausta, Abdul Hamid Awaludin A., Herlina Iin Nur Soleha, Chelsea Natasja Jesslyne S.

## Referensi

- Rahman, T., et al. (2020). Reliable Tuberculosis Detection Using Chest X-ray with Deep Learning, Segmentation and Visualization. *IEEE Access*.
- Huang, G., et al. (2017). Densely Connected Convolutional Networks. *CVPR*.
- He, K., et al. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. *ICCV*.
- Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *NeurIPS*.
- Referensi implementasi awal: notebook Kaggle `sanphats/tuberculosis-classification-densenet121-gradcam`.