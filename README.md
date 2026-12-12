# Klasifikasi Digit Angka (0–9) dengan ResNet-18 (Pretrained vs Tanpa Pretrained)

Project machine learning berbasis PyTorch untuk mengklasifikasikan citra angka digit `0` sampai `9` pada dataset **SVHN (*Street View House Numbers*)** sekaligus membandingkan performa **ResNet-18 (Pretrained)** (*transfer learning* ImageNet) dan **ResNet-18 (Tanpa Pretrained)** (*training from scratch*).

---

## Struktur Project

| File / Folder | Deskripsi |
| --- | --- |
| `train_digit_resnet.py` | Skrip utama untuk mengunduh/memuat dataset SVHN, preprocessing, melatih & mengevaluasi perbandingan ResNet-18 (Pretrained vs Tanpa Pretrained), serta menghasilkan grafik dan tabel hasil. |
| `running_test.py` | Skrip inferensi untuk menguji gambar digit baru (`contoh_angka.jpg`) menggunakan bobot terlatih `best_resnet18_digit.pth`. |
| `requirements.txt` | Daftar dependensi library Python (`torch`, `torchvision`, `scikit-learn`, `matplotlib`, `seaborn`). |
| `data/` | Direktori penyimpanan dataset SVHN (`train_32x32.mat` dan `test_32x32.mat`). |
| `best_resnet18_digit.pth` | Bobot model terbaik (`state_dict`) untuk **ResNet-18 (Pretrained)** berdasarkan akurasi validasi tertinggi. |
| `best_resnet18_scratch_digit.pth` | Bobot model terbaik (`state_dict`) untuk **ResNet-18 (Tanpa Pretrained)** berdasarkan akurasi validasi tertinggi. |
| `grafik_training.png` | Grafik perbandingan *Train/Val Loss* dan *Train/Val Accuracy* kedua model per epoch (`dpi=300`). |
| `confusion_matrix.png` | Visualisasi *heatmap confusion matrix* kedua model secara berdampingan pada data uji (`dpi=300`). |
| `results/` | Folder keluaran tabel dan gambar analisis untuk bahan artikel (`perbandingan_model.csv`, `history_per_epoch.csv`, `laporan_klasifikasi.txt`, `contoh_sampel_dataset.png`, `analisis_prediksi_pretrained.png`). |

---

## Alur Kerja & Konfigurasi (`train_digit_resnet.py`)

1. **Konfigurasi, Seed & Perangkat**
   - `SEED = 42` (`set_seed`) untuk mengunci *random seed* (`random`, `numpy`, `torch`) agar pembagian data dan inisialisasi bobot reprodusibel.
   - `BATCH_SIZE = 64`
   - `EPOCHS = 10`
   - `LEARNING_RATE = 0.001`
   - `TRAIN_RATIO = 0.85` (85% Train / 15% Validation)
   - `DEVICE` dipilih otomatis berdasarkan prioritas: `cuda` (GPU NVIDIA) → `mps` (Apple Silicon) → `cpu`.

2. **Dataset & Pembagian Data (`data/`)**
   - Menggunakan `torchvision.datasets.SVHN` dengan `download=True` yang menyimpan dua file biner MATLAB (`.mat`):
     - `train_32x32.mat`: 73.257 gambar RGB berukuran `32×32` piksel (`X`: `(32, 32, 3, 73257)`, `y`: label `1`–`10` dengan `10` merepresentasikan angka `0`).
     - `test_32x32.mat`: 26.032 gambar RGB berukuran `32×32` piksel (`X`: `(32, 32, 3, 26032)`).
   - Data latih dibagi menggunakan indeks acak terkunci (`torch.randperm` dengan `SEED = 42`) dan `Subset` atas dua *instance* dataset sehingga **85% Train** memakai `train_transform` sedangkan **15% Validation** memakai `test_transform` (bebas augmentasi acak). `test_32x32.mat` digunakan sebagai **Test Set**.
   - `DataLoader` menggunakan `num_workers=2` (`shuffle=True` hanya untuk `train_loader`) dan dibungkus dalam `def main()` + guard `if __name__ == "__main__":` agar kompatibel dengan mekanisme multiprocessing `spawn` di macOS/Windows.

3. **Preprocessing & Augmentasi Citra**
   - **`train_transform`**: `Resize((64, 64))`, `RandomRotation(10)` ($\pm 10^\circ$), `ColorJitter(brightness=0.2, contrast=0.2)`, `ToTensor()`, dan `Normalize` standar ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
   - **`test_transform`**: `Resize((64, 64))`, `ToTensor()`, dan `Normalize` standar ImageNet tanpa augmentasi acak.

4. **Eksperimen Perbandingan Model & Pelatihan**
   - Membandingkan dua skenario dengan arsitektur `resnet18` dan layer akhir `model.fc` diganti menjadi `nn.Linear(num_features, 10)` untuk kelas digit `0`–`9`:
     1. **ResNet-18 (Pretrained)**: memakai bobot awal `ResNet18_Weights.DEFAULT` → disimpan ke `best_resnet18_digit.pth`.
     2. **ResNet-18 (Tanpa Pretrained)**: diinisialisasi acak (`weights=None`) → disimpan ke `best_resnet18_scratch_digit.pth`.
   - Keduanya dilatih dengan fungsi loss `nn.CrossEntropyLoss()` dan optimizer `optim.AdamW`.
   - Setiap epoch menjalankan fase training (`model.train()`) dan validasi (`evaluate_epoch` dengan `model.eval()` + `torch.no_grad()`), lalu menyimpan bobot terbaik berdasarkan `val_acc`.

5. **Evaluasi Akhir & Output Artikel (`results/`)**
   - Memuat bobot terbaik masing-masing model (`weights_only=True`) dan mengevaluasinya pada `test_loader`.
   - Menghitung dan mencetak *Test Accuracy*, *Macro Precision/Recall/F1-Score*, *Weighted F1-Score*, waktu training, jumlah parameter, serta `classification_report` (`digits=4`) per digit `0`–`9`.
   - Menyimpan output visual dan tabular:
     - `grafik_training.png` dan `confusion_matrix.png`
     - `results/contoh_sampel_dataset.png` (10 contoh digit `0`–`9` dari SVHN)
     - `results/analisis_prediksi_pretrained.png` (contoh prediksi benar dan salah pada test set)
     - `results/perbandingan_model.csv`, `results/history_per_epoch.csv`, dan `results/laporan_klasifikasi.txt`

---

## Instalasi & Cara Penggunaan

### 1. Instalasi Dependensi
Aktifkan virtual environment `.venv` lalu instal paket dari `requirements.txt`:

```bash
python3 -m venv .venv # ini buat jalanin python virtual jangan lupa jalanin ini dulu bebas ya pyton berapa ikutin lokal laptop aja biasanya python3
source .venv/bin/activate
pip install -r requirements.txt
```

### 1b. (Opsional) Training dengan GPU NVIDIA di Windows
`pip install -r requirements.txt` di Windows memasang PyTorch **versi CPU-only**. Agar training memakai GPU NVIDIA, instal ulang PyTorch versi CUDA di dalam venv:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

- GPU **RTX 50-series** (Blackwell, mis. RTX 5050) wajib memakai build **CUDA 12.8 ke atas** (`cu128`, `cu130`, ...). Build lama seperti `cu118`/`cu126` tidak mendukung GPU ini.
- Versi CUDA build PyTorch harus ≤ "CUDA Version" yang tampil di `nvidia-smi`. Perintah terbaru bisa dipilih di https://pytorch.org/get-started/locally/.

Verifikasi:
```bat
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Jika hasilnya `True` + nama GPU, skrip otomatis memakai GPU (`Menggunakan device: cuda`) beserta mixed precision (AMP).

### 2. Menjalankan Pelatihan Perbandingan (Training)
```bash
python train_digit_resnet.py
```
Saat pertama kali dijalankan (jika folder `data/` dan cache bobot ResNet-18 belum ada), skrip memerlukan koneksi internet untuk mengunduh dataset SVHN dan bobot *pretrained*. Setelah selesai, skrip menghasilkan `best_resnet18_digit.pth`, `best_resnet18_scratch_digit.pth`, `grafik_training.png`, `confusion_matrix.png`, serta seluruh file tabel dan gambar di folder `results/`.

### 3. Menguji Model dengan Gambar Baru (`running_test.py`)
1. Siapkan gambar berisi **satu digit angka** (ter-crop cukup rapat menyerupai format SVHN) dan simpan sebagai `contoh_angka.jpg` di folder utama project (atau ubah nama file pada `running_test.py`).
2. Jalankan perintah inferensi:
   ```bash
   python running_test.py
   ```
3. Skrip akan memuat `best_resnet18_digit.pth` (`map_location="cpu"`), menerapkan preprocessing yang sama dengan `test_transform`, lalu mencetak hasil prediksi beserta tingkat keyakinan (*softmax probability*):
   ```text
   Angka terdeteksi: <0-9> (Tingkat keyakinan: <persen>%)
   ```

Jika ingin menguji cepat menggunakan salah satu gambar dari `data/test_32x32.mat`:
```bash
python -c "import scipy.io as sio; from PIL import Image; d=sio.loadmat('data/test_32x32.mat'); print('Label asli:', d['y'][0][0]%10); Image.fromarray(d['X'][:,:,:,0]).save('contoh_angka.jpg')" && .venv/bin/python running_test.py
```

---

## Catatan Teknis
- Kedua eksperimen menggunakan `SEED = 42` dan split indeks data latih/validasi yang identik (`val_dataset` sudah memakai `test_transform` tanpa augmentasi acak) agar perbandingan antara ResNet-18 *Pretrained* dan *Tanpa Pretrained* konsisten.
- Model dilatih pada crop satu angka per gambar (`0`–`9`), sehingga tidak dirancang untuk membaca beberapa digit sekaligus dalam satu foto tanpa tahap pemotongan/deteksi objek terlebih dahulu.

---

# pengecekan dataset berbentuk gambar contoh beberapa dari dataset nya di folder data
```python
python -c "
import scipy.io as sio, matplotlib.pyplot as plt
d = sio.loadmat('data/train_32x32.mat')
X, y = d['X'], d['y']
fig, axes = plt.subplots(3, 4, figsize=(8, 6))
for i, ax in enumerate(axes.flat):
    ax.imshow(X[:, :, :, i])
    ax.set_title(f'Label: {y[i][0] % 10}')
    ax.axis('off')
plt.tight_layout()
plt.show()
"
```
