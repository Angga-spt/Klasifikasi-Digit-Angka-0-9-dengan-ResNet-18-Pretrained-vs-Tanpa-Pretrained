import csv
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Subset
from torchvision.models import ResNet18_Weights, resnet18
from tqdm import tqdm

# 1. Konfigurasi Hyperparameter, Seed & Device (Bahan Tabel Metodologi Jurnal)
SEED = 42
BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 0.001
TRAIN_RATIO = 0.85
RESULTS_DIR = "results"
# Jumlah proses pemuat data; augmentasi gambar dikerjakan CPU, jadi worker lebih banyak
# membantu GPU tidak menganggur menunggu data
NUM_WORKERS = min(4, os.cpu_count() or 1)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int) -> None:
    """Mengunci random seed agar pembagian data dan hasil pelatihan reprodusibel."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Memilih perangkat komputasi terbaik yang tersedia (CUDA -> MPS -> CPU)."""
    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )


def denormalize(tensor_img: torch.Tensor) -> np.ndarray:
    """Mengembalikan tensor citra ternormalisasi ImageNet ke rentang [0, 1] untuk visualisasi."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = tensor_img.cpu() * std + mean
    return img.clamp(0, 1).permute(1, 2, 0).numpy()


def build_resnet18(weights, num_classes: int = 10) -> nn.Module:
    """Membangun model ResNet-18 (pretrained atau dari awal) untuk klasifikasi 10 digit."""
    model = resnet18(weights=weights)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)
    return model


def evaluate_epoch(model, loader, criterion, device, desc: str = "Validasi"):
    """Menjalankan evaluasi satu pass pada loader tanpa pembaruan gradien."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in tqdm(loader, desc=desc, unit="batch", leave=False, dynamic_ncols=True):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    return total_loss / total, 100.0 * correct / total


def train_and_evaluate(
    model_name: str,
    weights,
    ckpt_path: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
):
    """Melatih satu konfigurasi model, menyimpan bobot terbaik, dan mengevaluasi pada test set."""
    print(f"\n==================== {model_name} ====================")
    set_seed(SEED)
    model = build_resnet18(weights=weights, num_classes=10).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # Mixed precision (AMP) hanya aktif di GPU NVIDIA: mempercepat training & menghemat VRAM
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_epoch = 0
    start_time = time.time()

    for epoch in range(EPOCHS):
        # --- Fase Training ---
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        train_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{EPOCHS} [Train]",
            unit="batch",
            leave=False,
            dynamic_ncols=True,
        )
        for images, labels in train_bar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            train_bar.set_postfix(
                loss=f"{running_loss / total:.4f}",
                acc=f"{100.0 * correct / total:.2f}%",
            )

        train_loss = running_loss / total
        train_acc = 100.0 * correct / total

        # --- Fase Validasi ---
        val_loss, val_acc = evaluate_epoch(
            model, val_loader, criterion, device, desc=f"Epoch {epoch + 1}/{EPOCHS} [Val]"
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        tqdm.write(
            f"Epoch [{epoch + 1}/{EPOCHS}] | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%"
        )

        # Simpan model terbaik berdasarkan akurasi validasi
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), ckpt_path)

    duration_sec = time.time() - start_time

    # --- Evaluasi Akhir pada Data Test ---
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluasi Test", unit="batch", leave=False, dynamic_ncols=True):
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            confidences, predicted = probs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(confidences.cpu().numpy())

    all_preds_arr = np.array(all_preds)
    all_labels_arr = np.array(all_labels)
    all_probs_arr = np.array(all_probs)
    test_acc = 100.0 * float((all_preds_arr == all_labels_arr).mean())

    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        all_labels_arr, all_preds_arr, average="macro", zero_division=0
    )
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        all_labels_arr, all_preds_arr, average="weighted", zero_division=0
    )

    report_text = classification_report(
        all_labels_arr,
        all_preds_arr,
        target_names=[str(i) for i in range(10)],
        digits=4,
    )
    print(f"\n=== LAPORAN KLASIFIKASI: {model_name} (DATA TEST) ===")
    print(f"Test Accuracy: {test_acc:.2f}% | Waktu Training: {duration_sec:.2f} detik")
    print(report_text)

    return {
        "model_name": model_name,
        "ckpt_path": ckpt_path,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "duration_sec": duration_sec,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "test_acc": test_acc,
        "precision_macro": prec_macro * 100.0,
        "recall_macro": rec_macro * 100.0,
        "f1_macro": f1_macro * 100.0,
        "f1_weighted": f1_weighted * 100.0,
        "history": history,
        "preds": all_preds_arr,
        "labels": all_labels_arr,
        "probs": all_probs_arr,
        "cm": confusion_matrix(all_labels_arr, all_preds_arr),
        "report_text": report_text,
    }


def save_dataset_samples(dataset, out_path: str) -> None:
    """Menyimpan grid 10 contoh gambar SVHN (1 sampel per digit 0-9) untuk bagian Metode."""
    samples = {}
    for img, label in dataset:
        if label not in samples:
            samples[label] = img
        if len(samples) == 10:
            break

    fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))
    for digit, ax in enumerate(axes.flat):
        ax.imshow(denormalize(samples[digit]))
        ax.set_title(f"Digit: {digit}")
        ax.axis("off")
    plt.suptitle("Contoh Sampel Dataset SVHN (Kelas 0-9)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_training_comparison_plot(results: list, out_path: str) -> None:
    """Menyimpan grafik perbandingan Loss & Akurasi (Pretrained vs Tanpa Pretrained)."""
    epochs_range = range(1, EPOCHS + 1)
    colors = ["#1f77b4", "#d62728"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for res, color in zip(results, colors):
        label = res["model_name"]
        h = res["history"]
        axes[0].plot(epochs_range, h["train_loss"], linestyle="--", color=color, alpha=0.65, label=f"{label} (Train)")
        axes[0].plot(epochs_range, h["val_loss"], linestyle="-", color=color, linewidth=2, label=f"{label} (Val)")
        axes[1].plot(epochs_range, h["train_acc"], linestyle="--", color=color, alpha=0.65, label=f"{label} (Train)")
        axes[1].plot(epochs_range, h["val_acc"], linestyle="-", color=color, linewidth=2, label=f"{label} (Val)")

    axes[0].set_title("Perbandingan Kurva Loss Pelatihan & Validasi")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Perbandingan Kurva Akurasi Pelatihan & Validasi")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(True, linestyle=":", alpha=0.5)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrices(results: list, out_path: str) -> None:
    """Menyimpan Confusion Matrix berdampingan untuk membandingkan kedua model pada Test Set."""
    fig, axes = plt.subplots(1, len(results), figsize=(15, 6))
    if len(results) == 1:
        axes = [axes]

    for ax, res in zip(axes, results):
        sns.heatmap(
            res["cm"],
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=range(10),
            yticklabels=range(10),
            ax=ax,
        )
        ax.set_title(f"{res['model_name']}\n(Test Acc: {res['test_acc']:.2f}%)")
        ax.set_xlabel("Prediksi Model")
        ax.set_ylabel("Label Sebenarnya")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_prediction_analysis(dataset, res: dict, out_path: str) -> None:
    """Menyimpan contoh prediksi benar dan salah dari test set untuk bahan analisis Poin 8."""
    correct_idx = np.where(res["preds"] == res["labels"])[0][:5]
    wrong_idx = np.where(res["preds"] != res["labels"])[0][:5]

    fig, axes = plt.subplots(2, 5, figsize=(11, 5))
    for col, idx in enumerate(correct_idx):
        img, _ = dataset[int(idx)]
        axes[0, col].imshow(denormalize(img))
        axes[0, col].set_title(
            f"Benar: {res['preds'][idx]} ({res['probs'][idx] * 100:.1f}%)",
            color="green",
            fontsize=9,
        )
        axes[0, col].axis("off")

    for col in range(5):
        ax = axes[1, col]
        if col < len(wrong_idx):
            idx = int(wrong_idx[col])
            img, _ = dataset[idx]
            ax.imshow(denormalize(img))
            ax.set_title(
                f"Pred: {res['preds'][idx]} | Asli: {res['labels'][idx]}",
                color="red",
                fontsize=9,
            )
        ax.axis("off")

    plt.suptitle(f"Analisis Contoh Prediksi Benar (Atas) & Salah (Bawah) - {res['model_name']}", fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_tables_and_report(results: list, device: torch.device, train_count: int, val_count: int, test_count: int) -> None:
    """Menyimpan tabel perbandingan, riwayat per epoch (CSV), dan laporan lengkap (TXT)."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    summary_csv = os.path.join(RESULTS_DIR, "perbandingan_model.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Model",
            "Total Parameter",
            "Trainable Parameter",
            "Waktu Training (detik)",
            "Epoch Terbaik",
            "Best Val Acc (%)",
            "Test Acc (%)",
            "Macro Precision (%)",
            "Macro Recall (%)",
            "Macro F1-Score (%)",
            "Weighted F1-Score (%)",
        ])
        for r in results:
            writer.writerow([
                r["model_name"],
                r["total_params"],
                r["trainable_params"],
                f"{r['duration_sec']:.2f}",
                r["best_epoch"],
                f"{r['best_val_acc']:.2f}",
                f"{r['test_acc']:.2f}",
                f"{r['precision_macro']:.2f}",
                f"{r['recall_macro']:.2f}",
                f"{r['f1_macro']:.2f}",
                f"{r['f1_weighted']:.2f}",
            ])

    history_csv = os.path.join(RESULTS_DIR, "history_per_epoch.csv")
    with open(history_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Epoch", "Train Loss", "Val Loss", "Train Acc (%)", "Val Acc (%)"])
        for r in results:
            h = r["history"]
            for i in range(EPOCHS):
                writer.writerow([
                    r["model_name"],
                    i + 1,
                    f"{h['train_loss'][i]:.4f}",
                    f"{h['val_loss'][i]:.4f}",
                    f"{h['train_acc'][i]:.2f}",
                    f"{h['val_acc'][i]:.2f}",
                ])

    report_txt = os.path.join(RESULTS_DIR, "laporan_klasifikasi.txt")
    with open(report_txt, "w", encoding="utf-8") as f:
        f.write("=== RINGKASAN METODOLOGI & PARAMETER EKSPERIMEN (POIN 7) ===\n")
        f.write(f"Dataset          : SVHN (Train={train_count}, Val={val_count}, Test={test_count})\n")
        f.write(f"Split Ratio      : {int(TRAIN_RATIO * 100)}% Train / {int((1 - TRAIN_RATIO) * 100)}% Validation\n")
        f.write(f"Seed             : {SEED}\n")
        f.write(f"Device           : {device}\n")
        f.write(f"Batch Size       : {BATCH_SIZE}\n")
        f.write(f"Epochs           : {EPOCHS}\n")
        f.write(f"Optimizer        : AdamW (lr={LEARNING_RATE})\n")
        f.write("Loss Function    : CrossEntropyLoss\n")
        f.write("Input Size       : 64x64 RGB (Normalisasi ImageNet)\n")
        f.write("Augmentasi Train : RandomRotation(10), ColorJitter(brightness=0.2, contrast=0.2)\n\n")

        for r in results:
            f.write(f"=== HASIL EVALUASI TEST SET: {r['model_name']} ===\n")
            f.write(f"Checkpoint       : {r['ckpt_path']}\n")
            f.write(f"Total Parameter  : {r['total_params']:,}\n")
            f.write(f"Waktu Training   : {r['duration_sec']:.2f} detik\n")
            f.write(f"Best Val Acc     : {r['best_val_acc']:.2f}% (Epoch {r['best_epoch']})\n")
            f.write(f"Test Accuracy    : {r['test_acc']:.2f}%\n")
            f.write(r["report_text"])
            f.write("\n")


def main():
    set_seed(SEED)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = get_device()
    print(f"Menggunakan device: {device}")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True  # Pilih algoritma konvolusi tercepat untuk ukuran input tetap
        print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")
    elif torch.version.cuda is None:
        print(
            "PERINGATAN: PyTorch yang terpasang adalah versi CPU-only. Jika punya GPU NVIDIA, "
            "instal ulang PyTorch versi CUDA (lihat README bagian GPU)."
        )

    # 2. Preprocessing & Augmentasi Citra
    # ResNet membutuhkan input 3 channel (RGB) dan normalisasi standar ImageNet
    train_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.RandomRotation(10),  # Augmentasi rotasi ringan +-10 derajat
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    test_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    # 3. Memuat & Membagi Dataset (SVHN: kelas 0-9)
    # Gunakan dua instance agar train memakai augmentasi sedangkan validasi bebas augmentasi acak
    full_train_aug = torchvision.datasets.SVHN(root="./data", split="train", download=True, transform=train_transform)
    full_train_eval = torchvision.datasets.SVHN(root="./data", split="train", download=True, transform=test_transform)
    test_dataset = torchvision.datasets.SVHN(root="./data", split="test", download=True, transform=test_transform)

    total_train = len(full_train_aug)
    train_size = int(TRAIN_RATIO * total_train)
    val_size = total_train - train_size
    indices = torch.randperm(total_train, generator=torch.Generator().manual_seed(SEED)).tolist()

    train_dataset = Subset(full_train_aug, indices[:train_size])
    val_dataset = Subset(full_train_eval, indices[train_size:])

    # pin_memory mempercepat transfer CPU -> GPU; persistent_workers menghindari spawn ulang
    # worker tiap epoch (proses spawn di Windows lambat)
    loader_kwargs = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": device.type == "cuda",
        "persistent_workers": NUM_WORKERS > 0,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    save_dataset_samples(test_dataset, os.path.join(RESULTS_DIR, "contoh_sampel_dataset.png"))

    # 4. Eksperimen Perbandingan: ResNet-18 Pretrained vs Tanpa Pretrained
    experiments = [
        ("ResNet-18 (Pretrained)", ResNet18_Weights.DEFAULT, "best_resnet18_digit.pth"),
        ("ResNet-18 (Tanpa Pretrained)", None, "best_resnet18_scratch_digit.pth"),
    ]

    results = []
    for model_name, weights, ckpt_path in experiments:
        res = train_and_evaluate(
            model_name=model_name,
            weights=weights,
            ckpt_path=ckpt_path,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
        )
        results.append(res)

    # 5. Simpan Grafik & Tabel Perbandingan untuk Bahan Artikel (Poin 7 & 8)
    save_training_comparison_plot(results, "grafik_training.png")
    save_confusion_matrices(results, "confusion_matrix.png")
    save_prediction_analysis(
        test_dataset,
        results[0],
        os.path.join(RESULTS_DIR, "analisis_prediksi_pretrained.png"),
    )
    save_tables_and_report(results, device, train_size, val_size, len(test_dataset))

    print("\n=== RINGKASAN PERBANDINGAN MODEL ===")
    for r in results:
        print(
            f"{r['model_name']:<30} | Best Val Acc: {r['best_val_acc']:.2f}% | "
            f"Test Acc: {r['test_acc']:.2f}% | Macro F1: {r['f1_macro']:.2f}% | "
            f"Waktu: {r['duration_sec']:.2f}s"
        )
    print(f"File tabel & laporan tersimpan di folder '{RESULTS_DIR}/'")


if __name__ == "__main__":
    main()
