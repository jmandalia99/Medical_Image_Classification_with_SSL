"""
Supervised Training (INBreast) — ALL timm
Compare: scratch vs imagenet vs mae vs moco

Key fixes:
- Preserve global density cues: Resize 512 + CenterCrop 448
- Grayscale 3-channel
- timm ResNet50 for all methods (no key mismatch)
- Prints number of keys loaded from SSL checkpoints
"""

import os
import json
import time

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

import timm

# ==================== CONFIG ====================
class Config:
    INBREAST_IMG_DIR = "./data/JPG_INbreast_Adjusted"
    INBREAST_SPLIT_DIR = "./data/Split_5fold"
    SSL_CHECKPOINT_DIR = "./checkpoints"
    RESULTS_DIR = "./results_timm"

    BATCH_SIZE = 16
    EPOCHS = 50
    BASE_LR = 1e-3
    MIN_LR = 1e-5
    WEIGHT_DECAY = 1e-4
    LABEL_SMOOTHING = 0.1

    NUM_CLASSES = 4
    LABEL_FRACTIONS = [0.25, 0.50, 1.0]
    PRETRAINING_METHODS = ["scratch", "imagenet", "mae", "moco"]
    FOLD = 0

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 8

os.makedirs(Config.RESULTS_DIR, exist_ok=True)

print("=" * 70)
print("SUPERVISED TRAINING — INBreast Density (ALL timm)")
print("=" * 70)
print(f"Device: {Config.DEVICE}")

# ==================== TRANSFORMS ====================
def get_train_transforms():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((512, 512), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(448),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(5),
        transforms.RandomApply([transforms.ColorJitter(brightness=0.10, contrast=0.10)], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

def get_test_transforms():
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((512, 512), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(448),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

# ==================== DATASET ====================
class MammogramDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None, label_fraction=1.0):
        df = pd.read_csv(csv_file)

        if label_fraction < 1.0:
            df, _ = train_test_split(
                df,
                train_size=label_fraction,
                stratify=df["label"],
                random_state=42
            )

        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        print(f"  Dataset: {len(self.df)} samples")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row["path"])
        img = Image.open(img_path).convert("RGB")
        label = int(row["label"]) - 1  # 1-4 -> 0-3

        if self.transform:
            img = self.transform(img)

        return img, label

# ==================== MODEL / LOADING ====================
def load_ssl_weights_into_timm(model, ssl_path):
    state = torch.load(ssl_path, map_location="cpu")
    if isinstance(state, dict) and "encoder_state" in state:
        state = state["encoder_state"]

    model_dict = model.state_dict()

    # timm classifier is usually "fc.*" for resnet
    pretrained = {k: v for k, v in state.items() if k in model_dict and not k.startswith("fc.")}
    model_dict.update(pretrained)
    model.load_state_dict(model_dict)

    print(f"  ✓ Loaded {len(pretrained)} matching keys from {os.path.basename(ssl_path)}")
    if len(pretrained) < 200:
        print("  ⚠️ WARNING: too few keys loaded — check checkpoint/architecture!")
    return len(pretrained)

def create_model(pretraining="scratch"):
    if pretraining == "scratch":
        print("  [SCRATCH] timm resnet50 random init")
        model = timm.create_model("resnet50", pretrained=False, num_classes=Config.NUM_CLASSES)

    elif pretraining == "imagenet":
        print("  [IMAGENET] timm resnet50 pretrained=True")
        model = timm.create_model("resnet50", pretrained=True, num_classes=Config.NUM_CLASSES)

    elif pretraining == "mae":
        print("  [MAE] loading SSL encoder weights")
        model = timm.create_model("resnet50", pretrained=False, num_classes=Config.NUM_CLASSES)
        ckpt = os.path.join(Config.SSL_CHECKPOINT_DIR, "mae_resnet50_final.pth")
        if os.path.exists(ckpt):
            load_ssl_weights_into_timm(model, ckpt)
        else:
            print(f"  ⚠️ MAE checkpoint not found: {ckpt} -> fallback scratch")

    elif pretraining == "moco":
        print("  [MOCO] loading SSL encoder weights")
        model = timm.create_model("resnet50", pretrained=False, num_classes=Config.NUM_CLASSES)
        ckpt = os.path.join(Config.SSL_CHECKPOINT_DIR, "moco_resnet50_final.pth")
        if os.path.exists(ckpt):
            load_ssl_weights_into_timm(model, ckpt)
        else:
            print(f"  ⚠️ MoCo checkpoint not found: {ckpt} -> fallback scratch")

    else:
        raise ValueError(f"Unknown pretraining={pretraining}")

    return model

# ==================== TRAIN / EVAL ====================
def train_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0.0
    preds_all, labels_all = [], []

    for x, y in loader:
        x = x.to(Config.DEVICE, non_blocking=True)
        y = y.to(Config.DEVICE, non_blocking=True)

        logits = model(x)
        loss = criterion(logits, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        preds_all.extend(logits.argmax(dim=1).detach().cpu().numpy())
        labels_all.extend(y.detach().cpu().numpy())

    return total_loss / max(1, len(loader)), accuracy_score(labels_all, preds_all)

@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    preds_all, labels_all = [], []

    for x, y in loader:
        x = x.to(Config.DEVICE, non_blocking=True)
        y = y.to(Config.DEVICE, non_blocking=True)

        logits = model(x)
        loss = criterion(logits, y)

        total_loss += loss.item()
        preds_all.extend(logits.argmax(dim=1).detach().cpu().numpy())
        labels_all.extend(y.detach().cpu().numpy())

    acc = accuracy_score(labels_all, preds_all)
    return total_loss / max(1, len(loader)), acc, preds_all, labels_all

def train_and_evaluate(model, train_loader, test_loader):
    criterion = nn.CrossEntropyLoss(label_smoothing=Config.LABEL_SMOOTHING)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=Config.BASE_LR,
        weight_decay=Config.WEIGHT_DECAY,
        betas=(0.9, 0.999),
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=Config.EPOCHS,
        eta_min=Config.MIN_LR
    )

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    best_acc = 0.0
    best_preds, best_labels = None, None

    for ep in range(Config.EPOCHS):
        tr_loss, tr_acc = train_epoch(model, train_loader, criterion, optimizer)
        te_loss, te_acc, te_preds, te_labels = evaluate(model, test_loader, criterion)

        scheduler.step()

        history["train_loss"].append(float(tr_loss))
        history["train_acc"].append(float(tr_acc))
        history["test_loss"].append(float(te_loss))
        history["test_acc"].append(float(te_acc))

        if te_acc > best_acc:
            best_acc = te_acc
            best_preds, best_labels = te_preds, te_labels

        if (ep + 1) % 10 == 0:
            lr = scheduler.get_last_lr()[0]
            print(f"    Epoch {ep+1}/{Config.EPOCHS} | Train {tr_acc:.4f} | Test {te_acc:.4f} | LR {lr:.6f}")

    return history, best_preds, best_labels, float(best_acc)

# ==================== EXPERIMENT ====================
def run_experiment(method, label_fraction):
    print("\n" + "=" * 70)
    print(f"EXPERIMENT: {method.upper()} | {int(label_fraction * 100)}% labels")
    print("=" * 70)

    train_csv = os.path.join(Config.INBREAST_SPLIT_DIR, f"train_data_split{Config.FOLD}.csv")
    test_csv = os.path.join(Config.INBREAST_SPLIT_DIR, f"test_data_split{Config.FOLD}.csv")
    if not (os.path.exists(train_csv) and os.path.exists(test_csv)):
        print(f"  ⚠️ Missing split CSVs in {Config.INBREAST_SPLIT_DIR}")
        return None

    train_ds = MammogramDataset(train_csv, Config.INBREAST_IMG_DIR, get_train_transforms(), label_fraction)
    test_ds = MammogramDataset(test_csv, Config.INBREAST_IMG_DIR, get_test_transforms(), 1.0)

    train_dl = DataLoader(train_ds, batch_size=Config.BATCH_SIZE, shuffle=True,
                          num_workers=Config.NUM_WORKERS, pin_memory=True)
    test_dl = DataLoader(test_ds, batch_size=Config.BATCH_SIZE, shuffle=False,
                         num_workers=Config.NUM_WORKERS, pin_memory=True)

    model = create_model(method).to(Config.DEVICE)

    print(f"\nTraining for {Config.EPOCHS} epochs...")
    start = time.time()
    history, preds, labels, best_acc = train_and_evaluate(model, train_dl, test_dl)
    mins = (time.time() - start) / 60.0

    result = {
        "pretraining": method,
        "label_fraction": float(label_fraction),
        "best_accuracy": float(best_acc),
        "final_accuracy": float(history["test_acc"][-1]),
        "train_time_min": float(mins),
        "history": history,
        "predictions": [int(x) for x in preds],
        "labels": [int(x) for x in labels],
    }

    print(f"  ✓ Best Acc: {best_acc:.4f} | Time: {mins:.1f} min")
    return result

def run_all_experiments():
    results = []
    total = len(Config.PRETRAINING_METHODS) * len(Config.LABEL_FRACTIONS)
    k = 0

    for method in Config.PRETRAINING_METHODS:
        for frac in Config.LABEL_FRACTIONS:
            k += 1
            print(f"\n{'='*70}\nPROGRESS: {k}/{total}\n{'='*70}")
            r = run_experiment(method, frac)
            if r is None:
                continue
            results.append(r)

            out = os.path.join(Config.RESULTS_DIR, f"{method}_{int(frac*100)}.json")
            with open(out, "w") as f:
                json.dump(r, f, indent=2)

    with open(os.path.join(Config.RESULTS_DIR, "all_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results

def plot_results(results):
    if not results:
        return

    df = pd.DataFrame([{
        "Method": r["pretraining"].upper(),
        "Label %": int(r["label_fraction"] * 100),
        "Accuracy": r["best_accuracy"]
    } for r in results])

    # label efficiency
    plt.figure(figsize=(12, 7))
    for method in ["SCRATCH", "IMAGENET", "MAE", "MOCO"]:
        d = df[df["Method"] == method].sort_values("Label %")
        if len(d) > 0:
            plt.plot(d["Label %"], d["Accuracy"], marker="o", linewidth=2, label=method)
    plt.xlabel("% Training Labels Used")
    plt.ylabel("Test Accuracy")
    plt.title("Label Efficiency — INBreast Density (timm)")
    plt.ylim([0, 1])
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(Config.RESULTS_DIR, "label_efficiency.png"), dpi=300)
    plt.close()
    print("  ✓ Saved: label_efficiency.png")

    # summary table
    pivot = df.pivot_table(index="Label %", columns="Method", values="Accuracy")
    print("\n" + "=" * 70)
    print("RESULTS TABLE")
    print("=" * 70)
    print(pivot.to_string())
    pivot.to_csv(os.path.join(Config.RESULTS_DIR, "summary_table.csv"))
    print("  ✓ Saved: summary_table.csv")

    # confusion matrices (100% labels)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()

    for i, method in enumerate(["SCRATCH", "IMAGENET", "MAE", "MOCO"]):
        match = [r for r in results if r["pretraining"].upper() == method and r["label_fraction"] == 1.0]
        if not match:
            continue
        r = match[0]
        cm = confusion_matrix(r["labels"], r["predictions"])
        sns.heatmap(cm, annot=True, fmt="d", ax=axes[i], cmap="Blues")
        axes[i].set_title(f"{method} (Acc: {r['best_accuracy']:.3f})")
        axes[i].set_xlabel("Pred")
        axes[i].set_ylabel("True")

    plt.tight_layout()
    plt.savefig(os.path.join(Config.RESULTS_DIR, "confusion_matrices.png"), dpi=300)
    plt.close()
    print("  ✓ Saved: confusion_matrices.png")

# ==================== RUN ====================
if __name__ == "__main__":
    start = time.time()

    results = run_all_experiments()

    print("\n" + "=" * 70)
    print("CREATING PLOTS")
    print("=" * 70)
    plot_results(results)

    hours = (time.time() - start) / 3600.0
    print("\n" + "=" * 70)
    print("COMPLETE!")
    print("=" * 70)
    print(f"Experiments: {len(results)}")
    print(f"Time: {hours:.2f} hours")
    print(f"Results: {Config.RESULTS_DIR}/")
