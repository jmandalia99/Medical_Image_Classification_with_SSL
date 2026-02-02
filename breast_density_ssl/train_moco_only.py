"""
SSL Pre-training - MoCo ONLY (448x448 + Mammography Normalization)
Run this on GPU 1
"""

import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset

import torchvision.transforms as transforms
import timm
from tqdm import tqdm

# ==================== CONFIG ====================
class SSLConfig:
    INBREAST_DIR = "./data/JPG_INbreast_Adjusted"
    CBIS_DIR = "./data/CBIS_Processed"
    OUTPUT_DIR = "./checkpoints"

    BATCH_SIZE = 16
    EPOCHS = 150
    WARMUP_EPOCHS = 10
    BASE_LR = 1.5e-4
    MIN_LR = 1e-6
    WEIGHT_DECAY = 0.05

    IMG_SIZE = 448
    MAMMO_MEAN = [0.1778, 0.1778, 0.1778]
    MAMMO_STD = [0.2638, 0.2638, 0.2638]

    MOCO_DIM = 128
    MOCO_QUEUE_SIZE = 8192
    MOCO_MOMENTUM = 0.999
    MOCO_TEMPERATURE = 0.07

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 4

os.makedirs(SSLConfig.OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("MoCo PRE-TRAINING (448x448 + Mammography Normalization)")
print("=" * 70)

# ==================== UTILS ====================
def cosine_scheduler(base_value, final_value, epochs, warmup_epochs=0):
    if warmup_epochs > 0:
        warmup = np.linspace(0.0, base_value, warmup_epochs, dtype=np.float32)
    else:
        warmup = np.array([], dtype=np.float32)
    iters = np.arange(epochs - warmup_epochs)
    cosine = final_value + 0.5 * (base_value - final_value) * (
        1.0 + np.cos(np.pi * iters / max(1, len(iters)))
    )
    return np.concatenate([warmup, cosine]).astype(np.float32)

# ==================== TRANSFORMS ====================
def moco_transform(img_size=448):
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.RandomResizedCrop(img_size, scale=(0.90, 1.0),
                                     interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(5),
        transforms.RandomApply([
            transforms.ColorJitter(brightness=0.10, contrast=0.10)
        ], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=SSLConfig.MAMMO_MEAN, std=SSLConfig.MAMMO_STD),
    ])

# ==================== DATASET ====================
class MammogramSSLDataset(Dataset):
    def __init__(self, image_dir, img_size=448):
        self.paths = []
        for ext in ["*.png", "*.jpg", "*.jpeg"]:
            self.paths.extend(list(Path(image_dir).glob(ext)))
        self.paths = sorted(self.paths)
        self.transform = moco_transform(img_size)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        v1 = self.transform(img)
        v2 = self.transform(img)
        return v1, v2

# ==================== MOCO MODEL ====================
class MoCo(nn.Module):
    def __init__(self, dim=128, K=8192, m=0.999, T=0.07):
        super().__init__()
        self.K = K
        self.m = m
        self.T = T

        self.encoder_q = timm.create_model("resnet50", pretrained=False, num_classes=0)
        self.encoder_k = timm.create_model("resnet50", pretrained=False, num_classes=0)

        with torch.no_grad():
            feat_dim = self.encoder_q(torch.randn(1, 3, SSLConfig.IMG_SIZE, SSLConfig.IMG_SIZE)).shape[1]

        self.projector_q = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, dim),
        )
        self.projector_k = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, dim),
        )

        for pq, pk in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            pk.data.copy_(pq.data)
            pk.requires_grad = False
        for pq, pk in zip(self.projector_q.parameters(), self.projector_k.parameters()):
            pk.data.copy_(pq.data)
            pk.requires_grad = False

        self.register_buffer("queue", torch.randn(dim, K))
        self.queue = F.normalize(self.queue, dim=0)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update(self):
        for pq, pk in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            pk.data = pk.data * self.m + pq.data * (1.0 - self.m)
        for pq, pk in zip(self.projector_q.parameters(), self.projector_k.parameters()):
            pk.data = pk.data * self.m + pq.data * (1.0 - self.m)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        bs = keys.shape[0]
        ptr = int(self.queue_ptr)
        if ptr + bs > self.K:
            rem = self.K - ptr
            self.queue[:, ptr:] = keys[:rem].T
            self.queue[:, :bs - rem] = keys[rem:].T
            ptr = bs - rem
        else:
            self.queue[:, ptr:ptr + bs] = keys.T
            ptr = (ptr + bs) % self.K
        self.queue_ptr[0] = ptr

    def forward(self, x1, x2):
        q = self.projector_q(self.encoder_q(x1))
        q = F.normalize(q, dim=1)

        with torch.no_grad():
            self._momentum_update()
            k = self.projector_k(self.encoder_k(x2))
            k = F.normalize(k, dim=1)

        l_pos = torch.einsum("nc,nc->n", [q, k]).unsqueeze(-1)
        l_neg = torch.einsum("nc,ck->nk", [q, self.queue.clone().detach()])
        logits = torch.cat([l_pos, l_neg], dim=1) / self.T
        labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)

        self._dequeue_and_enqueue(k)
        return logits, labels

def train_moco(loader, epochs):
    print("\nTraining MoCo...")
    model = MoCo(
        dim=SSLConfig.MOCO_DIM,
        K=SSLConfig.MOCO_QUEUE_SIZE,
        m=SSLConfig.MOCO_MOMENTUM,
        T=SSLConfig.MOCO_TEMPERATURE,
    ).to(SSLConfig.DEVICE)

    base_lr = SSLConfig.BASE_LR * 10.0
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=base_lr,
        momentum=0.9,
        weight_decay=SSLConfig.WEIGHT_DECAY,
    )

    lr_schedule = cosine_scheduler(
        base_lr, SSLConfig.MIN_LR * 10.0, epochs, SSLConfig.WARMUP_EPOCHS
    )

    criterion = nn.CrossEntropyLoss()
    start = time.time()

    for epoch in range(epochs):
        for pg in optimizer.param_groups:
            pg["lr"] = float(lr_schedule[epoch])

        model.train()
        total = 0.0

        pbar = tqdm(loader, desc=f"MoCo Epoch {epoch+1}/{epochs}")
        for x1, x2 in pbar:
            x1 = x1.to(SSLConfig.DEVICE, non_blocking=True)
            x2 = x2.to(SSLConfig.DEVICE, non_blocking=True)

            logits, labels = model(x1, x2)
            loss = criterion(logits, labels)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr_schedule[epoch]:.6f}")

        avg = total / max(1, len(loader))
        mins = (time.time() - start) / 60.0
        print(f"  Epoch {epoch+1:03d} | Loss {avg:.4f} | LR {lr_schedule[epoch]:.6f} | {mins:.1f}min")

        if (epoch + 1) % 50 == 0:
            ckpt = os.path.join(SSLConfig.OUTPUT_DIR, f"moco_448_epoch{epoch+1}.pth")
            torch.save({"epoch": epoch + 1, "encoder_state": model.encoder_q.state_dict()}, ckpt)
            print(f"  ✓ Checkpoint: {ckpt}")

    final_path = os.path.join(SSLConfig.OUTPUT_DIR, "moco_resnet50_final.pth")
    torch.save(model.encoder_q.state_dict(), final_path)
    print(f"\n✓ MoCo COMPLETE! Saved: {final_path}")
    return final_path

# ==================== MAIN ====================
if __name__ == "__main__":
    inbreast_exists = os.path.exists(SSLConfig.INBREAST_DIR)
    cbis_exists = os.path.exists(SSLConfig.CBIS_DIR)
    
    datasets = []
    if inbreast_exists:
        ds = MammogramSSLDataset(SSLConfig.INBREAST_DIR, img_size=SSLConfig.IMG_SIZE)
        datasets.append(ds)
        print(f"✓ INBreast: {len(ds)} images")
    
    if cbis_exists:
        ds = MammogramSSLDataset(SSLConfig.CBIS_DIR, img_size=SSLConfig.IMG_SIZE)
        datasets.append(ds)
        print(f"✓ CBIS-DDSM: {len(ds)} images")
    
    combined = ConcatDataset(datasets)
    print(f"Total: {len(combined)} images")
    
    loader = DataLoader(combined, batch_size=SSLConfig.BATCH_SIZE, shuffle=True,
                       num_workers=SSLConfig.NUM_WORKERS, pin_memory=True)
    
    train_moco(loader, SSLConfig.EPOCHS)
