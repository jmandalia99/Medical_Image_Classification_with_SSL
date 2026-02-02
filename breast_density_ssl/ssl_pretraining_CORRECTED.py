"""
SSL Pre-training (INBreast + CBIS-DDSM Combined) - CORRECTED VERSION
✅ Image size: 448x448 (proper resolution for mammography)
✅ Mammography-specific normalization
✅ Gentle augmentations for medical imaging
✅ Optimized for publication-quality results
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
    # Data directories
    INBREAST_DIR = "./data/JPG_INbreast_Adjusted"
    CBIS_DIR = "./data/CBIS_Processed"
    OUTPUT_DIR = "./checkpoints"

    # Training
    BATCH_SIZE = 16  # Reduced from 32 for larger images
    EPOCHS = 150     # Reduced from 200 for faster training (still good quality)
    WARMUP_EPOCHS = 10
    BASE_LR = 1.5e-4
    MIN_LR = 1e-6
    WEIGHT_DECAY = 0.05

    # Image settings - CORRECTED FOR MAMMOGRAPHY
    IMG_SIZE = 448  # ✅ Changed from 224!
    
    # Mammography-specific normalization (computed from INBreast)
    MAMMO_MEAN = [0.1778, 0.1778, 0.1778]
    MAMMO_STD = [0.2638, 0.2638, 0.2638]

    # MAE settings
    MASK_RATIO = 0.75
    PATCH_SIZE = 16

    # MoCo settings
    MOCO_DIM = 128
    MOCO_QUEUE_SIZE = 8192
    MOCO_MOMENTUM = 0.999
    MOCO_TEMPERATURE = 0.07

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 4  # Reduced to avoid I/O bottleneck

os.makedirs(SSLConfig.OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("SSL PRE-TRAINING - CORRECTED VERSION")
print("=" * 70)
print(f"Image size: {SSLConfig.IMG_SIZE}x{SSLConfig.IMG_SIZE}")
print(f"Normalization: mean={SSLConfig.MAMMO_MEAN[0]:.4f}, std={SSLConfig.MAMMO_STD[0]:.4f}")
print(f"Device: {SSLConfig.DEVICE}")
print(f"Epochs: {SSLConfig.EPOCHS}")
print(f"Batch size: {SSLConfig.BATCH_SIZE}")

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

def make_patch_mask(batch_size, img_size, patch_size, mask_ratio, device):
    assert img_size % patch_size == 0
    g = img_size // patch_size
    num_patches = g * g
    num_mask = int(mask_ratio * num_patches)

    mask = torch.zeros((batch_size, num_patches), device=device)
    for i in range(batch_size):
        idx = torch.randperm(num_patches, device=device)[:num_mask]
        mask[i, idx] = 1.0

    mask = mask.view(batch_size, 1, g, g)
    mask = mask.repeat_interleave(patch_size, dim=2).repeat_interleave(patch_size, dim=3)
    return mask

# ==================== TRANSFORMS (CORRECTED) ====================
def base_mammo_transform(img_size=448):
    """Clean transform for MAE - uses mammography normalization"""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=SSLConfig.MAMMO_MEAN, std=SSLConfig.MAMMO_STD),
    ])

def moco_transform(img_size=448):
    """Gentle augmentation for MoCo - appropriate for mammography"""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        # Less aggressive crop (0.90-1.0 instead of 0.85-1.0)
        transforms.RandomResizedCrop(img_size, scale=(0.90, 1.0),
                                     interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(5),  # Gentle rotation
        # Gentler color jitter (0.10 instead of 0.15)
        transforms.RandomApply([
            transforms.ColorJitter(brightness=0.10, contrast=0.10)
        ], p=0.3),  # Less frequent
        transforms.ToTensor(),
        transforms.Normalize(mean=SSLConfig.MAMMO_MEAN, std=SSLConfig.MAMMO_STD),
    ])

# ==================== DATASET ====================
class MammogramSSLDataset(Dataset):
    """
    mode='mae': returns clean image
    mode='moco': returns (view1, view2)
    """
    def __init__(self, image_dir, mode="mae", img_size=448):
        self.paths = []
        for ext in ["*.png", "*.jpg", "*.jpeg"]:
            self.paths.extend(list(Path(image_dir).glob(ext)))
        self.paths = sorted(self.paths)

        self.mode = mode
        self.base_t = base_mammo_transform(img_size)
        self.moco_t = moco_transform(img_size)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.mode == "mae":
            return self.base_t(img)
        v1 = self.moco_t(img)
        v2 = self.moco_t(img)
        return v1, v2

# ==================== MAE MODEL ====================
class ResNetMIM(nn.Module):
    def __init__(self, encoder_name="resnet50", img_size=448):
        super().__init__()
        self.img_size = img_size
        self.encoder = timm.create_model(encoder_name, pretrained=False, num_classes=0)

        with torch.no_grad():
            dummy = torch.randn(1, 3, img_size, img_size)
            feat = self.encoder.forward_features(dummy)
            c = feat.shape[1]

        self.decoder = nn.Sequential(
            nn.Conv2d(c, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(512, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(256, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.Upsample(size=(img_size, img_size), mode="bilinear", align_corners=False),
            nn.Conv2d(128, 3, 3, padding=1),
        )

        self.mask_token = nn.Parameter(torch.zeros(1, 3, 1, 1))
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(self, x, mask_ratio, patch_size):
        b, _, h, w = x.shape
        mask = make_patch_mask(b, h, patch_size, mask_ratio, x.device)
        x_masked = x * (1.0 - mask) + self.mask_token * mask
        feat = self.encoder.forward_features(x_masked)
        recon = self.decoder(feat)
        return recon, mask

def masked_mse(recon, target, mask):
    diff = (recon - target) ** 2
    diff = diff * mask
    denom = mask.sum() * target.shape[1] + 1e-6
    return diff.sum() / denom

def train_mae(loader, epochs):
    print("\n" + "=" * 70)
    print("TRAINING MAE (448x448, Mammography Normalization)")
    print("=" * 70)

    model = ResNetMIM("resnet50", img_size=SSLConfig.IMG_SIZE).to(SSLConfig.DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=SSLConfig.BASE_LR,
        weight_decay=SSLConfig.WEIGHT_DECAY,
        betas=(0.9, 0.95),
    )

    lr_schedule = cosine_scheduler(
        SSLConfig.BASE_LR, SSLConfig.MIN_LR, epochs, SSLConfig.WARMUP_EPOCHS
    )

    start = time.time()

    for epoch in range(epochs):
        for pg in optimizer.param_groups:
            pg["lr"] = float(lr_schedule[epoch])

        model.train()
        total = 0.0

        pbar = tqdm(loader, desc=f"MAE Epoch {epoch+1}/{epochs}")
        for x in pbar:
            x = x.to(SSLConfig.DEVICE, non_blocking=True)
            recon, mask = model(x, SSLConfig.MASK_RATIO, SSLConfig.PATCH_SIZE)
            loss = masked_mse(recon, x, mask)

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
            ckpt = os.path.join(SSLConfig.OUTPUT_DIR, f"mae_448_epoch{epoch+1}.pth")
            torch.save({"epoch": epoch + 1, "encoder_state": model.encoder.state_dict()}, ckpt)
            print(f"  ✓ Checkpoint saved: {ckpt}")

    final_path = os.path.join(SSLConfig.OUTPUT_DIR, "mae_resnet50_final.pth")
    torch.save(model.encoder.state_dict(), final_path)
    print(f"\n✓ MAE complete! Saved: {final_path}")
    return final_path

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
    print("\n" + "=" * 70)
    print("TRAINING MoCo (448x448, Mammography Normalization)")
    print("=" * 70)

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
            print(f"  ✓ Checkpoint saved: {ckpt}")

    final_path = os.path.join(SSLConfig.OUTPUT_DIR, "moco_resnet50_final.pth")
    torch.save(model.encoder_q.state_dict(), final_path)
    print(f"\n✓ MoCo complete! Saved: {final_path}")
    return final_path

# ==================== MAIN ====================
if __name__ == "__main__":
    # Check data availability
    inbreast_exists = os.path.exists(SSLConfig.INBREAST_DIR)
    cbis_exists = os.path.exists(SSLConfig.CBIS_DIR)
    
    print(f"\nData availability:")
    print(f"  INBreast: {'✓' if inbreast_exists else '✗'} {SSLConfig.INBREAST_DIR}")
    print(f"  CBIS-DDSM: {'✓' if cbis_exists else '✗'} {SSLConfig.CBIS_DIR}")
    
    if not (inbreast_exists or cbis_exists):
        print("\nERROR: No data found! Run preprocessing first.")
        exit(1)
    
    # Create datasets
    datasets_mae = []
    datasets_moco = []
    
    if inbreast_exists:
        ds_mae = MammogramSSLDataset(SSLConfig.INBREAST_DIR, mode="mae", img_size=SSLConfig.IMG_SIZE)
        ds_moco = MammogramSSLDataset(SSLConfig.INBREAST_DIR, mode="moco", img_size=SSLConfig.IMG_SIZE)
        datasets_mae.append(ds_mae)
        datasets_moco.append(ds_moco)
        print(f"  ✓ INBreast: {len(ds_mae)} images")
    
    if cbis_exists:
        ds_mae = MammogramSSLDataset(SSLConfig.CBIS_DIR, mode="mae", img_size=SSLConfig.IMG_SIZE)
        ds_moco = MammogramSSLDataset(SSLConfig.CBIS_DIR, mode="moco", img_size=SSLConfig.IMG_SIZE)
        datasets_mae.append(ds_mae)
        datasets_moco.append(ds_moco)
        print(f"  ✓ CBIS-DDSM: {len(ds_mae)} images")
    
    # Combine datasets
    combined_mae = ConcatDataset(datasets_mae)
    combined_moco = ConcatDataset(datasets_moco)
    
    print(f"\n  Total SSL images: {len(combined_mae)}")
    
    # Create dataloaders
    mae_dl = DataLoader(combined_mae, batch_size=SSLConfig.BATCH_SIZE, shuffle=True,
                        num_workers=SSLConfig.NUM_WORKERS, pin_memory=True)
    moco_dl = DataLoader(combined_moco, batch_size=SSLConfig.BATCH_SIZE, shuffle=True,
                         num_workers=SSLConfig.NUM_WORKERS, pin_memory=True)
    
    # Train
    print("\n[1/2] Training MAE...")
    mae_path = train_mae(mae_dl, SSLConfig.EPOCHS)

    print("\n[2/2] Training MoCo...")
    moco_path = train_moco(moco_dl, SSLConfig.EPOCHS)

    print("\n" + "=" * 70)
    print("✓ SSL PRE-TRAINING COMPLETE!")
    print("=" * 70)
    print(f"Settings:")
    print(f"  Image size: {SSLConfig.IMG_SIZE}x{SSLConfig.IMG_SIZE}")
    print(f"  Normalization: mean={SSLConfig.MAMMO_MEAN[0]:.4f}, std={SSLConfig.MAMMO_STD[0]:.4f}")
    print(f"  Total images: {len(combined_mae)}")
    print(f"\nSaved:")
    print(f"  MAE: {mae_path}")
    print(f"  MoCo: {moco_path}")
    print(f"\nNext: Run supervised training with matching settings!")
