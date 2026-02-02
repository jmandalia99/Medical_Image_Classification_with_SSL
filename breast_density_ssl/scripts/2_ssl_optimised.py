"""
SSL Pre-training (INBreast) — ALL timm
- MAE-style Masked Image Modeling (true patch masking in pixel space)
- MoCo v2 (timm ResNet50 encoders)

Outputs:
  ./checkpoints/mae_resnet50_final.pth
  ./checkpoints/moco_resnet50_final.pth
"""

import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import torchvision.transforms as transforms
import timm
from tqdm import tqdm

# ==================== CONFIG ====================
class SSLConfig:
    INBREAST_DIR = "./data/JPG_INbreast_Adjusted"
    OUTPUT_DIR = "./checkpoints"

    # Training
    BATCH_SIZE = 32
    EPOCHS = 200
    WARMUP_EPOCHS = 10
    BASE_LR = 1.5e-4
    MIN_LR = 1e-6
    WEIGHT_DECAY = 0.05

    # MAE-style masked modeling
    IMG_SIZE = 224
    MASK_RATIO = 0.75
    PATCH_SIZE = 16  # mask 16x16 patches

    # MoCo
    MOCO_DIM = 128
    MOCO_QUEUE_SIZE = 4096
    MOCO_MOMENTUM = 0.999
    MOCO_TEMPERATURE = 0.07

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 8

os.makedirs(SSLConfig.OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("SSL PRE-TRAINING (INBreast) — ALL timm (MAE-style MIM + MoCo)")
print("=" * 70)
print(f"Device: {SSLConfig.DEVICE}")
print(f"Epochs: {SSLConfig.EPOCHS} (warmup {SSLConfig.WARMUP_EPOCHS})")
print(f"Batch size: {SSLConfig.BATCH_SIZE}")
print(f"Mask ratio: {SSLConfig.MASK_RATIO} | Patch size: {SSLConfig.PATCH_SIZE}")
print(f"MoCo queue: {SSLConfig.MOCO_QUEUE_SIZE}")

# ==================== UTILS ====================
def cosine_scheduler(base_value, final_value, epochs, warmup_epochs=0):
    """Epoch-level cosine LR schedule with warmup."""
    if warmup_epochs > 0:
        warmup = np.linspace(0.0, base_value, warmup_epochs, dtype=np.float32)
    else:
        warmup = np.array([], dtype=np.float32)

    iters = np.arange(epochs - warmup_epochs)
    cosine = final_value + 0.5 * (base_value - final_value) * (
        1.0 + np.cos(np.pi * iters / max(1, len(iters)))
    )
    cosine = cosine.astype(np.float32)
    return np.concatenate([warmup, cosine]).astype(np.float32)

def make_patch_mask(batch_size, img_size, patch_size, mask_ratio, device):
    """
    Returns mask (B,1,H,W) with 1=masked pixels, constant within patch_size blocks.
    """
    assert img_size % patch_size == 0, "IMG_SIZE must be divisible by PATCH_SIZE"
    g = img_size // patch_size
    num_patches = g * g
    num_mask = int(mask_ratio * num_patches)

    mask = torch.zeros((batch_size, num_patches), device=device)
    for i in range(batch_size):
        idx = torch.randperm(num_patches, device=device)[:num_mask]
        mask[i, idx] = 1.0

    mask = mask.view(batch_size, 1, g, g)
    mask = mask.repeat_interleave(patch_size, dim=2).repeat_interleave(patch_size, dim=3)
    return mask  # (B,1,H,W)

# ==================== TRANSFORMS ====================
def base_mammo_transform(img_size=224):
    """Deterministic transform for MAE target (reconstruct clean image)."""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

def moco_transform(img_size=224):
    """Mammography-friendly augmentations for contrastive learning."""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0),
                                     interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(5),
        transforms.RandomApply([transforms.ColorJitter(brightness=0.15, contrast=0.15)], p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

# ==================== DATASET ====================
class INBreastSSLDataset(Dataset):
    """
    mode='mae': returns x_clean
    mode='moco': returns (view1, view2)
    """
    def __init__(self, image_dir, mode="mae", img_size=224):
        self.paths = []
        for ext in ["*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG"]:
            self.paths.extend(list(Path(image_dir).glob(ext)))
        self.paths = sorted(self.paths)

        assert mode in ("mae", "moco")
        self.mode = mode
        self.base_t = base_mammo_transform(img_size)
        self.moco_t = moco_transform(img_size)

        print(f"  ✓ Loaded {len(self.paths)} images for SSL ({mode})")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.mode == "mae":
            return self.base_t(img)
        v1 = self.moco_t(img)
        v2 = self.moco_t(img)
        return v1, v2

# ==================== MAE-STYLE MIM (ALL timm) ====================
class ResNetMIM(nn.Module):
    """
    True masked image modeling:
    - Apply patch mask in pixel space
    - Encode masked image with timm ResNet50
    - Decode feature map back to image
    - Loss only on masked pixels
    """
    def __init__(self, encoder_name="resnet50", img_size=224):
        super().__init__()
        self.img_size = img_size

        # timm ResNet backbone (no classifier output needed)
        self.encoder = timm.create_model(encoder_name, pretrained=False, num_classes=0)

        # get feature map shape
        with torch.no_grad():
            dummy = torch.randn(1, 3, img_size, img_size)
            feat = self.encoder.forward_features(dummy)  # expected (B,C,H,W) for timm resnet
            if feat.ndim != 4:
                raise RuntimeError(
                    f"encoder.forward_features returned shape {feat.shape}. "
                    f"Expected feature map (B,C,H,W)."
                )
            c = feat.shape[1]

        # conv decoder to img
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
        mask = make_patch_mask(b, h, patch_size, mask_ratio, x.device)  # (B,1,H,W)

        x_masked = x * (1.0 - mask) + self.mask_token * mask

        feat = self.encoder.forward_features(x_masked)
        recon = self.decoder(feat)

        # sanity
        if recon.shape != x.shape:
            raise RuntimeError(f"Reconstruction shape mismatch: recon {recon.shape} vs x {x.shape}")

        return recon, mask

def masked_mse(recon, target, mask):
    diff = (recon - target) ** 2
    diff = diff * mask  # broadcast over channels
    denom = mask.sum() * target.shape[1] + 1e-6
    return diff.sum() / denom

def train_mae_mim(loader, epochs):
    print("\n" + "=" * 70)
    print("TRAINING MAE-style Masked Image Modeling (timm ResNet50)")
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
        print(f"  Epoch {epoch+1:03d}/{epochs} | Loss {avg:.4f} | LR {lr_schedule[epoch]:.6f} | {mins:.1f} min")

        if (epoch + 1) % 50 == 0:
            ckpt = os.path.join(SSLConfig.OUTPUT_DIR, f"mae_resnet50_epoch{epoch+1}.pth")
            torch.save({"epoch": epoch + 1, "encoder_state": model.encoder.state_dict()}, ckpt)
            print(f"  ✓ Saved: {ckpt}")

    final_path = os.path.join(SSLConfig.OUTPUT_DIR, "mae_resnet50_final.pth")
    torch.save(model.encoder.state_dict(), final_path)
    print(f"\n✓ MAE complete! Saved encoder: {final_path}")
    return final_path

# ==================== MOCO v2 (ALL timm) ====================
class MoCo(nn.Module):
    def __init__(self, dim=128, K=4096, m=0.999, T=0.07):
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

        # init key encoder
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
    print("TRAINING MoCo v2 (timm ResNet50)")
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
        print(f"  Epoch {epoch+1:03d}/{epochs} | Loss {avg:.4f} | LR {lr_schedule[epoch]:.6f} | {mins:.1f} min")

        if (epoch + 1) % 50 == 0:
            ckpt = os.path.join(SSLConfig.OUTPUT_DIR, f"moco_resnet50_epoch{epoch+1}.pth")
            torch.save({"epoch": epoch + 1, "encoder_state": model.encoder_q.state_dict()}, ckpt)
            print(f"  ✓ Saved: {ckpt}")

    final_path = os.path.join(SSLConfig.OUTPUT_DIR, "moco_resnet50_final.pth")
    torch.save(model.encoder_q.state_dict(), final_path)
    print(f"\n✓ MoCo complete! Saved encoder: {final_path}")
    return final_path

# ==================== MAIN ====================
if __name__ == "__main__":
    print("\n[1/2] Training MAE-style masked reconstruction...")
    mae_ds = INBreastSSLDataset(SSLConfig.INBREAST_DIR, mode="mae", img_size=SSLConfig.IMG_SIZE)
    mae_dl = DataLoader(mae_ds, batch_size=SSLConfig.BATCH_SIZE, shuffle=True,
                        num_workers=SSLConfig.NUM_WORKERS, pin_memory=True)
    mae_path = train_mae_mim(mae_dl, SSLConfig.EPOCHS)

    print("\n[2/2] Training MoCo...")
    moco_ds = INBreastSSLDataset(SSLConfig.INBREAST_DIR, mode="moco", img_size=SSLConfig.IMG_SIZE)
    moco_dl = DataLoader(moco_ds, batch_size=SSLConfig.BATCH_SIZE, shuffle=True,
                         num_workers=SSLConfig.NUM_WORKERS, pin_memory=True)
    moco_path = train_moco(moco_dl, SSLConfig.EPOCHS)

    print("\n" + "=" * 70)
    print("SSL COMPLETE!")
    print("=" * 70)
    print(f"Saved:\n  - {mae_path}\n  - {moco_path}")
