"""
SSL Pre-training - MAE ONLY (448x448 + Mammography Normalization)
Run this on GPU 0
"""

import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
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

    MASK_RATIO = 0.75
    PATCH_SIZE = 16

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 4

os.makedirs(SSLConfig.OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("MAE PRE-TRAINING (448x448 + Mammography Normalization)")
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

# ==================== TRANSFORMS ====================
def base_mammo_transform(img_size=448):
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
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
        self.transform = base_mammo_transform(img_size)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img)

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
    print("\nTraining MAE...")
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
            print(f"  ✓ Checkpoint: {ckpt}")

    final_path = os.path.join(SSLConfig.OUTPUT_DIR, "mae_resnet50_final.pth")
    torch.save(model.encoder.state_dict(), final_path)
    print(f"\n✓ MAE COMPLETE! Saved: {final_path}")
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
    
    train_mae(loader, SSLConfig.EPOCHS)
