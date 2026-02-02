"""
Self-Supervised Pre-training - INBreast ONLY VERSION
MAE + MoCo on 409 INBreast images
Faster version for tight deadline
"""

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
from pathlib import Path
import timm
from tqdm import tqdm
import time

# ==================== CONFIGURATION ====================
INBREAST_DIR = "./data/JPG_INbreast_Adjusted"
OUTPUT_DIR = "./checkpoints"
BATCH_SIZE = 32
EPOCHS = 100  # Can reduce to 50 if really tight on time
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_WORKERS = 8

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("="*70)
print("SSL PRE-TRAINING - INBREAST ONLY")
print("="*70)
print(f"Device: {DEVICE}")
print(f"Epochs: {EPOCHS}")
print(f"Dataset: INBreast only (409 images)")

# ==================== DATASET ====================
class MammogramSSLDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        self.image_paths = []
        
        if os.path.exists(image_dir):
            for ext in ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG']:
                self.image_paths.extend(list(Path(image_dir).glob(ext)))
        
        self.transform = transform
        print(f"  ✓ Loaded {len(self.image_paths)} images for SSL")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert('RGB')
        
        if self.transform:
            img = self.transform(img)
        
        return img

# ==================== MAE ====================
class MAEEncoder(nn.Module):
    def __init__(self, base_encoder='resnet50'):
        super().__init__()
        self.encoder = timm.create_model(base_encoder, pretrained=False, num_classes=0)
        
        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224)
            out_dim = self.encoder(dummy).shape[1]
        
        self.decoder = nn.Sequential(
            nn.Linear(out_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 3 * 224 * 224)
        )
    
    def forward(self, x):
        features = self.encoder(x)
        reconstructed = self.decoder(features)
        reconstructed = reconstructed.view(-1, 3, 224, 224)
        return reconstructed, features

def train_mae(train_loader, epochs):
    print("\n" + "="*70)
    print("TRAINING MAE")
    print("="*70)
    
    model = MAEEncoder().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    start_time = time.time()
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for images in pbar:
            images = images.to(DEVICE)
            
            reconstructed, _ = model(images)
            loss = criterion(reconstructed, images)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        elapsed = time.time() - start_time
        
        print(f"  Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.4f} | Time: {elapsed/60:.1f}min")
        
        if (epoch + 1) % 20 == 0:
            checkpoint_path = os.path.join(OUTPUT_DIR, f'mae_resnet50_epoch{epoch+1}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.encoder.state_dict(),
                'loss': avg_loss,
            }, checkpoint_path)
            print(f"  ✓ Checkpoint: {checkpoint_path}")
    
    final_path = os.path.join(OUTPUT_DIR, 'mae_resnet50_final.pth')
    torch.save(model.encoder.state_dict(), final_path)
    
    total_time = time.time() - start_time
    print(f"\n✓ MAE complete! Time: {total_time/3600:.2f}h | Model: {final_path}")
    
    return model.encoder

# ==================== MoCo ====================
class MoCo(nn.Module):
    def __init__(self, base_encoder='resnet50', dim=128, K=2048, m=0.999, T=0.07):
        super().__init__()
        
        self.K = K
        self.m = m
        self.T = T
        
        self.encoder_q = timm.create_model(base_encoder, pretrained=False, num_classes=0)
        self.encoder_k = timm.create_model(base_encoder, pretrained=False, num_classes=0)
        
        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224)
            feat_dim = self.encoder_q(dummy).shape[1]
        
        self.projector_q = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(),
            nn.Linear(feat_dim, dim)
        )
        self.projector_k = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(),
            nn.Linear(feat_dim, dim)
        )
        
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False
        
        for param_q, param_k in zip(self.projector_q.parameters(), self.projector_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False
        
        self.register_buffer("queue", torch.randn(dim, K))
        self.queue = nn.functional.normalize(self.queue, dim=0)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
    
    @torch.no_grad()
    def _momentum_update(self):
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)
        
        for param_q, param_k in zip(self.projector_q.parameters(), self.projector_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)
    
    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)
        
        if ptr + batch_size > self.K:
            remaining = self.K - ptr
            self.queue[:, ptr:] = keys[:remaining].T
            self.queue[:, :batch_size-remaining] = keys[remaining:].T
            ptr = batch_size - remaining
        else:
            self.queue[:, ptr:ptr + batch_size] = keys.T
            ptr = (ptr + batch_size) % self.K
        
        self.queue_ptr[0] = ptr
    
    def forward(self, im_q, im_k):
        q = self.encoder_q(im_q)
        q = self.projector_q(q)
        q = nn.functional.normalize(q, dim=1)
        
        with torch.no_grad():
            self._momentum_update()
            k = self.encoder_k(im_k)
            k = self.projector_k(k)
            k = nn.functional.normalize(k, dim=1)
        
        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
        l_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()])
        
        logits = torch.cat([l_pos, l_neg], dim=1) / self.T
        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(logits.device)
        
        self._dequeue_and_enqueue(k)
        
        return logits, labels

class TwoViewTransform:
    def __init__(self, base_transform):
        self.base_transform = base_transform
    
    def __call__(self, x):
        return self.base_transform(x), self.base_transform(x)

def train_moco(train_loader, epochs):
    print("\n" + "="*70)
    print("TRAINING MoCo")
    print("="*70)
    
    model = MoCo().to(DEVICE)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.03, momentum=0.9, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    start_time = time.time()
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        total_acc = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for im_q, im_k in pbar:
            im_q = im_q.to(DEVICE)
            im_k = im_k.to(DEVICE)
            
            logits, labels = model(im_q, im_k)
            loss = criterion(logits, labels)
            acc = (logits.argmax(dim=1) == labels).float().mean()
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_acc += acc.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{acc.item():.4f}'})
        
        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        avg_acc = total_acc / len(train_loader)
        elapsed = time.time() - start_time
        
        print(f"  Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.4f} | Acc: {avg_acc:.4f} | Time: {elapsed/60:.1f}min")
        
        if (epoch + 1) % 20 == 0:
            checkpoint_path = os.path.join(OUTPUT_DIR, f'moco_resnet50_epoch{epoch+1}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.encoder_q.state_dict(),
                'loss': avg_loss,
            }, checkpoint_path)
            print(f"  ✓ Checkpoint: {checkpoint_path}")
    
    final_path = os.path.join(OUTPUT_DIR, 'moco_resnet50_final.pth')
    torch.save(model.encoder_q.state_dict(), final_path)
    
    total_time = time.time() - start_time
    print(f"\n✓ MoCo complete! Time: {total_time/3600:.2f}h | Model: {final_path}")
    
    return model.encoder_q

# ==================== MAIN ====================
if __name__ == "__main__":
    
    ssl_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # MAE
    print("\n[1/2] Training MAE...")
    mae_dataset = MammogramSSLDataset(INBREAST_DIR, transform=ssl_transform)
    mae_loader = DataLoader(mae_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                           num_workers=NUM_WORKERS, pin_memory=True)
    mae_encoder = train_mae(mae_loader, epochs=EPOCHS)
    
    # MoCo
    print("\n[2/2] Training MoCo...")
    moco_dataset = MammogramSSLDataset(INBREAST_DIR, transform=TwoViewTransform(ssl_transform))
    moco_loader = DataLoader(moco_dataset, batch_size=BATCH_SIZE, shuffle=True,
                            num_workers=NUM_WORKERS, pin_memory=True)
    moco_encoder = train_moco(moco_loader, epochs=EPOCHS)
    
    print("\n" + "="*70)
    print("SSL COMPLETE!")
    print("="*70)
    print(f"Checkpoints: {OUTPUT_DIR}/")
    print("  - mae_resnet50_final.pth")
    print("  - moco_resnet50_final.pth")

    