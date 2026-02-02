"""
Compute mean and std for mammography normalization
Run this on your training data to get proper normalization values
"""

import torch
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
from pathlib import Path
from tqdm import tqdm
import numpy as np

class MammogramDataset(Dataset):
    def __init__(self, img_dir, img_size=224):
        self.paths = []
        for ext in ["*.png", "*.jpg", "*.jpeg"]:
            self.paths.extend(list(Path(img_dir).glob(ext)))
        
        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])
    
    def __len__(self):
        return len(self.paths)
    
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        return self.transform(img)

def compute_mean_std(data_dir, img_size=224, num_workers=4):
    """Compute channel-wise mean and std for normalization"""
    print(f"Computing statistics for: {data_dir}")
    print(f"Image size: {img_size}x{img_size}")
    
    dataset = MammogramDataset(data_dir, img_size)
    print(f"Found {len(dataset)} images")
    
    if len(dataset) == 0:
        print("ERROR: No images found!")
        return None, None
    
    loader = DataLoader(dataset, batch_size=32, num_workers=num_workers, shuffle=False)
    
    # Calculate mean
    print("\nCalculating mean...")
    mean = torch.zeros(3)
    total_pixels = 0
    
    for images in tqdm(loader):
        batch_samples = images.size(0)
        images = images.view(batch_samples, images.size(1), -1)
        mean += images.mean(2).sum(0)
        total_pixels += batch_samples
    
    mean = mean / total_pixels
    
    # Calculate std
    print("Calculating std...")
    var = torch.zeros(3)
    total_pixels = 0
    
    for images in tqdm(loader):
        batch_samples = images.size(0)
        images = images.view(batch_samples, images.size(1), -1)
        var += ((images - mean.unsqueeze(0).unsqueeze(2))**2).sum([0, 2])
        total_pixels += batch_samples * images.size(2)
    
    std = torch.sqrt(var / total_pixels)
    
    return mean, std

if __name__ == "__main__":
    # Compute for INBreast
    inbreast_dir = "./data/JPG_INbreast_Adjusted"
    
    if os.path.exists(inbreast_dir):
        print("="*70)
        print("COMPUTING MAMMOGRAPHY NORMALIZATION VALUES")
        print("="*70)
        
        mean_224, std_224 = compute_mean_std(inbreast_dir, img_size=224)
        
        if mean_224 is not None:
            print("\n" + "="*70)
            print("RESULTS (224x224):")
            print("="*70)
            print(f"Mean: [{mean_224[0]:.4f}, {mean_224[1]:.4f}, {mean_224[2]:.4f}]")
            print(f"Std:  [{std_224[0]:.4f}, {std_224[1]:.4f}, {std_224[2]:.4f}]")
            
            print("\n" + "="*70)
            print("USE THESE IN YOUR TRANSFORMS:")
            print("="*70)
            print(f"transforms.Normalize(")
            print(f"    mean=[{mean_224[0]:.4f}, {mean_224[1]:.4f}, {mean_224[2]:.4f}],")
            print(f"    std=[{std_224[0]:.4f}, {std_224[1]:.4f}, {std_224[2]:.4f}]")
            print(f")")
            
            print("\n" + "="*70)
            print("COMPARISON TO IMAGENET:")
            print("="*70)
            imagenet_mean = torch.tensor([0.485, 0.456, 0.406])
            imagenet_std = torch.tensor([0.229, 0.224, 0.225])
            
            print(f"ImageNet mean: {imagenet_mean.tolist()}")
            print(f"Mammography mean: {mean_224.tolist()}")
            print(f"Difference: {(mean_224 - imagenet_mean).abs().mean():.4f}")
            print()
            print(f"ImageNet std: {imagenet_std.tolist()}")
            print(f"Mammography std: {std_224.tolist()}")
            print(f"Difference: {(std_224 - imagenet_std).abs().mean():.4f}")
            
            # Also compute for 448x448 if needed
            print("\n" + "="*70)
            print("Computing for 448x448 (for comparison)...")
            print("="*70)
            mean_448, std_448 = compute_mean_std(inbreast_dir, img_size=448)
            
            if mean_448 is not None:
                print(f"\nResults (448x448):")
                print(f"Mean: [{mean_448[0]:.4f}, {mean_448[1]:.4f}, {mean_448[2]:.4f}]")
                print(f"Std:  [{std_448[0]:.4f}, {std_448[1]:.4f}, {std_448[2]:.4f}]")
                
                print("\nNote: Mean/std should be similar regardless of image size")
                print(f"Difference in mean: {(mean_224 - mean_448).abs().mean():.4f}")
                print(f"Difference in std: {(std_224 - std_448).abs().mean():.4f}")
    else:
        print(f"ERROR: Directory not found: {inbreast_dir}")
        print("Please update the path in the script")
