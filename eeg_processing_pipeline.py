import torch
import torch.nn as nn
from torchsummary import summary
from einops.layers.torch import Rearrange
import numpy as np
import matplotlib.pyplot as plt
import mne

import os
import math
from pathlib import Path

from braindecode.models import EEGNeX
from braindecode.modules import LinearWithConstraint
from braindecode.datasets import BaseConcatDataset
from eegdash.dataset import EEGChallengeDataset
from joblib import Parallel, delayed
from utils import (
    permute_along_axis,
    plot_umap,
    plot_distance_distribution,
    create_gif,
    plot_training_loss,
)
from torch.utils.data import DataLoader, TensorDataset, Dataset
from pretraining_model import EEGNeXForPretraining
from augmentations import eeg_augment, random_time_mask
from losses import info_nce_loss
import torch.optim as optim
from umap import UMAP
import torch.nn.functional as F
import imageio
import glob


# --- Configuration ---
DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)
# --- Visualization Settings ---
GENERATE_UMAP = False
GENERATE_DIST_PLOTS = False
VISUALIZATION_EPOCH_INTERVAL = 3

# --- Data Loading Configuration ---
save_data = True  # If True, saves the processed data loaders
load_data = False  # If True, loads pre-saved data loaders

# --- Training Configuration ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 32
n_epochs = 50

class EEGDataset(Dataset):
    """Custom PyTorch Dataset for EEG data."""
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.from_numpy(self.data[idx].copy()).float()

# --- Data Loading and Preprocessing ---
if load_data:
    print("Loading pre-saved data loaders...")
    train_loader = torch.load(DATA_DIR / "train_loader.pth", weights_only=False)
    val_loader = torch.load(DATA_DIR / "val_loader.pth", weights_only=False)
    test_loader = torch.load(DATA_DIR / "test_loader.pth", weights_only=False)
    print("Data loaders loaded successfully.")
else:
    print("Processing data from scratch...")

    for release in ["R1","R5"]: 
   
       # Download and load the dataset
       dataset_ccd = EEGChallengeDataset(task="surroundSupp", release=release, cache_dir=DATA_DIR, mini=True)
       
       # Load raw data in parallel for efficiency
       raws = Parallel(n_jobs=-1)(delayed(lambda d: d.raw)(d) for d in dataset_ccd.datasets)
       
       all_epochs_data = []
       for raw in raws:
           # Create 2-second epochs with 1-second overlap
           epochs = mne.make_fixed_length_epochs(raw, duration=2, overlap=1, preload=True)
           
           # In a real scenario, extensive cleaning would be applied here.
           # For this example, we use the data as is.
           epochs_clean = epochs
           
           # Scale the data to have zero mean
           scaler_mne = mne.decoding.Scaler(info=epochs_clean.info, scalings='mean')
           epochs_scaled = scaler_mne.fit_transform(epochs_clean)
           all_epochs_data.append(epochs_scaled)
	   
       # Combine data from all subjects
       epochs_data = np.concatenate(all_epochs_data, axis=0)
       
       # Shuffle the data to ensure random distribution
       permuted_epochs_data = permute_along_axis(epochs_data, axis=0)
       
       # Define data split ratios
       train_percent = 0.8
       val_percent = 0.1
       
       # Calculate split indices
       n_total_epochs = permuted_epochs_data.shape[0]
       train_end = int(n_total_epochs * train_percent)
       val_end = int(n_total_epochs * (train_percent + val_percent))
       
       # Split the data into training, validation, and test sets
       train_data = permuted_epochs_data[:train_end]
       val_data = permuted_epochs_data[train_end:val_end]
       test_data = permuted_epochs_data[val_end:]
       
       # Create PyTorch Datasets
       train_dataset = EEGDataset(train_data)
       val_dataset = EEGDataset(val_data)
       test_dataset = EEGDataset(test_data)
       
       # Create PyTorch DataLoaders
       train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
       val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
       test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
       
       print(f"Train data shape: {train_data.shape}")
       print(f"Validation data shape: {val_data.shape}")
       print(f"Test data shape: {test_data.shape}")
       
       if save_data:
           print("Saving data loaders...")
           torch.save(train_loader, DATA_DIR / "train_loader.pth", pickle_protocol=4)
           torch.save(val_loader, DATA_DIR / "val_loader.pth", pickle_protocol=4)
           torch.save(test_loader, DATA_DIR / "test_loader.pth", pickle_protocol=4)
           print("Data loaders saved successfully.")

# --- Model Initialization ---
# Determine input shape from the data
if load_data:
    sample_batch = next(iter(train_loader))
    _, n_chans, n_times = sample_batch.shape
else:
    _, n_chans, n_times = train_data.shape

# Instantiate the pretraining model and move it to the selected device
model = EEGNeXForPretraining(n_chans=n_chans, n_times=n_times, sfreq=100)  # sfreq=100 based on competition details
model.to(device)

# Check for existing trained model and load if available
model_save_path = DATA_DIR / "trained_eeg_model.pth"
start_epoch = 0
loaded_train_losses = []
loaded_val_losses = []

if model_save_path.exists():
    print(f"\n--- Loading Existing Model from {model_save_path} ---")
    try:
        checkpoint = torch.load(model_save_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Check if we have training history
        if 'train_losses' in checkpoint:
            loaded_train_losses = checkpoint['train_losses']
            loaded_val_losses = checkpoint.get('val_losses', [])
            start_epoch = len(loaded_train_losses)
            print(f"Loaded model with {start_epoch} previous epochs of training")
            print(f"Last train loss: {loaded_train_losses[-1]:.4f}")
            if loaded_val_losses:
                print(f"Last val loss: {loaded_val_losses[-1]:.4f}")
        
        print("✅ Model loaded successfully - resuming training")
        
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        print("Starting with fresh model...")
else:
    print("No existing model found - starting fresh training")

# --- Visualization Setup ---
# Create directories for saving visualization frames
UMAP_DIR = Path("umap_frames")
if GENERATE_UMAP:
    UMAP_DIR.mkdir(exist_ok=True)
    for f in UMAP_DIR.glob("*.png"):
        os.remove(f)

DIST_DIR = Path("dist_frames")
if GENERATE_DIST_PLOTS:
    DIST_DIR.mkdir(exist_ok=True)
    for f in DIST_DIR.glob("*.png"):
        os.remove(f)

# --- Training Loop ---
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# Load optimizer state if available
if model_save_path.exists() and 'optimizer_state_dict' in checkpoint:
    try:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print("✅ Optimizer state loaded successfully")
    except Exception as e:
        print(f"⚠️ Failed to load optimizer state: {e}")

# Initialize loss tracking (continue from loaded losses if available)
train_losses = loaded_train_losses.copy()
val_losses = loaded_val_losses.copy()

print(f"\n--- Starting Training (Epoch {start_epoch + 1} to {start_epoch + n_epochs}) ---")
for epoch in range(start_epoch, start_epoch + n_epochs):
    # Training phase
    model.train()
    epoch_train_loss = 0
    num_train_batches = 0

    for i, x in enumerate(train_loader):
        x = x.to(device)
        optimizer.zero_grad()
        
        # Forward pass: generate two augmented views and their projections
        p1, p2 = model(x, augment=True)
        loss = info_nce_loss(p1, p2)
        
        loss.backward()
        optimizer.step()
        
        epoch_train_loss += loss.item()
        num_train_batches += 1
        
        # Print progress within epoch for longer training
        if (i + 1) % 20 == 0:
            print(f"  Batch {i+1}/{len(train_loader)}, Current Loss: {loss.item():.4f}")
    
    # Validation phase
    model.eval()
    epoch_val_loss = 0
    num_val_batches = 0
    
    with torch.no_grad():
        for x in val_loader:
            x = x.to(device)
            p1, p2 = model(x, augment=True)
            val_loss = info_nce_loss(p1, p2)
            epoch_val_loss += val_loss.item()
            num_val_batches += 1
    
    # Calculate average losses
    avg_train_loss = epoch_train_loss / num_train_batches
    avg_val_loss = epoch_val_loss / num_val_batches
    
    train_losses.append(avg_train_loss)
    val_losses.append(avg_val_loss)
    
    # Enhanced progress reporting
    print(f"Epoch {epoch+1}/{n_epochs}")
    print(f"  Train Loss: {avg_train_loss:.4f}")
    print(f"  Val Loss: {avg_val_loss:.4f}")
    print(f"  Val/Train Ratio: {avg_val_loss/avg_train_loss:.3f}")
    
    # Early stopping check (optional)
    if epoch > 0 and avg_val_loss > val_losses[-2]:
        print("  ⚠️  Validation loss increased")
    elif epoch > 0:
        print("  ✅ Validation loss decreased")
    
    print("-" * 50)

# Save the trained model
print("\n--- Saving Trained Model ---")
torch.save({
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'train_losses': train_losses,
    'val_losses': val_losses,
    'epoch': start_epoch + n_epochs,
    'model_config': {
        'n_chans': n_chans,
        'n_times': n_times,
        'sfreq': 100
    }
}, model_save_path)
print(f"Model saved to: {model_save_path}")
print(f"Total epochs trained: {start_epoch + n_epochs}")
if len(train_losses) > 0:
    print(f"Final train loss: {train_losses[-1]:.4f}")
    print(f"Final val loss: {val_losses[-1]:.4f}")

 # Plot training and validation losses
plot_training_loss(train_losses, val_losses)

# --- Create GIFs from frames ---
create_gif(UMAP_DIR, 'latent_space_evolution.gif')
create_gif(DIST_DIR, 'distance_evolution.gif')
if GENERATE_DIST_PLOTS:
    create_gif(DIST_DIR, 'distance_evolution.gif')
if GENERATE_UMAP:
    create_gif(UMAP_DIR, 'latent_space_evolution.gif')

