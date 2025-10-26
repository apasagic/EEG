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
GENERATE_DIST_PLOTS = True
VISUALIZATION_EPOCH_INTERVAL = 3

# --- Data Loading Configuration ---
save_data = True  # If True, saves the processed data loaders
load_data = False  # If True, loads pre-saved data loaders

# --- Training Configuration ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 32
n_epochs = 10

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
    train_loader = torch.load(DATA_DIR / "train_loader.pth")
    val_loader = torch.load(DATA_DIR / "val_loader.pth")
    test_loader = torch.load(DATA_DIR / "test_loader.pth")
    print("Data loaders loaded successfully.")
else:
    print("Processing data from scratch...")
    # Download and load the dataset
    dataset_ccd = EEGChallengeDataset(task="surroundSupp", release="R5", cache_dir=DATA_DIR, mini=True)
    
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
        torch.save(train_loader, DATA_DIR / "train_loader.pth")
        torch.save(val_loader, DATA_DIR / "val_loader.pth")
        torch.save(test_loader, DATA_DIR / "test_loader.pth")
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


def generate_visualizations(epoch, model, test_loader, device):
    """
    Generates and saves visualizations for the current epoch based on the defined settings.

    This function is called at the end of each training epoch. It checks whether
    visualizations should be generated for the current epoch based on the
    `VISUALIZATION_EPOCH_INTERVAL`. If so, it computes the necessary data and
    calls the appropriate plotting functions from `utils.py`.
    """
    # Skip visualization if the current epoch is not in the specified interval
    if (epoch + 1) % VISUALIZATION_EPOCH_INTERVAL != 0:
        return

    print(f"\n--- Generating visualizations for epoch {epoch+1} ---")
    model.eval()  # Set the model to evaluation mode
    with torch.no_grad():  # Disable gradient calculations for efficiency
        all_embeddings = []
        positive_distances = []
        
        # Collect embeddings and positive pair distances from the test set
        for x in test_loader:
            x = x.to(device)
            p1, p2 = model(x, augment=True)
            all_embeddings.append(p1.cpu().numpy())
            positive_distances.extend(torch.norm(p1 - p2, p=2, dim=1).cpu().numpy())

        all_embeddings = np.concatenate(all_embeddings, axis=0)

        # Generate UMAP plot if enabled
        if GENERATE_UMAP:
            print("Generating UMAP plot...")
            plot_umap(all_embeddings, epoch, UMAP_DIR)

        # Generate distance distribution plot if enabled
        if GENERATE_DIST_PLOTS:
            print("Generating distance distribution plot...")
            negative_distances = []
            n_samples = all_embeddings.shape[0]
            # Generate negative pairs by sampling random embeddings
            for i in range(n_samples):
                j = np.random.randint(0, n_samples)
                while i == j:  # Ensure the negative pair is not the same sample
                    j = np.random.randint(0, n_samples)
                dist = np.linalg.norm(all_embeddings[i] - all_embeddings[j])
                negative_distances.append(dist)
            
            plot_distance_distribution(positive_distances, negative_distances, epoch, DIST_DIR)

# --- Training Loop ---
optimizer = optim.Adam(model.parameters(), lr=1e-3)
train_losses = []

print("\n--- Starting Training ---")
for epoch in range(n_epochs):
    model.train()  # Set the model to training mode
    epoch_loss = 0
    # A smaller subset of the training data is used for faster debugging
    for i, x in enumerate(train_loader):
        if i >= 5:  # DEBUG: Process only 5 batches for a quick test
            break
        x = x.to(device)
        
        optimizer.zero_grad()  # Clear previous gradients
        
        # Forward pass: generate two augmented views and their projections
        p1, p2 = model(x, augment=True)
        # Calculate the contrastive loss
        loss = info_nce_loss(p1, p2)
        
        loss.backward()  # Backpropagate the loss
        optimizer.step()  # Update model weights
        
        epoch_loss += loss.item()
    
    # Calculate and store the average loss for the epoch
    epoch_loss /= 5  # Normalize by the number of batches processed
    train_losses.append(epoch_loss)
    print(f"Epoch {epoch+1}/{n_epochs}, Loss: {epoch_loss:.4f}")

    # Generate and save visualizations for the current epoch
    generate_visualizations(epoch, model, test_loader, device)

 # Plot training loss
plot_training_loss(train_losses)

# --- Create GIFs from frames ---
create_gif(UMAP_DIR, 'latent_space_evolution.gif')
create_gif(DIST_DIR, 'distance_evolution.gif')
if GENERATE_DIST_PLOTS:
    create_gif(DIST_DIR, 'distance_evolution.gif')
if GENERATE_UMAP:
    create_gif(UMAP_DIR, 'latent_space_evolution.gif')

