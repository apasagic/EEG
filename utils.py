import numpy as np
import torch
import os

def get_dir_size(path="."):
    total = 0
    for dirpath, dirnames, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            total += os.path.getsize(fp)
    return total


def permute_along_axis(arr: np.ndarray, axis: int = 0) -> np.ndarray:
    """
    Randomly permute a NumPy array along a given axis.

    Parameters
    ----------
    arr : np.ndarray
        Input array to be permuted.
    axis : int, optional
        Axis along which to apply the permutation (default: 0).

    Returns
    -------
    np.ndarray
        A new array with the same shape as `arr`, but permuted along `axis`.
    """
    # Generate random permutation indices for the given axis
    perm_indices = np.random.permutation(arr.shape[axis])

    # Apply the permutation using np.take
    return arr.take(perm_indices, axis=axis)

import matplotlib.pyplot as plt
from umap import UMAP
import imageio
import glob
import os

def plot_umap(latent_vectors, epoch, save_dir):
    """
    Generates and saves a UMAP plot of the latent space.
    """
    reducer = UMAP(n_components=2, random_state=42)
    latent_umap = reducer.fit_transform(latent_vectors)

    plt.figure(figsize=(10, 8))
    plt.scatter(latent_umap[:, 0], latent_umap[:, 1], alpha=0.7)
    plt.title(f"UMAP of Latent Space - Epoch {epoch+1}")
    plt.xlabel("UMAP Component 1")
    plt.ylabel("UMAP Component 2")
    plt.savefig(save_dir / f"umap_epoch_{epoch+1:03d}.png")
    plt.close()

def plot_distance_distribution(positive_distances, negative_distances, epoch, save_dir):
    """
    Generates and saves a plot of the distance distributions for positive and negative pairs.
    """
    plt.figure(figsize=(12, 6))
    plt.hist(positive_distances, bins=50, alpha=0.7, label='Positive Pairs (Similar)', density=True)
    plt.hist(negative_distances, bins=50, alpha=0.7, label='Negative Pairs (Distant)', density=True)
    plt.title(f'Distribution of Distances - Epoch {epoch+1}')
    plt.xlabel('Euclidean Distance')
    plt.ylabel('Density')
    plt.legend()
    plt.savefig(save_dir / f"dist_epoch_{epoch+1:03d}.png")
    plt.close()

def create_gif(image_dir, gif_name):
    """
    Creates a GIF from a directory of images and cleans up the image files.
    """
    frames = []
    image_files = sorted(glob.glob(f"{image_dir}/*.png"))
    
    if not image_files:
        print(f"No frames found in {image_dir} to create a GIF.")
        return

    for image_file in image_files:
        frames.append(imageio.imread(image_file))
    
    imageio.mimsave(gif_name, frames, fps=2)
    print(f"GIF created at {gif_name}")

    # Clean up the frame images
    for f_path in image_files:
        os.remove(f_path)
    os.rmdir(image_dir)

def plot_training_loss(train_losses):
    """
    Generates and saves a plot of the training loss over epochs.
    """
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses)
    plt.title("Contrastive Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.savefig("contrastive_loss_curve.png")

from torch.utils.data import DataLoader, Dataset
from eegdash.dataset import EEGChallengeDataset
from joblib import Parallel, delayed
import mne

class EEGDataset(Dataset):
    """Custom PyTorch Dataset for EEG data."""
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.from_numpy(self.data[idx].copy()).float()

def get_eeg_data_loaders(data_dir, batch_size, load_data=False, save_data=False):
    """
    Handles the loading and preprocessing of EEG data.
    """
    if load_data and (data_dir / "train_loader.pth").exists():
        print("Loading pre-saved data loaders...")
        train_loader = torch.load(data_dir / "train_loader.pth", weights_only=False)
        val_loader = torch.load(data_dir / "val_loader.pth", weights_only=False)
        test_loader = torch.load(data_dir / "test_loader.pth", weights_only=False)
        print("Data loaders loaded successfully.")
        return train_loader, val_loader, test_loader

    print("Processing data from scratch...")
    dataset_ccd = EEGChallengeDataset(task="surroundSupp", release="R5", cache_dir=data_dir, mini=True)
    
    raws = Parallel(n_jobs=-1)(delayed(lambda d: d.raw)(d) for d in dataset_ccd.datasets)
    
    all_epochs_data = []
    for raw in raws:
        epochs = mne.make_fixed_length_epochs(raw, duration=2, overlap=1, preload=True)
        epochs_clean = epochs
        scaler_mne = mne.decoding.Scaler(info=epochs_clean.info, scalings='mean')
        epochs_scaled = scaler_mne.fit_transform(epochs_clean)
        all_epochs_data.append(epochs_scaled)

    epochs_data = np.concatenate(all_epochs_data, axis=0)
    permuted_epochs_data = permute_along_axis(epochs_data, axis=0)
    
    train_percent = 0.8
    val_percent = 0.1
    n_total_epochs = permuted_epochs_data.shape[0]
    train_end = int(n_total_epochs * train_percent)
    val_end = int(n_total_epochs * (train_percent + val_percent))
    
    train_data = permuted_epochs_data[:train_end]
    val_data = permuted_epochs_data[train_end:val_end]
    test_data = permuted_epochs_data[val_end:]
    
    train_dataset = EEGDataset(train_data)
    val_dataset = EEGDataset(val_data)
    test_dataset = EEGDataset(test_data)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"Train data shape: {train_data.shape}")
    print(f"Validation data shape: {val_data.shape}")
    print(f"Test data shape: {test_data.shape}")
    
    if save_data:
        print("Saving data loaders...")
        torch.save(train_loader, data_dir / "train_loader.pth")
        torch.save(val_loader, data_dir / "val_loader.pth")
        torch.save(test_loader, data_dir / "test_loader.pth")
        print("Data loaders saved successfully.")
        
    return train_loader, val_loader, test_loader
