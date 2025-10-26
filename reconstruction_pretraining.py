import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from utils import get_eeg_data_loaders
from pretraining_model import EEGNeXForPretraining
from eegdash.dataset import EEGChallengeDataset

# --- Configuration ---
DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

# --- Data Loading Configuration ---
# Set to True to load pre-saved data loaders, False to process from scratch
load_data = False

# --- Training Configuration ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 32
n_epochs = 20
mask_ratio = 0.25 # Increased mask ratio for a more challenging reconstruction task
lr = 1e-3

# --- Data Loading ---
# Use the shared utility function to get data loaders
train_loader, _, test_loader = get_eeg_data_loaders(
    DATA_DIR, batch_size, load_data=load_data, save_data=not load_data
)

# --- Model Initialization ---
# --- Model Initialization ---
# Get the input shape from the first batch of the training data
sample_batch = next(iter(train_loader))
_, n_chans, n_times = sample_batch.shape

model = EEGNeXForPretraining(n_chans=n_chans, n_times=n_times, sfreq=100)
model.to(device)

# --- Training Loop ---
optimizer = optim.Adam(model.parameters(), lr=lr)
reconstruction_loss_fn = nn.MSELoss()

print("\n--- Starting Masked Reconstruction Pre-training ---")
for epoch in range(n_epochs):
    model.train()  # Set the model to training mode
    total_loss = 0
    num_batches = 0
    for x in train_loader:
        x = x.to(device)
        
        optimizer.zero_grad()  # Clear previous gradients
        
        # Forward pass: generate reconstruction from masked input
        reconstruction, mask = model(x, mask_ratio=mask_ratio)
        
        # Ensure mask is boolean and on the correct device for indexing
        mask = mask.bool().to(device)

        # Calculate loss only on the masked portions of the signal
        loss = reconstruction_loss_fn(reconstruction[:, :, mask], x[:, :, mask])
        
        loss.backward()  # Backpropagate the loss
        optimizer.step()  # Update model weights
        
        total_loss += loss.item()
        num_batches += 1
        
    avg_loss = total_loss / num_batches
    print(f"Epoch {epoch+1}/{n_epochs}, Reconstruction Loss: {avg_loss:.4f}")

# --- Visualization of Reconstruction ---
print("\n--- Generating Reconstruction Visualization ---")
model.eval()  # Set the model to evaluation mode
with torch.no_grad():  # Disable gradient calculations
    # Get a single sample from the test set
    x_sample = next(iter(test_loader))[0].unsqueeze(0).to(device)
    
    # Generate a reconstruction of the sample
    reconstruction, mask = model(x_sample, mask_ratio=mask_ratio)
    
    # Move tensors to CPU and convert to NumPy for plotting
    x_sample_np = x_sample.cpu().numpy().squeeze()
    reconstruction_np = reconstruction.cpu().numpy().squeeze()
    mask_np = mask.cpu().numpy().squeeze()

    # Create a masked version of the original signal for visualization
    masked_x = x_sample_np.copy()
    masked_x[:, mask_np] = 0  # Apply the mask across all channels

    # Plot the original, masked, and reconstructed signals for a few channels
    n_plot_chans = 4
    fig, axes = plt.subplots(n_plot_chans, 1, figsize=(15, 10), sharex=True)
    fig.suptitle('Masked Signal Reconstruction', fontsize=16)
    
    for i in range(n_plot_chans):
        axes[i].plot(x_sample_np[i], label='Original Signal', color='blue')
        axes[i].plot(masked_x[i], label='Masked Signal', color='gray', linestyle='--')
        axes[i].plot(reconstruction_np[i], label='Reconstructed Signal', color='red', linestyle=':')
        axes[i].set_ylabel(f'Channel {i}')
        axes[i].legend()
        
    axes[-1].set_xlabel('Time Steps')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig('reconstruction_visualization.png')
    plt.close()

print("\nReconstruction visualization saved to reconstruction_visualization.png")
print("--- Masked Reconstruction Pre-training Complete ---")