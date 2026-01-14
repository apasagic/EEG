import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from utils import get_eeg_data_loaders
from pretraining_model import EEGNeXForPretraining
from eegdash.dataset import EEGChallengeDataset
from scipy.stats import pearsonr
import pickle

# --- Configuration ---
DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

# --- Data Loading Configuration ---
# Set to True to load pre-saved data loaders, False to process from scratch
load_data = True

# --- Training Configuration ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = 32
n_epochs = 25  # Updated to 25 epochs as requested
mask_ratio = 0.25 # Mask ratio for reconstruction task
lr = 1e-3

print(f"Using device: {device}")
print(f"Training for {n_epochs} epochs with mask ratio {mask_ratio}")

# --- Data Loading ---
# Use the shared utility function to get data loaders
train_loader, _, test_loader = get_eeg_data_loaders(
    DATA_DIR, batch_size, load_data=load_data, save_data=not load_data
)

# --- Model Initialization ---
# Get the input shape from the first batch of the training data
sample_batch = next(iter(train_loader))
_, n_chans, n_times = sample_batch.shape

model = EEGNeXForPretraining(n_chans=n_chans, n_times=n_times, sfreq=100)
model.to(device)

print(f"Model initialized with input shape: {n_chans} channels, {n_times} time points")

# --- Testing Functions ---
def compute_reconstruction_metrics(original, reconstructed, mask):
    """Compute various metrics for reconstruction quality"""
    # Only compute metrics on masked regions
    # Ensure mask matches the time dimension of the data
    if mask.shape[0] != original.shape[-1]:
        # Resize mask to match actual time dimension
        mask_indices = np.where(mask)[0]
        # Scale indices to match actual time dimension
        scaled_indices = (mask_indices * original.shape[-1] / mask.shape[0]).astype(int)
        # Create new mask for actual data shape
        new_mask = np.zeros(original.shape[-1], dtype=bool)
        valid_indices = scaled_indices[scaled_indices < original.shape[-1]]
        new_mask[valid_indices] = True
        mask = new_mask
    
    # Apply mask to all channels across time dimension
    # original shape: (n_channels, n_times), mask shape: (n_times,)
    orig_masked = original[:, mask].flatten()
    recon_masked = reconstructed[:, mask].flatten()
    
    # MSE Loss
    mse = np.mean((orig_masked - recon_masked) ** 2)
    
    # RMSE
    rmse = np.sqrt(mse)
    
    # Mean Absolute Error
    mae = np.mean(np.abs(orig_masked - recon_masked))
    
    # Pearson correlation
    if len(orig_masked) > 1:
        corr, _ = pearsonr(orig_masked.flatten(), recon_masked.flatten())
    else:
        corr = 0.0
    
    # Signal-to-Noise Ratio (SNR)
    signal_power = np.mean(orig_masked ** 2)
    noise_power = np.mean((orig_masked - recon_masked) ** 2)
    snr = 10 * np.log10(signal_power / (noise_power + 1e-8))
    
    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'correlation': corr,
        'snr': snr
    }

def test_reconstruction(model, test_loader, device, mask_ratio=0.25, n_samples=5):
    """Test reconstruction quality on multiple samples"""
    model.eval()
    all_metrics = []
    sample_data = []
    
    with torch.no_grad():
        for i, x_batch in enumerate(test_loader):
            if i >= n_samples:
                break
                
            x_batch = x_batch.to(device)
            
            # Generate reconstruction
            reconstruction, mask = model(x_batch, mask_ratio=mask_ratio)
            
            # Convert to numpy
            x_np = x_batch.cpu().numpy()
            reconstruction_np = reconstruction.cpu().numpy()
            mask_np = mask.cpu().numpy()
            
            # Compute metrics for each sample in batch
            for j in range(min(3, x_batch.size(0))):  # Take first 3 samples from batch
                metrics = compute_reconstruction_metrics(
                    x_np[j], reconstruction_np[j], mask_np
                )
                all_metrics.append(metrics)
                
                # Store sample data for visualization
                sample_data.append({
                    'original': x_np[j].copy(),
                    'reconstruction': reconstruction_np[j].copy(),
                    'mask': mask_np.copy(),
                    'metrics': metrics
                })
    
    # Compute average metrics
    avg_metrics = {}
    for key in all_metrics[0].keys():
        avg_metrics[key] = np.mean([m[key] for m in all_metrics])
    
    return avg_metrics, sample_data

def visualize_reconstruction_comparison(before_data, after_data, save_path="reconstruction_comparison.png"):
    """Create a comprehensive visualization comparing before and after training"""
    n_samples = min(len(before_data), len(after_data), 3)
    n_channels = 4
    
    fig, axes = plt.subplots(n_samples * n_channels, 3, figsize=(18, 4 * n_samples * n_channels))
    fig.suptitle('Masked EEG Reconstruction: Before vs After Training', fontsize=16)
    
    for sample_idx in range(n_samples):
        before_sample = before_data[sample_idx]
        after_sample = after_data[sample_idx]
        
        original = before_sample['original']
        mask = before_sample['mask']
        recon_before = before_sample['reconstruction']
        recon_after = after_sample['reconstruction']
        
        # Create masked version for visualization
        masked_signal = original.copy()
        # Handle mask dimension mismatch
        if mask.shape[0] != original.shape[-1]:
            mask_indices = np.where(mask)[0]
            scaled_indices = (mask_indices * original.shape[-1] / mask.shape[0]).astype(int)
            visual_mask = np.zeros(original.shape[-1], dtype=bool)
            valid_indices = scaled_indices[scaled_indices < original.shape[-1]]
            visual_mask[valid_indices] = True
        else:
            visual_mask = mask
        masked_signal[:, visual_mask] = 0
        
        for ch in range(n_channels):
            row_idx = sample_idx * n_channels + ch
            
            # Original signal
            axes[row_idx, 0].plot(original[ch], 'b-', label='Original', alpha=0.8)
            axes[row_idx, 0].plot(masked_signal[ch], 'gray', label='Masked Input', alpha=0.6)
            axes[row_idx, 0].set_title(f'Sample {sample_idx+1}, Channel {ch+1}: Original & Masked')
            axes[row_idx, 0].legend()
            axes[row_idx, 0].grid(True, alpha=0.3)
            
            # Before training
            axes[row_idx, 1].plot(original[ch], 'b-', label='Original', alpha=0.8)
            axes[row_idx, 1].plot(recon_before[ch], 'r--', label='Reconstructed (Before)', alpha=0.8)
            before_metrics = before_sample['metrics']
            axes[row_idx, 1].set_title(f'Before Training\nMSE: {before_metrics["mse"]:.4f}, Corr: {before_metrics["correlation"]:.3f}')
            axes[row_idx, 1].legend()
            axes[row_idx, 1].grid(True, alpha=0.3)
            
            # After training
            axes[row_idx, 2].plot(original[ch], 'b-', label='Original', alpha=0.8)
            axes[row_idx, 2].plot(recon_after[ch], 'g--', label='Reconstructed (After)', alpha=0.8)
            after_metrics = after_sample['metrics']
            axes[row_idx, 2].set_title(f'After Training\nMSE: {after_metrics["mse"]:.4f}, Corr: {after_metrics["correlation"]:.3f}')
            axes[row_idx, 2].legend()
            axes[row_idx, 2].grid(True, alpha=0.3)
            
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
def plot_metrics_comparison(before_metrics, after_metrics, save_path="metrics_comparison.png"):
    """Plot comparison of metrics before and after training"""
    metrics_names = list(before_metrics.keys())
    before_values = [before_metrics[name] for name in metrics_names]
    after_values = [after_metrics[name] for name in metrics_names]
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    
    for i, metric_name in enumerate(metrics_names):
        ax = axes[i]
        categories = ['Before Training', 'After Training']
        values = [before_values[i], after_values[i]]
        
        bars = ax.bar(categories, values, color=['red', 'green'], alpha=0.7)
        ax.set_title(f'{metric_name.upper()}')
        ax.set_ylabel('Value')
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.4f}' if metric_name != 'correlation' else f'{value:.3f}',
                   ha='center', va='bottom')
        
        # Color coding: lower is better for MSE, RMSE, MAE; higher is better for correlation and SNR
        if metric_name in ['mse', 'rmse', 'mae']:
            improvement = before_values[i] - after_values[i]
            color = 'green' if improvement > 0 else 'red'
            ax.text(0.5, max(values) * 0.8, f'Δ: {improvement:.4f}', 
                   ha='center', color=color, fontweight='bold', transform=ax.transAxes)
        else:
            improvement = after_values[i] - before_values[i]
            color = 'green' if improvement > 0 else 'red'
            ax.text(0.5, 0.8, f'Δ: {improvement:.4f}', 
                   ha='center', color=color, fontweight='bold', transform=ax.transAxes)
    
    # Hide the last subplot if we have an odd number of metrics
    if len(metrics_names) < len(axes):
        axes[-1].set_visible(False)
    
    plt.suptitle('Reconstruction Quality Metrics: Before vs After Training', fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

# --- Baseline Testing (Before Training) ---
print("\n--- Testing Baseline Reconstruction (Before Training) ---")
baseline_metrics, baseline_samples = test_reconstruction(model, test_loader, device, mask_ratio)

print("Baseline Metrics:")
for metric, value in baseline_metrics.items():
    print(f"  {metric}: {value:.4f}")

# Save baseline model state
torch.save(model.state_dict(), 'model_before_training.pth')

# --- Training Loop ---
optimizer = optim.Adam(model.parameters(), lr=lr)
reconstruction_loss_fn = nn.MSELoss()

print(f"\n--- Starting Masked Reconstruction Training for {n_epochs} epochs ---")
train_losses = []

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
        
        print(f"Epoch: {epoch}, Batches Processed: {num_batches}, Current Batch Loss: {loss.item():.4f}", end='\r')

    avg_loss = total_loss / num_batches
    train_losses.append(avg_loss)
    print(f"Epoch {epoch+1}/{n_epochs}, Reconstruction Loss: {avg_loss:.4f}")

# Save trained model
torch.save(model.state_dict(), 'model_after_training.pth')

# --- Post-Training Testing ---
print("\n--- Testing Reconstruction After Training ---")
final_metrics, final_samples = test_reconstruction(model, test_loader, device, mask_ratio)

print("Final Metrics:")
for metric, value in final_metrics.items():
    print(f"  {metric}: {value:.4f}")

print("\nImprovement:")
for metric in baseline_metrics.keys():
    improvement = final_metrics[metric] - baseline_metrics[metric]
    if metric in ['mse', 'rmse', 'mae']:
        # Lower is better for these metrics
        improvement = baseline_metrics[metric] - final_metrics[metric]
        status = "✓ Improved" if improvement > 0 else "✗ Degraded"
    else:
        # Higher is better for correlation and SNR
        status = "✓ Improved" if improvement > 0 else "✗ Degraded"
    print(f"  {metric}: {improvement:.4f} {status}")

# --- Save Results ---
results = {
    'baseline_metrics': baseline_metrics,
    'final_metrics': final_metrics,
    'train_losses': train_losses,
    'config': {
        'n_epochs': n_epochs,
        'mask_ratio': mask_ratio,
        'lr': lr,
        'batch_size': batch_size,
        'n_chans': n_chans,
        'n_times': n_times
    }
}

with open('reconstruction_results.pkl', 'wb') as f:
    pickle.dump(results, f)

# --- Visualizations ---
print("\n--- Generating Visualizations ---")

# 1. Training loss curve
plt.figure(figsize=(10, 6))
plt.plot(range(1, n_epochs + 1), train_losses, 'b-', linewidth=2)
plt.title('Masked Reconstruction Training Loss')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.grid(True, alpha=0.3)
plt.savefig('training_loss_curve.png', dpi=300, bbox_inches='tight')
plt.close()

# 2. Before vs After reconstruction comparison
visualize_reconstruction_comparison(baseline_samples, final_samples)

# 3. Metrics comparison
plot_metrics_comparison(baseline_metrics, final_metrics)

# 4. Individual reconstruction example (detailed view)
model.eval()
with torch.no_grad():
    x_sample = next(iter(test_loader))[0].unsqueeze(0).to(device)
    reconstruction, mask = model(x_sample, mask_ratio=mask_ratio)
    
    x_sample_np = x_sample.cpu().numpy().squeeze()
    reconstruction_np = reconstruction.cpu().numpy().squeeze()
    mask_np = mask.cpu().numpy().squeeze()

    # Create a masked version of the original signal for visualization
    masked_x = x_sample_np.copy()
    # Handle mask dimension mismatch for visualization
    if mask_np.shape[0] != x_sample_np.shape[-1]:
        mask_indices = np.where(mask_np)[0]
        scaled_indices = (mask_indices * x_sample_np.shape[-1] / mask_np.shape[0]).astype(int)
        visual_mask = np.zeros(x_sample_np.shape[-1], dtype=bool)
        valid_indices = scaled_indices[scaled_indices < x_sample_np.shape[-1]]
        visual_mask[valid_indices] = True
    else:
        visual_mask = mask_np
    masked_x[:, visual_mask] = 0

    # Plot the original, masked, and reconstructed signals
    n_plot_chans = 6
    fig, axes = plt.subplots(n_plot_chans, 1, figsize=(15, 12), sharex=True)
    fig.suptitle('Final Reconstruction Example (After 25 Epochs)', fontsize=16)
    
    for i in range(n_plot_chans):
        axes[i].plot(x_sample_np[i], label='Original Signal', color='blue', linewidth=2)
        axes[i].plot(masked_x[i], label='Masked Input', color='gray', linestyle='--', alpha=0.7)
        axes[i].plot(reconstruction_np[i], label='Reconstructed Signal', color='red', linestyle=':', linewidth=2)
        axes[i].set_ylabel(f'Channel {i+1}')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)
        
    axes[-1].set_xlabel('Time Steps')
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    plt.savefig('final_reconstruction_example.png', dpi=300, bbox_inches='tight')
    plt.close()

print("\n--- Results Summary ---")
print(f"✓ Training completed over {n_epochs} epochs")
print(f"✓ Baseline and final models saved")
print(f"✓ Training loss decreased from {train_losses[0]:.4f} to {train_losses[-1]:.4f}")
print("✓ Visualizations generated:")
print("  - reconstruction_comparison.png (before vs after)")
print("  - metrics_comparison.png (quantitative comparison)")
print("  - training_loss_curve.png (loss evolution)")
print("  - final_reconstruction_example.png (detailed final example)")
print("✓ Results saved to reconstruction_results.pkl")
print("--- Masked Reconstruction Testing Complete ---")