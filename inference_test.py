import torch
from pretraining_model import EEGNeXForPretraining

# Model parameters (based on the data processing pipeline)
n_chans = 129
n_times = 200  # 2 seconds at 100 Hz
sfreq = 100

# Instantiate the model
model = EEGNeXForPretraining(
    n_chans=n_chans,
    n_times=n_times,
    sfreq=sfreq
)

# Create a dummy input tensor
batch_size = 4
dummy_input = torch.randn(batch_size, n_chans, n_times)

# Perform a forward pass
model.eval()  # Set the model to evaluation mode
with torch.no_grad():
    contrastive_output, reconstruction_output = model(dummy_input)

# Print the shapes of the output tensors
print("Input shape:", dummy_input.shape)
print("Contrastive output shape:", contrastive_output.shape)
print("Reconstruction output shape:", reconstruction_output.shape)

# Check if the reconstruction output shape matches the input shape (excluding batch size)
assert reconstruction_output.shape[1:] == dummy_input.shape[1:], "Reconstruction shape mismatch!"

print("\nTensor shapes are consistent.")