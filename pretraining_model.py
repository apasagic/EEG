import torch
import torch.nn as nn
import torch.nn.functional as F
from braindecode.models import EEGNeX
import numpy as np
from augmentations import eeg_augment_torch, random_time_mask

class EEGNeXForPretraining(nn.Module):
    def __init__(self, n_chans, n_times, sfreq, proj_dim=256, proj_hid_dim=512, decoder_hid_dim=128):
        super().__init__()
        self.n_chans = n_chans
        self.n_times = n_times

        # Feature extractor
        self.feature_extractor = EEGNeX(
            n_chans=n_chans,
            n_outputs=8,  # Dummy value, will be replaced
            n_times=n_times,
            sfreq=sfreq
        )
        
        # Replace the final classification layer with an identity layer
        self.feature_extractor.final_layer = nn.Identity()

        # Determine the feature dimension dynamically by doing a dummy forward pass
        with torch.no_grad():
            dummy_input = torch.randn(1, n_chans, n_times)
            feature_dim = self.feature_extractor(dummy_input).shape[1]
        
        # Contrastive head
        self.contrastive_head = nn.Sequential(
            nn.Linear(feature_dim, proj_hid_dim),
            nn.ReLU(),
            nn.Linear(proj_hid_dim, proj_dim)
        )

        # Reconstruction head
        self.reconstruction_head = nn.Sequential(
            nn.Linear(feature_dim, decoder_hid_dim),
            nn.ReLU(),
            nn.Linear(decoder_hid_dim, n_chans * n_times)
        )

    def forward(self, x, augment=False, mask_ratio=0.0):
        """
        A flexible forward pass for both contrastive and masked pre-training.
        """
        if augment:
            ## GPU-based augmentations for efficiency
            ## 1. Scaling
            #s = torch.empty(x.size(0), 1, 1, device=x.device).uniform_(0.7, 1.3)
            #x_aug = x * s
            
            ## 2. Additive Gaussian Noise
            #noise = torch.randn_like(x) * 0.1
            #x_aug = x_aug + noise
            
            # Create two different augmented views
            #x1 = x_aug
            #x2 = x * torch.empty(x.size(0), 1, 1, device=x.device).uniform_(0.7, 1.3) + torch.randn_like(x) * 0.1

            z1 = self.feature_extractor(eeg_augment_torch(x))
            z2 = self.feature_extractor(eeg_augment_torch(x))

            p1 = self.contrastive_head(z1)
            p2 = self.contrastive_head(z2)
            
            return F.normalize(p1, dim=-1), F.normalize(p2, dim=-1)

        if mask_ratio > 0:
            mask = random_time_mask(self.n_chans, self.n_times, mask_ratio)
            masked_x = x.clone()
            masked_x[:, :, mask] = 0
            
            features = self.feature_extractor(masked_x)
            reconstruction = self.reconstruction_head(features)
            reconstruction = reconstruction.view(-1, self.n_chans, self.n_times)
            
            return reconstruction, torch.from_numpy(mask)

        # Default forward pass for inference
        features = self.feature_extractor(x)
        return features
"""
## Comparison with chatGPT.txt and Rationale

This implementation follows the general structure proposed in `chatGPT.txt` but with a few key differences in the `EEGNeXForPretraining` model.

### 1. Unified `forward` Method
The `chatGPT.txt` suggestion uses separate methods (`encode`, `project`, `decode`) and a `forward` method with boolean flags (`do_proj`, `do_decode`). This implementation uses a single `forward` method with `augment` and `mask_ratio` parameters.

*   **Rationale**: A unified `forward` method is simpler and more common in PyTorch models. It reduces the complexity of the training loop, as the same method can be called for both contrastive and masked pre-training by just changing the parameters.

### 2. Dynamic Feature Dimension
This implementation dynamically determines the feature dimension from the `EEGNeXExtractor` output. The `chatGPT.txt` suggestion requires the `embed_dim` to be passed as a parameter.

*   **Rationale**: Dynamic feature dimensioning makes the model more robust to changes in the `EEGNeX` architecture. If the backbone is modified, the rest of the model will adapt automatically without requiring manual changes to the `embed_dim` parameter.

### 3. Reconstruction Head
This implementation uses a simple MLP for the reconstruction head, which is a valid approach for masked auto-encoding. The `chatGPT.txt` suggestion also proposes an MLP-based decoder.

*   **Rationale**: An MLP-based decoder is lightweight and effective for reconstructing the input from the latent representation. It is a good starting point, and more complex decoders (e.g., using transposed convolutions) can be implemented if needed.

### 4. Augmentations and Masking
The augmentation and masking functions are i    mplemented in a separate `augmentations.py` file, as suggested. The `forward` method in this implementation directly applies these functions.

*   **Rationale**: Separating the augmentation and masking logic into its own file improves code organization and reusability. The `forward` method's direct application of these functions simplifies the training loop, as the data does not need to be pre-processed before being passed to the model.
"""