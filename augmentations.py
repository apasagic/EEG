import numpy as np
import torch

def eeg_augment(x, noise_std=0.1, channel_dropout_p=0.25, scale_range=(0.7, 1.3)):
    """
    Apply a set of augmentations to an EEG signal.

    Parameters
    ----------
    x : np.ndarray
        Input EEG signal (C, T).
    noise_std : float, optional
        Standard deviation of the additive Gaussian noise.
    channel_dropout_p : float, optional
        Probability of dropping a channel.
    scale_range : tuple, optional
        Range for random scaling.

    Returns
    -------
    np.ndarray
        Augmented EEG signal.
    """
def eeg_augment_torch(x, noise_std=0.1, channel_dropout_p=0.25, scale_range=(0.7, 1.3)):
    """
    Apply a set of augmentations to an EEG signal using PyTorch tensors.
    
    Parameters
    ----------
    x : torch.Tensor
        Input EEG signal (batch_size, C, T) or (C, T).
    noise_std : float, optional
        Standard deviation of the additive Gaussian noise.
    channel_dropout_p : float, optional
        Probability of dropping a channel.
    scale_range : tuple, optional
        Range for random scaling.
        
    Returns
    -------
    torch.Tensor
        Augmented EEG signal.
    """
    
    x = x.clone()  # PyTorch equivalent of .copy()
    device = x.device
    
    # Random scale
    s = torch.empty(1, device=device).uniform_(*scale_range)  # * unpacking here too
    if x.dim() == 3:  # batch dimension present
        s = s.view(1, 1, 1)  # broadcast for (batch, channel, time)
    else:  # no batch dimension
        s = s.view(1, 1)    # broadcast for (channel, time)
    x = x * s
    
    # Add gaussian noise
    noise = torch.randn_like(x) * noise_std
    x = x + noise
    
    # Channel dropout
    if channel_dropout_p > 0:
        if x.dim() == 3:  # batch dimension
            mask = (torch.rand(x.shape[0], x.shape[1], 1, device=device) > channel_dropout_p).float()
        else:  # no batch dimension
            mask = (torch.rand(x.shape[0], 1, device=device) > channel_dropout_p).float()
        x = x * mask
    
    # Temporal jitter (circular shift)
    if torch.rand(1).item() < 0.2:
        shift = torch.randint(-5, 6, (1,)).item()
        x = torch.roll(x, shift, dims=-1)  # roll along time dimension
    
    return x

def random_time_mask(C, T, mask_ratio=0.4, min_patch=10, max_patch=40):
    """
    Create a random time mask for an EEG signal.

    Parameters
    ----------
    C : int
        Number of channels.
    T : int
        Number of time points.
    mask_ratio : float, optional
        The ratio of the signal to mask.
    min_patch : int, optional
        The minimum length of a masked patch.
    max_patch : int, optional
        The maximum length of a masked patch.

    Returns
    -------
    np.ndarray
        A boolean mask of shape (T,).
    """
    mask = np.zeros(T, dtype=bool)
    remaining = int(T * mask_ratio)
    while remaining > 0:
        length = np.random.randint(min_patch, max_patch)
        start = np.random.randint(0, max(1, T - length))
        mask[start:start+length] = True
        remaining -= length
    return mask