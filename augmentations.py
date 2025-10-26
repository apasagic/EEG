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
    x = x.copy()
    # Random scale
    s = np.random.uniform(*scale_range)
    x = x * s
    # Add gaussian noise
    x = x + np.random.randn(*x.shape) * noise_std
    # Channel dropout
    if channel_dropout_p > 0:
        mask = (np.random.rand(x.shape[0]) > channel_dropout_p).astype(float)
        x = x * mask[:, None]
    # Jitter small time shift (circular)
    if np.random.rand() < 0.2:
        shift = np.random.randint(-5, 6)
        x = np.roll(x, shift, axis=1)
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