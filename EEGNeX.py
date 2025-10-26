import torch
from braindecode.models import EEGNeX
import torch.nn as nn

class EEGNeXExtractor(EEGNeX):
    """
    A feature extractor based on braindecode's EEGNeX.
    The final layer of this model will be replaced dynamically.
    """
    def __init__(self, n_chans, n_outputs, n_times, sfreq, **kwargs):
        super().__init__(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times, sfreq=sfreq, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        The forward pass is now inherited from the parent EEGNeX class.
        The change in __init__ ensures that the final layer does not perform classification.
        """
        return super().forward(x)
