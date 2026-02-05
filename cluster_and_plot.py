import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from eegdash.dataset import EEGChallengeDataset


# =========================
# Configuration
# =========================

DATA_DIR = Path("data")
RELEASE = "R1"

PRE_TIME = 4.0
POST_TIME = 4.0
CHANNELS_TO_PLOT = ["E65", "E66", "E67", "E68", "E84", "E85", "E86", "E87"]
N_TRIALS_TO_PLOT = 6


# =========================
# Load dataset
# =========================

dataset_ccd = EEGChallengeDataset(
    task="surroundSupp",
    release=RELEASE,
    cache_dir=DATA_DIR,
    mini=True,
)

raw = dataset_ccd.datasets[0].raw
sfreq = raw.info["sfreq"]

ch_names = raw.ch_names
ch_indices = [ch_names.index(ch) for ch in CHANNELS_TO_PLOT]


# =========================
# Get stim_ON events
# =========================

ann = raw.annotations
stim_mask = ann.description == "stim_ON"
stim_onsets = ann.onset[stim_mask]

print(f"Found {len(stim_onsets)} stim_ON events")


# =========================
# Plot raw EEG around stimulus
# =========================

for i, onset in enumerate(stim_onsets[10:10+N_TRIALS_TO_PLOT]):

    stim_sample = int(onset * sfreq)

    start = int(stim_sample - PRE_TIME * sfreq)
    stop  = int(stim_sample + POST_TIME * sfreq)

    # safety check
    if start < 0 or stop > raw.n_times:
        continue

    data, times = raw[ch_indices, start:stop]
    #times = times - PRE_TIME  # align stim at t=0
    times = np.arange(-4,4,1/sfreq)

    fig, axes = plt.subplots(
        len(ch_indices),
        1,
        figsize=(10, 2.5 * len(ch_indices)),
        sharex=True,
    )

    if len(ch_indices) == 1:
        axes = [axes]

    for ax, ch, sig in zip(axes, CHANNELS_TO_PLOT, data):
        ax.plot(times, sig, linewidth=0.8)
        ax.axvline(0, linestyle="--")
        ax.set_ylabel(ch)

    axes[-1].set_xlabel("Time relative to stim_ON (s)")
    fig.suptitle(f"Trial {i}: raw EEG around stimulus")
    plt.tight_layout()
    plt.show()

print("Done.")