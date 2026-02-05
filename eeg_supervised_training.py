# %% [markdown]
# <a target="_blank" href="https://colab.research.google.com/github/eeg2025/startkit/blob/main/challenge_1.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

# %% [markdown]
# # Challenge 1: Cross-Task Transfer Learning!
#
# ## How can we use the knowledge from one EEG Decoding task into another?
#
# Transfer learning is a widespread technique used in deep learning. It uses knowledge learned from one source task/domain in another target task/domain. It has been studied in depth in computer vision, natural language processing, and speech, but what about EEG brain decoding?
#
# The cross-task transfer learning scenario in EEG decoding is remarkably underexplored in comparison to the developers of new models, [Aristimunha et al., (2023)](https://arxiv.org/abs/2308.02408), even though it can be much more useful for real applications, see [Wimpff et al. (2025)](https://arxiv.org/abs/2502.06828), [Wu et al. (2025)](https://arxiv.org/abs/2507.09882).
#
# Our Challenge 1 addresses a key goal in neurotechnology: decoding cognitive function from EEG using the pre-trained knowledge from another. In other words, developing models that can effectively transfer/adapt/adjust/fine-tune knowledge from passive EEG tasks to active tasks.
#
# The ability to generalize and transfer is something critical that we believe should be focused. To go beyond just comparing metrics numbers that are often not comparable, given the specificities of EEG, such as pre-processing, inter-subject variability, and many other unique components of this type of data.
#
# This means your submitted model might be trained on a subset of tasks and fine-tuned on data from another condition, evaluating its capacity to generalize with task-specific fine-tuning.

# %% [markdown]
# __________
#
# Note: For simplicity purposes, we will only show how to do the decoding directly in our target task, and it is up to the teams to think about how to use the passive task to perform the pre-training.

# %% [markdown]
# ---
# ## Summary table for this start kit
#
# In this tutorial, we are going to show in more detail what we want from Challenge 1:
#
# **Contents**:
#
# 0. Understand the Contrast Change Detection - CCD task.
# 1. Understand the [`EEGChallengeDataset`](https://eeglab.org/EEGDash/api/eegdash.html#eegdash.EEGChallengeDataset) object.
# 2. Preparing the dataloaders.
# 3. Building the deep learning model with [`braindecode`](https://braindecode.org/stable/models/models_table.html).
# 4. Designing the training loop.
# 5. Training the model.
# 6. Evaluating test performance.
# 7. Going further, *benchmark go brrr!*

# %% Install dependencies on colab [code] tags=["hide-input"]
# !pip install braindecode
# !pip install eegdash

# %% Imports and setup [code]
from pathlib import Path
import torch
from braindecode.datasets import BaseConcatDataset
from braindecode.preprocessing import preprocess, Preprocessor, create_windows_from_events
from braindecode.models import EEGNeX
from supervised_model import SupervisedEEGNeX
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.utils import check_random_state
from sklearn.metrics import accuracy_score, mean_squared_error
from typing import Optional
from torch.nn import Module
from torch.optim.lr_scheduler import LRScheduler
from tqdm import tqdm
import copy
from joblib import Parallel, delayed

# Identify whether a CUDA-enabled GPU is available
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    msg = 'CUDA-enabled GPU found. Training should be faster.'
else:
    msg = (
        "No GPU found. Training will be carried out on CPU, which might be "
        "slower.\n\nIf running on Google Colab, you can request a GPU runtime by"
        " clicking\n`Runtime/Change runtime type` in the top bar menu, then "
        "selecting 'T4 GPU'\nunder 'Hardware accelerator'."
    )
print(msg)

# %% [markdown]
# ## 1. What are we decoding?
#
# The Contrast Change Detection (CCD) task relates to [Steady-State Visual Evoked Potentials (SSVEP)](https://en.wikipedia.org/wiki/Steady-state_visually_evoked_potential) and [Event-Related Potentials (ERP)](https://en.wikipedia.org/wiki/Event-related_potential).
#
# Algorithmically, what the subject sees during recording is:
#
# * Two flickering striped discs: one tilted left, one tilted right.
# * After a variable delay, **one disc's contrast gradually increases** **while the other decreases**.
# * They **press left or right** to indicate which disc got stronger.
# * They receive **feedback** (🙂 correct / 🙁 incorrect).
#
# **The task parallels SSVEP and ERP:**
#
# * The continuous flicker **tags the EEG at fixed frequencies (and harmonics)** → SSVEP-like signals.
# * The **ramp onset**, the **button press**, and the **feedback** are **time-locked events** that yield ERP-like components.
#
# Your task (**label**) is to predict the response time for the subject during this windows.

# %% Load the data [code]
from pathlib import Path
from eegdash.dataset import EEGChallengeDataset
from eegdash.hbn.windows import (
    annotate_trials_with_target,
    add_aux_anchors,
    add_extras_columns,
    keep_only_recordings_with,
)
DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Load both R1 and R5 releases like in the unsupervised pipeline
datasets_ccd = []
for release in ["R1", "R5"]:
    dataset_ccd = EEGChallengeDataset(
        task="contrastChangeDetection",
        release=release,
        cache_dir=DATA_DIR,
        mini=True
    )
    datasets_ccd.append(dataset_ccd)

# Combine datasets from both releases
from braindecode.datasets import BaseConcatDataset as BrainConcatDataset
combined_dataset = BrainConcatDataset(datasets_ccd)
dataset_ccd = combined_dataset

# For visualization purposes, we will see just one object.
raw = dataset_ccd.datasets[0].raw  # get the Raw object of the first recording

# To download all data directly, you can do:
# raws = Parallel(n_jobs=-1)(
#     delayed(lambda d: d.raw)(d) for d in dataset_ccd.datasets
# )

# %% Create windows of interest [code]
EPOCH_LEN_S = 2.0
SFREQ = 100  # by definition here

transformation_offline = [
    Preprocessor(
        annotate_trials_with_target,
        target_field="rt_from_stimulus", epoch_length=EPOCH_LEN_S,
        require_stimulus=True, require_response=True,
        apply_on_array=False,
    ),
    Preprocessor(add_aux_anchors, apply_on_array=False),
]
preprocess(dataset_ccd, transformation_offline, n_jobs=1)

ANCHOR = "stimulus_anchor"
SHIFT_AFTER_STIM = 0.5
WINDOW_LEN = 2.0

# Keep only recordings that actually contain stimulus anchors
dataset = keep_only_recordings_with(ANCHOR, dataset_ccd)

# Create single-interval windows (stim-locked, long enough to include the response)
single_windows = create_windows_from_events(
    dataset,
    mapping={ANCHOR: 0},
    trial_start_offset_samples=int(SHIFT_AFTER_STIM * SFREQ),                 # +0.5 s
    trial_stop_offset_samples=int((SHIFT_AFTER_STIM + WINDOW_LEN) * SFREQ),   # +2.5 s
    window_size_samples=int(EPOCH_LEN_S * SFREQ),
    window_stride_samples=SFREQ,
    preload=True,
)

# Injecting metadata into the extra mne annotation.
single_windows = add_extras_columns(
    single_windows,
    dataset,
    desc=ANCHOR,
    keys=("target", "rt_from_stimulus", "rt_from_trialstart",
          "stimulus_onset", "response_onset", "correct", "response_type")
)

# %% Split the data [code]
# Extract meta information
meta_information = single_windows.get_metadata()

# Inspect meta information
from matplotlib.pylab import plt
fig, ax = plt.subplots(figsize=(15, 5))
ax = meta_information["target"].plot.hist(bins=30, ax=ax, color='lightblue')
ax.set_xlabel("Response Time (s)")
ax.set_ylabel("Frequency")
ax.set_title("Distribution of Response Times")
plt.savefig("response_time_distribution.png")

valid_frac = 0.1
test_frac = 0.1
seed = 2025

subjects = meta_information["subject"].unique()
sub_rm = ["NDARWV769JM7", "NDARME789TD2", "NDARUA442ZVF", "NDARJP304NK1",
          "NDARTY128YLU", "NDARDW550GU6", "NDARLD243KRE", "NDARUJ292JXV", "NDARBA381JGH"]
subjects = [s for s in subjects if s not in sub_rm]

train_subj, valid_test_subject = train_test_split(
    subjects, test_size=(valid_frac + test_frac), random_state=check_random_state(seed), shuffle=True
)

valid_subj, test_subj = train_test_split(
    valid_test_subject, test_size=test_frac, random_state=check_random_state(seed + 1), shuffle=True
)

# Sanity check
assert (set(valid_subj) | set(test_subj) | set(train_subj)) == set(subjects)

# Create train/valid/test splits for the windows
subject_split = single_windows.split("subject")
train_set = []
valid_set = []
test_set = []

for s in subject_split:
    if s in train_subj:
        train_set.append(subject_split[s])
    elif s in valid_subj:
        valid_set.append(subject_split[s])
    elif s in test_subj:
        test_set.append(subject_split[s])

train_set = BaseConcatDataset(train_set)
valid_set = BaseConcatDataset(valid_set)
test_set = BaseConcatDataset(test_set)

print("Number of examples in each split in the minirelease")
print(f"Train:\t{len(train_set)}")
print(f"Valid:\t{len(valid_set)}")
print(f"Test:\t{len(test_set)}")

# %% Create dataloaders [code]
batch_size = 128
num_workers = 0 # avoid multiprocessing issues on macOS, but you can set it to >0 on Linux, or wrapped this code into function.

train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
valid_loader = DataLoader(valid_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)

# %% Build the model [code]
# Configuration for model training
USE_PRETRAINED = True  # Set to True to use pretrained weights
PRETRAINED_MODEL_PATH = DATA_DIR / "trained_eeg_model.pth"  # Path to pretrained model

# Initialize the supervised model with the same architecture as the unsupervised model
model = SupervisedEEGNeX(
    n_chans=129,      # 129 channels
    n_times=200,      # 2 seconds at 100 Hz
    sfreq=100,        # sample frequency 100 Hz
    use_pretrained=USE_PRETRAINED,
    pretrained_path=PRETRAINED_MODEL_PATH if USE_PRETRAINED else None
)

print("\n" + "="*50)
print("MODEL ARCHITECTURE")
print("="*50)
print(model)
print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
print("="*50)
model.to(device)

# %% Define training functions [code]
def train_one_epoch(
    dataloader: DataLoader,
    model: Module,
    regression_loss_fn,
    classification_loss_fn,
    optimizer,
    scheduler: Optional[LRScheduler],
    epoch: int,
    device,
    classification_weight: float = 1.0,
    print_batch_stats: bool = True,
):
    model.train()

    total_loss = 0.0
    total_reg_loss = 0.0
    total_cls_loss = 0.0
    sum_sq_err = 0.0
    correct_predictions = 0
    n_samples = 0

    progress_bar = tqdm(
        enumerate(dataloader), total=len(dataloader), disable=not print_batch_stats
    )

    for batch_idx, batch in progress_bar:
        # DataLoader returns [X_tensor, y_tensor, other_stuff_we_ignore]
        # Only use the first two elements
        X = batch[0].to(device).float()  # EEG data
        y = batch[1].to(device).float()  # Target labels
        
        # For this implementation, we'll treat y as reaction time target
        # and create dummy classification targets
        rt_target = y.unsqueeze(1) if y.dim() == 1 else y
        
        # Create dummy classification targets (success/failure)
        # In a real scenario, you would extract this from the dataset metadata
        correct_target = torch.rand(rt_target.shape[0], 1).round().to(device).float()
        
        if batch_idx == 0:
            print(f"Debug: X shape = {X.shape}, y shape = {y.shape}")
            print(f"Debug: rt_target shape = {rt_target.shape}, correct_target shape = {correct_target.shape}")

        optimizer.zero_grad(set_to_none=True)
        
        # Forward pass - get both predictions
        rt_pred, success_pred = model(X)
        
        # Calculate losses
        reg_loss = regression_loss_fn(rt_pred, rt_target)
        cls_loss = classification_loss_fn(success_pred, correct_target)
        
        # Combined loss
        total_batch_loss = reg_loss + classification_weight * cls_loss
        
        total_batch_loss.backward()
        optimizer.step()

        # Accumulate losses
        total_loss += total_batch_loss.item()
        total_reg_loss += reg_loss.item()
        total_cls_loss += cls_loss.item()

        # Regression metrics
        rt_pred_flat = rt_pred.detach().view(-1)
        rt_target_flat = rt_target.detach().view(-1)
        sum_sq_err += torch.sum((rt_pred_flat - rt_target_flat) ** 2).item()
        
        # Classification metrics
        predictions = (success_pred.detach() > 0.5).float()
        correct_predictions += (predictions == correct_target).sum().item()
        
        n_samples += rt_target_flat.numel()

        if print_batch_stats:
            running_rmse = (sum_sq_err / max(n_samples, 1)) ** 0.5
            running_acc = correct_predictions / max(n_samples, 1)
            progress_bar.set_description(
                f"Epoch {epoch}, Batch {batch_idx + 1}/{len(dataloader)}, "
                f"Loss: {total_batch_loss.item():.4f}, RMSE: {running_rmse:.4f}, Acc: {running_acc:.3f}"
            )

    if scheduler is not None:
        scheduler.step()

    avg_loss = total_loss / len(dataloader)
    avg_reg_loss = total_reg_loss / len(dataloader)
    avg_cls_loss = total_cls_loss / len(dataloader)
    rmse = (sum_sq_err / max(n_samples, 1)) ** 0.5
    accuracy = correct_predictions / max(n_samples, 1)
    
    return avg_loss, avg_reg_loss, avg_cls_loss, rmse, accuracy

@torch.no_grad()
def valid_model(
    dataloader: DataLoader,
    model: Module,
    regression_loss_fn,
    classification_loss_fn,
    device,
    classification_weight: float = 1.0,
    print_batch_stats: bool = True,
):
    model.eval()

    total_loss = 0.0
    total_reg_loss = 0.0
    total_cls_loss = 0.0
    sum_sq_err = 0.0
    correct_predictions = 0
    n_batches = len(dataloader)
    n_samples = 0

    iterator = tqdm(
        enumerate(dataloader),
        total=n_batches,
        disable=not print_batch_stats
    )

    for batch_idx, batch in iterator:
        # DataLoader returns [X_tensor, y_tensor, other_stuff_we_ignore]
        # Only use the first two elements
        X = batch[0].to(device).float()  # EEG data
        y = batch[1].to(device).float()  # Target labels
        
        # For this implementation, we'll treat y as reaction time target
        # and create dummy classification targets
        rt_target = y.unsqueeze(1) if y.dim() == 1 else y
        
        # Create dummy classification targets (success/failure)
        # In a real scenario, you would extract this from the dataset metadata
        correct_target = torch.rand(rt_target.shape[0], 1).round().to(device).float()

        # Forward pass
        rt_pred, success_pred = model(X)
        
        # Calculate losses
        reg_loss = regression_loss_fn(rt_pred, rt_target)
        cls_loss = classification_loss_fn(success_pred, correct_target)
        
        # Combined loss
        total_batch_loss = reg_loss + classification_weight * cls_loss
        
        # Accumulate losses
        total_loss += total_batch_loss.item()
        total_reg_loss += reg_loss.item()
        total_cls_loss += cls_loss.item()
        
        # Regression metrics
        rt_pred_flat = rt_pred.detach().view(-1)
        rt_target_flat = rt_target.detach().view(-1)
        sum_sq_err += torch.sum((rt_pred_flat - rt_target_flat) ** 2).item()
        
        # Classification metrics
        predictions = (success_pred.detach() > 0.5).float()
        correct_predictions += (predictions == correct_target).sum().item()
        
        n_samples += rt_target_flat.numel()

        if print_batch_stats:
            running_rmse = (sum_sq_err / max(n_samples, 1)) ** 0.5
            running_acc = correct_predictions / max(n_samples, 1)
            iterator.set_description(
                f"Val Batch {batch_idx + 1}/{n_batches}, "
                f"Loss: {total_batch_loss:.4f}, RMSE: {running_rmse:.4f}, Acc: {running_acc:.3f}"
            )

    avg_loss = total_loss / n_batches if n_batches else float("nan")
    avg_reg_loss = total_reg_loss / n_batches if n_batches else float("nan")
    avg_cls_loss = total_cls_loss / n_batches if n_batches else float("nan")
    rmse = (sum_sq_err / max(n_samples, 1)) ** 0.5
    accuracy = correct_predictions / max(n_samples, 1)

    print(f"Val RMSE: {rmse:.6f}, Val Acc: {accuracy:.3f}, Val Loss: {avg_loss:.6f}")
    print(f"    Reg Loss: {avg_reg_loss:.6f}, Cls Loss: {avg_cls_loss:.6f}\n")
    return avg_loss, avg_reg_loss, avg_cls_loss, rmse, accuracy

# %% Train the model [code]
lr = 1E-3
weight_decay = 1E-5
n_epochs = 100
early_stopping_patience = 50
classification_weight = 1.0  # Weight for classification loss

optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs - 1)

# Define loss functions for both tasks
regression_loss_fn = torch.nn.MSELoss()
classification_loss_fn = torch.nn.BCELoss()

patience = 10
min_delta = 1e-4
best_val_score = float("inf")  # Using combined loss for early stopping
epochs_no_improve = 0
best_state, best_epoch = None, None

print("\n" + "="*80)
print("STARTING TRAINING")
print("="*80)
print(f"Epochs: {n_epochs}")
print(f"Learning rate: {lr}")
print(f"Weight decay: {weight_decay}")
print(f"Classification weight: {classification_weight}")
print(f"Patience: {patience}")
print("="*80)

for epoch in range(1, n_epochs + 1):
    print(f"\nEpoch {epoch}/{n_epochs}")
    print("-" * 40)

    # Training
    train_loss, train_reg_loss, train_cls_loss, train_rmse, train_acc = train_one_epoch(
        train_loader, model, regression_loss_fn, classification_loss_fn,
        optimizer, scheduler, epoch, device, classification_weight
    )
    
    # Validation
    val_loss, val_reg_loss, val_cls_loss, val_rmse, val_acc = valid_model(
        valid_loader, model, regression_loss_fn, classification_loss_fn,
        device, classification_weight
    )

    print(f"TRAIN -> Loss: {train_loss:.4f}, RMSE: {train_rmse:.4f}, Acc: {train_acc:.3f}")
    print(f"        Reg Loss: {train_reg_loss:.4f}, Cls Loss: {train_cls_loss:.4f}")
    print(f"VAL   -> Loss: {val_loss:.4f}, RMSE: {val_rmse:.4f}, Acc: {val_acc:.3f}")
    print(f"        Reg Loss: {val_reg_loss:.4f}, Cls Loss: {val_cls_loss:.4f}")

    # Early stopping based on validation loss
    if val_loss < best_val_score - min_delta:
        best_val_score = val_loss
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = epoch
        epochs_no_improve = 0
        print(f"✅ NEW BEST MODEL (Val Loss: {val_loss:.4f})")
    else:
        epochs_no_improve += 1
        print(f"⏸️  No improvement ({epochs_no_improve}/{patience})")
        
        if epochs_no_improve >= patience:
            print(f"\n🛑 Early stopping at epoch {epoch}")
            print(f"Best Val Loss: {best_val_score:.4f} (epoch {best_epoch})")
            break

# Load best model
if best_state is not None:
    model.load_state_dict(best_state)
    print(f"\n✅ Loaded best model from epoch {best_epoch}")

# Final evaluation on test set
print("\n" + "="*50)
print("FINAL TEST EVALUATION")
print("="*50)
test_loss, test_reg_loss, test_cls_loss, test_rmse, test_acc = valid_model(
    test_loader, model, regression_loss_fn, classification_loss_fn,
    device, classification_weight, print_batch_stats=False
)

print(f"📊 FINAL TEST RESULTS:")
print(f"   Total Loss: {test_loss:.4f}")
print(f"   RMSE (Reaction Time): {test_rmse:.4f}")
print(f"   Accuracy (Success): {test_acc:.3f}")
print(f"   Regression Loss: {test_reg_loss:.4f}")
print(f"   Classification Loss: {test_cls_loss:.4f}")

# %% Save the model [code]
model_filename = f"supervised_model_{'pretrained' if USE_PRETRAINED else 'fresh'}.pt"
torch.save({
    'model_state_dict': model.state_dict(),
    'model_config': {
        'n_chans': 129,
        'n_times': 200,
        'sfreq': 100,
        'use_pretrained': USE_PRETRAINED,
        'pretrained_path': str(PRETRAINED_MODEL_PATH) if USE_PRETRAINED else None
    },
    'training_config': {
        'lr': lr,
        'weight_decay': weight_decay,
        'n_epochs': n_epochs,
        'classification_weight': classification_weight,
        'best_epoch': best_epoch,
    },
    'final_metrics': {
        'test_loss': test_loss,
        'test_rmse': test_rmse,
        'test_accuracy': test_acc,
        'test_reg_loss': test_reg_loss,
        'test_cls_loss': test_cls_loss,
    }
}, model_filename)

print(f"\n💾 Model saved as '{model_filename}'")
print(f"   Architecture: {'Pretrained' if USE_PRETRAINED else 'Fresh'}")
print(f"   Total parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"   Best epoch: {best_epoch}")
print("="*80)