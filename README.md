# 🧠 Self-Supervised EEG Representation Learning

This repository was intended as an entry to a ["EEG 2025 Foundation challenge"](https://eeg2025.github.io/).
The main goal of this repository is an attempt to explore the benefits of unsupervised (more specifically contrastive) learning
with data augumentation, potentially combined with masked reconstruction to obtain highest possible degree of generalization.

# 🗂️ Data structure
Data is loaded using available EEGDash libraries that handle loading from AWS server into standardized bdf format.
Tasks consists of seriess of passive and active tasks (depending if subject is performing a tasks or just being exposed to stimulus)
and is is divided into mutliple releases, as shown on the image below. (more information is available on the challenge webiste)

EEG Data for each subject consists of 128 (+1) channel, and is later divided into 2s timewindows, that will be used as input for inference. 

<img width="3392" height="2131" alt="workflow" src="https://github.com/user-attachments/assets/f8582183-4c0d-4efb-aac5-d0361c403b3c" />

# 📝 Challenge 1 Task and underlying theory

Challenge 1 focuses on using pretraining on passive task SuS Surround Suppression (Four flashing peripheral disks with contrasting background)
with goal of obtaining sufficiently good timeseries and cross-channel generalizations that would improve performance on downstream task of
classification and regression prediction tasks (user reponse time and if response correct/false) in a Contrast Change Detection (CCD) Task,
where the goal was identifying dominant contrast in co-centric flickering grated disks.

This concept of using available unlabled data for obtaining a good, generalized representation in latent space as a starting point for
use in later downstream task tuning is not new and has shown a lot of promise across variety of tasks. 

Good overview SimCLR, as one representative algorith of this kind can be found ["here"](https://amitness.com/posts/simclr).

<img width="3227" height="2583" alt="sensors-23-04221-g001" src="https://github.com/user-attachments/assets/e9f37d49-1584-4c18-a5cb-fb2ebe904e71" />

When creating similar aka "positive" data pairs for contrastive learning, whos distance in latent space a network is trying to minimize as a part of loss function minimization,
few types of data augumentation is applied on the original time series, such as additive noise, random scaling, time shift, time strech etc.

This should in theory lead to good, generalized representation that captures relevant dynamics and is insensitive to random variations.

<img width="997" height="435" alt="data-augumentation" src="https://github.com/user-attachments/assets/6059cb4d-7852-4119-aa7b-0695339e24cc" />

## 🧠⃤ Network architecture

EEGNet/EEGNex has been chosen as a starting point for further explorations into the topic since it was used in multiple related papers with good 
success. EEGNet and its modern extension EEGNeX are compact convolutional neural network architectures specifically designed for EEG decoding.
This design matches known EEG physiology while keeping the model extremely lightweight (typically 20k–200k parameters, depending on variant), 
making it ideal for self-supervised learning where stability and generalization are crucial. 

EEGNeX extends the original EEGNet with residual connections, larger receptive fields, and improved feature extraction while maintaining similar parameter efficiency. 
Both architectures are effective as generic EEG feature encoders for contrastive, masked, or hybrid pretraining.

Short layer overview:
 - Temporal Convolution – learns frequency-selective filters (like learnable bandpass filters) independently for each channel.
 - Depthwise Spatial Convolution – learns spatial filters across electrodes, capturing topographic patterns.
 - Separable Convolution – efficiently mixes temporal and spatial information with very few parameters.
 - Residual Blocks (EEGNeX) – improve stability and allow deeper feature extraction without overfitting.

![eegnex](https://github.com/user-attachments/assets/c055029d-2391-457f-a656-371876b586a5)

For more info on EEGNex architecture and Braincode specific implementation, check out the [Braincode reference page](https://braindecode.org/stable/generated/braindecode.models.EEGNeX.html)

## Data Visualization
Prior to downstream task training on labeled data, it would be interesting to show clustering of similar stimulus close together in the representation space.
Similar reserches have been done on sleep phase categorization using EEGNex and contrastive learning as shown below:

![1-s2 0-S0361923025000188-gr4](https://github.com/user-attachments/assets/c7ed6a25-dadb-4925-8e30-cd42657f38a3)

Scripts and external references for this are still WIP.

## 🏗 Results Overview

As the model, during the contrastive training learns the similarity between the positive pairs (reducing effectively the  distance between their latent representation), similarity matrix is expected to resemble less of a noise-like pattern, and instead contain more structure, and most notably, feature two strongly positive diagonals that represent two differently augumented versions of the same sample (besides the main diagonal which is similarity of a sample with itself == 1)

Image below shows a structure after ~60 epochs of training.

<img width="1609" height="767" alt="similarity_matrix _training" src="https://github.com/user-attachments/assets/fd2267a7-e7f2-49d2-93db-c9dc078e665a" />
Image: Similarity model of the untrained model (on the left), as well as the model after 300 Epoch of contrastive learning

Exact training and validation loss evolution per epoch shown below:

<img width="1501" height="817" alt="contrastive_loss_curve" src="https://github.com/user-attachments/assets/8edc2588-f399-4e9f-b71e-fb4c8bc330ab" />


## 🏗 Project Structure

```text
.
├── utils.py                   # general helper scripts
├── augumentations.py          # funcions to augument data and create positive learning pairs
├── EEGNex.py                  # Wrapper for Braincode libraries EEGNex implementation
├── pretraining_model.py       # Defintion of model for unsupervised pretraining learning
├── check_buffer_content.py    # Debugging script which helps visualize and analyse the buffer content
├── ...                        # There are some redundant testing/visualization scripts, some still to be removed
└── README.md
```

## 📄Publication references

TBD
