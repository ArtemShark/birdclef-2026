# BirdCLEF+ 2026 — Audio Species Identification

Kaggle competition solution for identifying bird species from audio recordings. Built as a team project for the "Artificial Neural Networks" course at Warsaw University of Technology.

**Competition:** [BirdCLEF+ 2026](https://www.kaggle.com/competitions/birdclef-2026)

## Results

| Solution | Approach | Private LB Score |
|----------|----------|-----------------|
| Solution 1 | SED + EfficientNet-B0, single fold | 0.821 |
| Solution 2 | SED + pseudo-labeling (2 rounds) | 0.842 |

## Solution 1 — Baseline SED Model

A Sound Event Detection (SED) model built on top of EfficientNet-B0 using the `timm` library. Audio clips are converted to mel spectrograms and fed through the CNN backbone with attention-weighted pooling.

**Pipeline:**
- Audio loaded at 32kHz, split into 5-second chunks
- Mel spectrogram extraction (128 mel bands, fmin=20, fmax=16000)
- SpecAugment: frequency masking (20 bins) + time masking (40 frames)
- Mixup augmentation (p=0.5, alpha=0.5)
- 5-fold stratified CV, trained on fold 0
- AdamW optimizer with cosine annealing LR schedule

## Solution 2 — Pseudo-Labeling Pipeline

Extends Solution 1 with a two-round training approach using pseudo-labeled soundscape data from the competition's unlabeled test set.

**Round 1:** Train the SED model on labeled training data (same as Solution 1)

**Pseudo-labeling:** Run the trained model on unlabeled soundscape recordings, generate soft pseudo-labels for high-confidence predictions

**Round 2:** Retrain the model on labeled data + pseudo-labeled soundscapes (pseudo_weight=0.5), forcing the model to adapt to real-world recording conditions

This domain adaptation step improved the private LB from 0.821 to 0.842.

## Tech

Python, PyTorch, torchaudio, timm (EfficientNet-B0), mel spectrograms, SpecAugment, pseudo-labeling
