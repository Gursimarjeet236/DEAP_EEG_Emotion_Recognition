# EEG Emotion Recognition: Base vs. Proposed Multi-Scale Gated GCN Architecture on DEAP Dataset

An end-to-end framework for **EEG-based Emotion Recognition** using the multimodal **DEAP dataset**. This repository covers raw EEG signal ingestion, multi-band frequency filtering, overlapping temporal segmentation, Power Spectral Density (PSD) feature extraction, 2D scalp topographical mapping, and deep learning classification using both a baseline **TTARDGCN** and a proposed novel **DMSA-AFB-GCN** architecture.

---

## 📌 Table of Contents
- [Project Overview](#-project-overview)
- [Dataset Specifications](#-dataset-specifications)
- [Complete Preprocessing Pipeline](#-complete-preprocessing-pipeline)
  - [1. Data Loading & Channel Selection](#1-data-loading--channel-selection)
  - [2. Multi-Band Butterworth Filtering](#2-multi-band-butterworth-filtering)
  - [3. Sliding Window Segmentation](#3-sliding-window-segmentation)
  - [4. Power Spectral Density (PSD) Extraction](#4-power-spectral-density-psd-extraction)
  - [5. 2D Topographical Scalp Grid Mapping](#5-2d-topographical-scalp-grid-mapping)
  - [6. Label Binarization](#6-label-binarization)
- [Model Architectures](#-model-architectures)
  - [Base Model: TTARDGCN](#base-model-ttardgcn)
  - [Proposed Model: DMSA-AFB-GCN (Enhanced TTARDGCN)](#proposed-model-dmsa-afb-gcn-enhanced-ttardgcn)
  - [Key Architectural Differences](#key-architectural-differences)
- [Training & Evaluation Framework](#-training--evaluation-framework)
  - [Two-Stage Training Strategy](#two-stage-training-strategy)
  - [Hyperparameter Optimization (Optuna)](#hyperparameter-optimization-optuna)
  - [Class Imbalance & Stratification](#class-imbalance--stratification)
  - [Evaluation Protocols (Intra-Subject vs. Cross-Subject)](#evaluation-protocols-intra-subject-vs-cross-subject)
- [Repository Structure](#-repository-structure)
- [Installation & Requirements](#-installation--requirements)

---

## 🧠 Project Overview
Human emotion involves complex neurophysiological interactions across localized cortical regions and global neural networks. This project develops and benchmarks deep learning models capable of classifying multi-label emotional dimensions (**Valence**, **Arousal**, **Dominance**, **Liking**) directly from multi-channel EEG signals.

The repository systematically explores:
- **Frequency Bands**: Full Band (0.5–50 Hz), Delta (0.5–4 Hz), Theta (4–8 Hz), Alpha (8–13 Hz), Beta (13–30 Hz), Gamma (30–50 Hz).
- **Filter Orders**: 4th Order and 5th Order Butterworth Filters.
- **Window Segmentations**: 3-second, 5-second, and 7-second windows with/without overlap.
- **Deep Architectures**: Baseline CNN-Transformer-GCN vs. Proposed Dual-Attention U-Net Gated GCN.

---

## 📊 Dataset Specifications
- **Source**: [DEAP Dataset](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/) (Queen Mary University of London).
- **Participants**: 32 healthy subjects.
- **Trials**: 40 video trials per subject (60 seconds per trial + 3 seconds baseline).
- **Channels**: 32 EEG channels (10–20 international placement system) sampled at 128 Hz.
- **Emotional Labels**: Self-assessment ratings (1–9 continuous scale) across Valence, Arousal, Dominance, and Liking.

---

## ⚙️ Complete Preprocessing Pipeline

```
Raw DEAP (.dat) ──► 32 EEG Channels ──► Butterworth Bandpass (4th/5th Order)
                                                │
                                                ▼
                                   Temporal Windowing (3s / 5s / 7s)
                                                │
                                                ▼
                                    Welch PSD Extraction (129 Bins)
                                                │
                                                ▼
                                   9x9 Topographical Grid Mapping
                                                │
                                                ▼
                                Final Input Tensor: (N, 9, 9, 129)
```

### 1. Data Loading & Channel Selection
- `read_load_Deap.Dataset.py`: Extracts the first 32 channels (EEG channels), discarding the 8 peripheral physiological signals.
- `Raw_Labels.py`: Extracts the 4 primary continuous labels (Valence, Arousal, Dominance, Liking).

### 2. Multi-Band Butterworth Filtering
Located in `FILTERATION/`, signals are filtered into distinct frequency bands using zero-phase forward-backward filtering (`filtfilt`):
- **ALL BANDS**: 0.5 – 50.0 Hz
- **DELTA**: 0.5 – 4.0 Hz
- **THETA**: 4.0 – 8.0 Hz
- **ALPHA**: 8.0 – 13.0 Hz
- **BETA**: 13.0 – 30.0 Hz
- **GAMMA**: 30.0 – 50.0 Hz
- Evaluated with **4th Order** and **5th Order** Butterworth designs.

### 3. Sliding Window Segmentation
Located in `SEGMENTATION/`, continuous trials are segmented into fixed-length windows:
- **Lengths**: 3 seconds (384 samples), 5 seconds (640 samples), 7 seconds (896 samples).
- **Overlap**: Tested with **With Overlap** (stride = $0.8 \times \text{window length}$) and **Without Overlap** (stride = $\text{window length}$).

### 4. Power Spectral Density (PSD) Extraction
Located in `FEATURE EXTRACTION(PSD)/`, time-domain segments are converted to the frequency domain using **Welch’s Method**:
- Parameters: `fs = 128 Hz`, `nperseg = 256`.
- Produces $N_{\text{bins}} = (256 / 2) + 1 = 129$ frequency bins spanning 0 to 64 Hz (0.5 Hz resolution).

### 5. 2D Topographical Scalp Grid Mapping
Located in `MATRIX GENERATION/`, the 32 discrete 1D electrodes are mapped onto a symmetrical **$9 \times 9$ spatial grid** reflecting the international 10–20 electrode configuration:
- Electrodes placed at relative anatomical scalp locations with zero-padding in empty spaces.
- **Output Tensor Shape**: `(N_samples, 9, 9, 129)`.

### 6. Label Binarization
Located in `LABELS GENERATION/`, continuous self-assessment scores (1–9) are thresholded:
$$\text{Class} = \begin{cases} 1 (\text{High}), & \text{score} \ge 5.0 \\ 0 (\text{Low}), & \text{score} < 5.0 \end{cases}$$

---

## 🤖 Model Architectures

```
                    ┌─────────────────────────────────────────────────────────────┐
                    │                      Input: (B, 9, 9, 129)                  │
                    └──────────────────────────────┬──────────────────────────────┘
                                                   │
                                                   ▼
                    ┌─────────────────────────────────────────────────────────────┐
                    │                Parallel 2D-CNNs + Downsampling              │
                    │               Output Shape: (B, 16 Nodes, 96 Feat)          │
                    └──────────────────────────────┬──────────────────────────────┘
                                                   │
                ┌──────────────────────────────────┴──────────────────────────────────┐
                │                                                                     │
                ▼                                                                     ▼
┌──────────────────────────────┐                                    ┌──────────────────────────────────┐
│      BASE MODEL (TARBlock)   │                                    │    PROPOSED MODEL (TARBlock)     │
│                              │                                    │                                  │
│ • Single Transformer Encoder │                                    │ • Dual Attention (DMSA)          │
│ • Direct Output: 16 Nodes    │                                    │ • Learnable Gated Fusion         │
│                              │                                    │ • U-Net Encoder-Decoder (AFB)    │
│                              │                                    │ • Compressed Output: 4 Super-Nodes│
└───────────────┬──────────────┘                                    └─────────────────┬────────────────┘
                │                                                                     │
                ▼                                                                     ▼
┌──────────────────────────────┐                                    ┌──────────────────────────────────┐
│          BASE GCN            │                                    │           PROPOSED GCN           │
│                              │                                    │                                  │
│ • 16x16 Dynamic Adjacency    │                                    │ • 4x4 Macro-Hub Adjacency        │
│ • Chebyshev Spectral Conv    │                                    │ • Chebyshev Spectral Conv        │
│ • Global Pooling -> (B, 4)   │                                    │ • Global Pooling -> (B, 4)       │
└──────────────────────────────┘                                    └──────────────────────────────────┘
```

### Base Model: TTARDGCN
1. **Parallel 2D-CNN**: Dual convolution paths (`kernel_size=2`) followed by stride-2 downsampling to produce feature maps of shape `(B, 96, 4, 4)`.
2. **Flattened Sequence**: Reshaped into a 16-token sequence with 96 features each: `(B, 16, 96)`.
3. **Transformer Encoder**: Single-stream self-attention across frequency-spatial tokens.
4. **Dynamic Adjacency**: Computes pairwise cosine similarity between the 16 node embeddings:
   $$A_{ij} = \frac{x_i \cdot x_j}{\|x_i\| \|x_j\|}$$
5. **Chebyshev Graph Convolution**: Calculates normalized graph Laplacians ($L = I - D^{-1/2} A D^{-1/2}$) and higher-order Chebyshev recurrence polynomials:
   $$T_0(L) = I, \quad T_1(L) = L, \quad T_k(L) = 2 L T_{k-1}(L) - T_{k-2}(L)$$
6. **Classification**: Global average pooling across 16 nodes to produce `(B, 4)` logits.

---

### Proposed Model: DMSA-AFB-GCN (Enhanced TTARDGCN)
The proposed architecture introduces two major modules inside `TARBlock`:

#### 1. Dual Multi-Head Self-Attention (DMSA) with Gated Fusion
- Replaces the single transformer with two parallel multi-head attention streams: `spatial_attn` and `temporal_attn`.
- **Gated Fusion Unit**: A parameterized gating layer $G \in [0, 1]$ adaptively balances attention pathways:
  $$\text{Fused} = G \odot \text{SA}(X) + (1 - G) \odot \text{TA}(X)$$

#### 2. Attention Fusion Block (AFB: U-Net Encoder-Decoder)
- **Encoder (Downsampling)**: Converts the $4 \times 4$ attention grid down to $2 \times 2$ ($e_1$), then to $1 \times 1$ (bottleneck). The $1 \times 1$ bottleneck captures **global whole-brain emotional state** while filtering out localized channel noise.
- **Decoder (Upsampling with Skip Connection)**: Upsamples the $1 \times 1$ bottleneck back to $2 \times 2$ and concatenates it with $e_1$ (skip connection):
  $$\text{Decoder Output} = \text{Conv}\Big(\big[\text{Upsampled Bottleneck} \,\|\, e_1\big]\Big)$$
- **Output**: Generates **4 refined Super-Nodes** representing major cortical quadrants (Left Anterior, Right Anterior, Left Posterior, Right Posterior).

#### 3. Macro-Hub Chebyshev GCN
- Operates on a clean **$4 \times 4$ Adjacency Matrix**, modeling macro-level functional connectivity and inter-hemispheric asymmetry (Frontal Alpha Asymmetry) without interference from noisy border padding.

---

### Key Architectural Differences

| Component | Base Model (`TTARDGCN`) | Proposed Model (`DMSA-AFB-GCN`) |
|---|---|---|
| **Attention Mechanism** | Single Transformer Encoder | Dual Multi-Head Attention (DMSA) + Gated Fusion |
| **Spatial Refinement** | None (Direct flatten) | U-Net Encoder-Decoder (AFB) with Skip Connections |
| **GCN Nodes** | 16 discrete electrode patches | 4 functional brain quadrant super-nodes |
| **Adjacency Matrix** | $16 \times 16$ | $4 \times 4$ |
| **Noise Resilience** | Sensitive to local channel noise | Bottleneck denoising + multi-scale fusion |

---

## 🚀 Training & Evaluation Framework

### Two-Stage Training Strategy
To prevent unstable joint gradient updates between the Transformer and GCN:
1. **Stage 1 (TAR Pre-training)**:
   - GCN is frozen (`requires_grad = False`).
   - The TAR block is trained using a composite loss function:
     $$\mathcal{L}_{\text{Stage 1}} = \alpha \cdot \mathcal{L}_{\text{BCE}} + \beta \cdot \mathcal{L}_{\text{Contextual}}$$
   - $\mathcal{L}_{\text{Contextual}}$ penalizes collinearity between node representations, forcing diverse feature learning.
2. **Stage 2 (GCN Training)**:
   - TAR block is frozen (`requires_grad = False`).
   - GCN is trained on high-level graph connectivity using standard classification loss.

### Hyperparameter Optimization (Optuna)
- Integrated via `optuna_optimize.py` / `new_optuna_optimize.py`.
- Explores optimal configurations for: `hidden_dim`, `nhead`, `dropout_tar1`, `dropout_tar2`, `dropout_gcn`, `dim_feedforward`, `num_layers`, `conv_channels`, `cheb_k`, learning rates, and loss weights ($\alpha, \beta$).

### Class Imbalance & Stratification
- **Multi-label Stratified Split**: Concatenates binary label vectors into unique identifier strings (`"1011"`, `"0010"`) to maintain exact class proportions across train, validation, and test partitions.
- **Weighted BCE Loss**: Uses `nn.BCEWithLogitsLoss(pos_weight=...)` to scale gradient penalties for minority class occurrences.

### Evaluation Protocols (Intra-Subject vs. Cross-Subject)
1. **Intra-Subject (Subject-Dependent)**:
   - `base_intra_subject.py` / `new_intra_subject.py`
   - Individual models tuned and evaluated per subject ($80/20$ train/test partition).
2. **Cross-Subject (Subject-Independent)**:
   - `base_cross_subject.py` / `new_cross_subject.py`
   - **Leave-One-Subject-Out (LOSO)** cross-validation across all 32 subjects.

### Generated Metrics & Visualizations:
- **Metrics**: Accuracy, Precision, Recall (Sensitivity), Specificity, Macro F1-Score, Cohen's Kappa.
- **Plots**: Loss Curves, Accuracy Curves, Multi-label Confusion Matrices, ROC-AUC Curves.

---


---

## 📈 Results & Performance

The **Proposed Model (DMSA-AFB-GCN)** demonstrates a massive improvement over the baseline TTARDGCN across all configurations, essentially solving the cross-subject generalization bottleneck inherent in EEG analysis.

### Overall Highlights
* **Best Configuration:** Proposed Model on **ALL BANDS** with **3-second windows** (Intra-Subject).
* **Peak Accuracy:** **95.79%** (F1-Score: 0.96)
* **Cross-Subject Breakthrough:** Improved ALL BANDS Cross-Subject accuracy from **70.89% to 90.99%** (+20.1% leap).
* **Frequency Dominance:** High-frequency bands (Gamma: 95.17%, Beta: 95.16%) vastly outperformed low-frequency bands, aligning with neuroscientific principles of emotional arousal.

### Detailed Metrics by Frequency Band

#### All Bands
| Model | Segmentation | Evaluation | Accuracy | F1-Score | Precision | Sensitivity | Specificity | Kappa |
|---|---|---|---|---|---|---|---|---|
| Base | 3s | Cross | 70.89% | 0.68 | 0.73 | 0.68 | 0.41 | 0.37 |
| Base | 5s | Cross | 70.61% | 0.67 | 0.73 | 0.67 | 0.40 | 0.37 |
| Base | 7s | Cross | 66.14% | 0.60 | 0.70 | 0.62 | 0.26 | 0.26 |
| Proposed | 3s | Cross | 90.99% | 0.91 | 0.91 | 0.90 | 0.86 | 0.81 |
| Proposed | 5s | Cross | 85.29% | 0.85 | 0.86 | 0.84 | 0.75 | 0.70 |
| Proposed | 7s | Cross | 83.16% | 0.82 | 0.84 | 0.82 | 0.71 | 0.65 |
| Base | 3s | Intra | 87.64% | 0.87 | 0.88 | 0.87 | 0.80 | 0.74 |
| Base | 5s | Intra | 83.99% | 0.83 | 0.84 | 0.83 | 0.72 | 0.66 |
| Base | 7s | Intra | 83.61% | 0.83 | 0.84 | 0.83 | 0.71 | 0.66 |
| Proposed | 3s | Intra | 95.79% | 0.96 | 0.96 | 0.96 | 0.93 | 0.91 |
| Proposed | 5s | Intra | 92.95% | 0.93 | 0.93 | 0.92 | 0.87 | 0.85 |
| Proposed | 7s | Intra | 92.35% | 0.92 | 0.93 | 0.92 | 0.85 | 0.84 |

#### Gamma Band
| Model | Segmentation | Evaluation | Accuracy | F1-Score | Precision | Sensitivity | Specificity | Kappa |
|---|---|---|---|---|---|---|---|---|
| Base | 3s | Cross | 70.12% | 0.67 | 0.72 | 0.67 | 0.40 | 0.36 |
| Base | 5s | Cross | 64.24% | 0.56 | 0.69 | 0.59 | 0.21 | 0.20 |
| Base | 7s | Cross | 59.52% | 0.46 | 0.64 | 0.54 | 0.09 | 0.08 |
| Proposed | 3s | Cross | 91.80% | 0.92 | 0.92 | 0.91 | 0.87 | 0.83 |
| Proposed | 5s | Cross | 86.35% | 0.86 | 0.86 | 0.86 | 0.78 | 0.72 |
| Proposed | 7s | Cross | 86.78% | 0.86 | 0.87 | 0.86 | 0.78 | 0.73 |
| Base | 3s | Intra | 86.55% | 0.86 | 0.87 | 0.86 | 0.79 | 0.72 |
| Base | 5s | Intra | 82.56% | 0.81 | 0.83 | 0.81 | 0.68 | 0.63 |
| Base | 7s | Intra | 80.64% | 0.79 | 0.82 | 0.79 | 0.64 | 0.59 |
| Proposed | 3s | Intra | 95.17% | 0.95 | 0.95 | 0.95 | 0.92 | 0.90 |
| Proposed | 5s | Intra | 91.95% | 0.92 | 0.92 | 0.91 | 0.86 | 0.83 |
| Proposed | 7s | Intra | 91.11% | 0.91 | 0.91 | 0.91 | 0.84 | 0.82 |

#### Beta Band
| Model | Segmentation | Evaluation | Accuracy | F1-Score | Precision | Sensitivity | Specificity | Kappa |
|---|---|---|---|---|---|---|---|---|
| Base | 3s | Cross | 70.95% | 0.68 | 0.73 | 0.68 | 0.42 | 0.38 |
| Base | 5s | Cross | 68.63% | 0.64 | 0.72 | 0.65 | 0.34 | 0.32 |
| Base | 7s | Cross | 66.92% | 0.61 | 0.71 | 0.63 | 0.29 | 0.28 |
| Proposed | 3s | Cross | 90.23% | 0.90 | 0.90 | 0.90 | 0.85 | 0.80 |
| Proposed | 5s | Cross | 84.59% | 0.84 | 0.85 | 0.84 | 0.75 | 0.68 |
| Proposed | 7s | Cross | 82.00% | 0.81 | 0.82 | 0.81 | 0.68 | 0.63 |
| Base | 3s | Intra | 85.99% | 0.85 | 0.86 | 0.85 | 0.79 | 0.71 |
| Base | 5s | Intra | 82.53% | 0.82 | 0.83 | 0.81 | 0.70 | 0.63 |
| Base | 7s | Intra | 82.88% | 0.82 | 0.84 | 0.82 | 0.70 | 0.64 |
| Proposed | 3s | Intra | 95.16% | 0.95 | 0.95 | 0.95 | 0.92 | 0.90 |
| Proposed | 5s | Intra | 91.24% | 0.91 | 0.92 | 0.91 | 0.85 | 0.82 |
| Proposed | 7s | Intra | 92.92% | 0.93 | 0.94 | 0.92 | 0.87 | 0.85 |

#### Alpha Band
| Model | Segmentation | Evaluation | Accuracy | F1-Score | Precision | Sensitivity | Specificity | Kappa |
|---|---|---|---|---|---|---|---|---|
| Base | 3s | Cross | 62.49% | 0.53 | 0.67 | 0.57 | 0.17 | 0.16 |
| Base | 5s | Cross | 60.89% | 0.49 | 0.67 | 0.55 | 0.11 | 0.12 |
| Base | 7s | Cross | 60.14% | 0.46 | 0.68 | 0.54 | 0.08 | 0.09 |
| Proposed | 5s | Cross | 70.07% | 0.66 | 0.72 | 0.67 | 0.39 | 0.36 |
| Proposed | 7s | Cross | 72.41% | 0.70 | 0.75 | 0.70 | 0.45 | 0.41 |
| Base | 3s | Intra | 73.82% | 0.72 | 0.75 | 0.71 | 0.49 | 0.44 |
| Base | 5s | Intra | 72.57% | 0.70 | 0.74 | 0.70 | 0.47 | 0.41 |
| Base | 7s | Intra | 73.06% | 0.70 | 0.76 | 0.70 | 0.45 | 0.42 |
| Proposed | 3s | Intra | 83.67% | 0.83 | 0.84 | 0.82 | 0.71 | 0.66 |
| Proposed | 5s | Intra | 82.49% | 0.81 | 0.84 | 0.81 | 0.67 | 0.63 |
| Proposed | 7s | Intra | 81.83% | 0.80 | 0.84 | 0.80 | 0.64 | 0.62 |

#### Theta Band
| Model | Segmentation | Evaluation | Accuracy | F1-Score | Precision | Sensitivity | Specificity | Kappa |
|---|---|---|---|---|---|---|---|---|
| Base | 3s | Cross | 61.08% | 0.49 | 0.67 | 0.55 | 0.12 | 0.12 |
| Base | 5s | Cross | 59.36% | 0.44 | 0.67 | 0.53 | 0.07 | 0.07 |
| Base | 7s | Cross | 60.61% | 0.48 | 0.68 | 0.55 | 0.10 | 0.11 |
| Proposed | 3s | Cross | 69.64% | 0.66 | 0.72 | 0.66 | 0.38 | 0.34 |
| Proposed | 5s | Cross | 65.99% | 0.60 | 0.70 | 0.62 | 0.26 | 0.25 |
| Proposed | 7s | Cross | 68.50% | 0.64 | 0.71 | 0.65 | 0.34 | 0.32 |
| Base | 5s | Intra | 72.83% | 0.70 | 0.74 | 0.70 | 0.49 | 0.42 |
| Base | 7s | Intra | 71.79% | 0.68 | 0.74 | 0.69 | 0.45 | 0.40 |
| Proposed | 3s | Intra | 81.58% | 0.80 | 0.83 | 0.80 | 0.66 | 0.61 |
| Proposed | 5s | Intra | 78.80% | 0.77 | 0.80 | 0.77 | 0.58 | 0.55 |
| Proposed | 7s | Intra | 79.46% | 0.77 | 0.82 | 0.77 | 0.57 | 0.56 |

#### Delta Band
| Model | Segmentation | Evaluation | Accuracy | F1-Score | Precision | Sensitivity | Specificity | Kappa |
|---|---|---|---|---|---|---|---|---|
| Base | 3s | Cross | 61.41% | 0.50 | 0.68 | 0.56 | 0.13 | 0.13 |
| Base | 5s | Cross | 58.94% | 0.43 | 0.67 | 0.53 | 0.06 | 0.06 |
| Base | 7s | Cross | 59.18% | 0.43 | 0.69 | 0.53 | 0.06 | 0.07 |
| Proposed | 3s | Cross | 70.48% | 0.67 | 0.73 | 0.67 | 0.39 | 0.36 |
| Proposed | 5s | Cross | 66.30% | 0.60 | 0.70 | 0.62 | 0.27 | 0.26 |
| Proposed | 7s | Cross | 66.80% | 0.61 | 0.71 | 0.63 | 0.28 | 0.27 |
| Base | 5s | Intra | 70.74% | 0.66 | 0.74 | 0.67 | 0.40 | 0.36 |
| Base | 7s | Intra | 70.62% | 0.65 | 0.74 | 0.67 | 0.37 | 0.36 |
| Proposed | 3s | Intra | 80.72% | 0.79 | 0.82 | 0.79 | 0.64 | 0.59 |
| Proposed | 5s | Intra | 77.37% | 0.75 | 0.79 | 0.75 | 0.57 | 0.52 |
| Proposed | 7s | Intra | 78.58% | 0.76 | 0.81 | 0.76 | 0.55 | 0.54 |


---

## 📂 Repository Structure

```text
├── Base_Tuned_Model/               # Base Architecture Models & Training
│   ├── ALL BANDS/                  # Full Band configurations (0.5–50 Hz)
│   │   ├── 4 Order Filter/         # 4th-order Butterworth
│   │   │   ├── With Overlap/       # 3s, 5s, 7s windowing
│   │   │   └── Without Overlap/    # Non-overlapping windowing
│   │   └── 5 Order Filter/         # 5th-order Butterworth
│   ├── ALPHA BAND/                 # 8–13 Hz configurations
│   ├── BETA BAND/                  # 13–30 Hz configurations
│   ├── DELTA BAND/                 # 0.5–4 Hz configurations
│   ├── GAMMA BAND/                 # 30–50 Hz configurations
│   └── THETA BAND/                 # 4–8 Hz configurations
│
├── Proposed_Tuned_Model/           # Proposed DMSA-AFB-GCN Models & Training
│   ├── ALL BANDS/                  # Full Band configurations
│   │   └── 4 Order Filter/
│   │       └── With Overlap/
│   │           └── 3 Sec Segmentation/
│   │               ├── Proposed_TARDGCN_MODULE.py   # Proposed Model Architecture
│   │               ├── Important_Functions.py       # Loss, Training & Evaluation functions
│   │               ├── new_optuna_optimize.py       # Hyperparameter search logic
│   │               ├── new_intra_subject.py         # Subject-dependent training
│   │               └── new_cross_subject.py         # Subject-independent LOSO training
│   ├── ALPHA BAND/
│   ├── BETA BAND/
│   ├── DELTA BAND/
│   ├── GAMMA BAND/
│   └── THETA BAND/
│
├── FILTERATION/                    # Butterworth Bandpass Filtering scripts
├── SEGMENTATION/                   # Multi-window sliding segmentation scripts
├── LABELS GENERATION/              # Binarization and label concatenation scripts
├── FEATURE EXTRACTION(PSD)/        # Welch's PSD calculation scripts
├── MATRIX GENERATION/              # 1D to 2D (9x9) topographical mapping scripts
├── Raw_Labels.py                   # Initial label extraction from raw DEAP
└── read_load_Deap.Dataset.py       # Initial EEG array extraction from raw DEAP
```

---

## 💻 Installation & Requirements

### Dependencies
```bash
pip install torch torchvision torchaudio
pip install numpy pandas scipy scikit-learn
pip install optuna matplotlib seaborn torchinfo
```

### Execution Example
To run the proposed model with intra-subject evaluation on 3-second overlapping segments (All Bands, 4th Order):
```bash
cd "Proposed_Tuned_Model/ALL BANDS/4 Order Filter/With Overlap/3 Sec Segmentation"
python new_intra_subject.py
```
Outputs and plots will automatically be compiled and exported to `Results.zip`.
