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
