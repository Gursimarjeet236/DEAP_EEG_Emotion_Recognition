# EEG-Based Emotion Recognition using TTARDGCN on the DEAP Dataset

This repository contains a complete deep learning pipeline for **EEG-based Emotion Recognition**. It processes raw physiological data from the [DEAP dataset](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/), extracts Power Spectral Density (PSD) features, maps them to a spatial scalp grid, and classifies human emotions (Valence, Arousal, Dominance, Liking) using a hybrid **Temporal-Attention Representation Dynamic Graph Convolutional Network (TTARDGCN)**.

---

## 🧠 Project Overview
Human emotions are complex states reflected in brainwave (EEG) rhythms. This project aims to accurately predict a subject's emotional state by analyzing their EEG signals while watching music videos. 

The core of this project is the **TTARDGCN model**, which tackles two major challenges in EEG analysis:
1. **Frequency/Temporal features:** Captured using 2D-CNNs and a Transformer Encoder.
2. **Global Spatial brain connectivity:** Captured by dynamically generating a brain graph (Adjacency Matrix) and performing Chebyshev Graph Convolutions to share data across brain regions.

---

## ⚙️ Preprocessing Pipeline
The raw DEAP `.dat` files are processed through a strict pipeline to generate the final `(N, 9, 9, 129)` 4D tensors used for training.

1. **Extraction:** Loads the preprocessed Python DEAP files, isolating the **32 EEG channels** and discarding peripheral signals. Extracts the 4 emotion labels (Valence, Arousal, Dominance, Liking).
2. **Bandpass Filtering:** Applies a **4th-order Butterworth Filter (0.5 Hz - 50.0 Hz)** to remove drift and high-frequency noise.
3. **Segmentation:** The 60-second EEG trials are sliced into **3-second overlapping segments** (stride = 0.8 * window size) to increase the dataset size and capture transient emotional spikes.
4. **Label Binarization:** Continuous emotional ratings (scale 1-9) are converted to binary classes (High/Low) using a threshold of `≥ 5`.
5. **Feature Extraction (PSD):** Welch's method converts the time-domain signals into the frequency domain, generating **129 power frequency bins** per electrode.
6. **Spatial 4D Mapping:** The 32 1D electrodes are mapped onto a **9x9 2D spatial grid**, mimicking the physical 10-20 international scalp layout.

---

## 🤖 Model Architecture (TTARDGCN)
The network operates in two distinct stages:

### 1. TAR Block (Temporal-Attention Representation)
* **CNNs:** Scans the 9x9 scalp grid to extract local spatial patterns between neighboring electrodes.
* **Transformer Encoder:** Flattens the grid into 16 "nodes" and uses Self-Attention to find the most critical frequency rhythms responsible for the emotion.

### 2. Dynamic GCN Block (Graph Convolution)
* **Dynamic Adjacency:** Mathematically calculates connection strengths between the 16 nodes using Cosine Similarity.
* **Laplacians & Chebyshev Polynomials:** Calculates Graph Laplacians and uses Chebyshev mathematical routing to allow nodes to share information $K$-steps across the brain instantly.
* **Classification:** Global Average Pooling reduces the graph to a single summary vector, which is passed through 4 parallel Dense layers to predict the 4 emotion dimensions.

---

## 🚀 Training & Evaluation
Because EEG signals vary drastically between individuals, the model includes scripts for both **Intra-Subject** (personalized AI) and **Cross-Subject** (generalized AI) learning.

### Key Training Features:
* **Two-Stage Training:** The TAR block is trained first using a combined Classification + Contextual Loss (forcing nodes to learn distinct features). The GCN is trained second while the TAR is frozen.
* **Hyperparameter Tuning:** Uses **Optuna** to autonomously search for the optimal learning rates, dropout rates, and network depths.
* **Imbalance Handling:** Utilizes `stratify` in train/test splits and PyTorch's `BCEWithLogitsLoss(pos_weight)` to heavily penalize the network for missing rare/minority emotions, completely preventing "lazy" majority-class guessing.

### Core Scripts:
* `Base_Tuned_Model/.../base_intra_subject.py`: Trains and evaluates 32 separate, highly personalized models for each individual subject.
* `Base_Tuned_Model/.../base_cross_subject.py`: Trains a generalized model using a **Leave-One-Subject-Out (LOSO)** cross-validation strategy.

---

## 📊 Results & Output
The evaluation scripts automatically generate a comprehensive `Results/` directory (zipped at runtime) containing:
* **Accuracy & Loss Curves** per fold/subject.
* **ROC Curves (AUC)** for all 4 emotion labels.
* **Multi-label Confusion Matrices.**
* **Classification Reports** (F1-Score, Precision, Recall, Specificity, Cohen's Kappa).

---

## 📂 Directory Structure
*Note: Ignored files like raw data, grouped subjects, and temporary conversion scripts are excluded from this repository structure.*

```text
├── Base_Tuned_Model/
│   └── ALL BANDS/
│       └── 4 Order Filter/
│           └── With Overlap/
│               └── 3 Sec Segmentation/
│                   ├── TUNED_TARDGCN_MODULE.py   # Core PyTorch Model Architecture
│                   ├── base_model_important_func.py  # Training loops, Loss math, Plotting
│                   ├── optuna_optimize.py        # Hyperparameter search logic
│                   ├── base_intra_subject.py     # Personalized training script
│                   └── base_cross_subject.py     # Generalized LOSO training script
├── FILTERATION/           # Butterworth bandpass filtering scripts
├── SEGMENTATION/          # 3-second overlapping sliding window scripts
├── LABELS GENERATION/     # Label stacking and binarization scripts
├── FEATURE EXTRACTION/    # Welch's PSD calculation scripts
├── MATRIX GENERATION/     # 32-electrode to 9x9 spatial grid mapping scripts
├── Raw_Labels.py          # Extracts baseline labels from DEAP .dat
└── read_load_Deap.Dataset.py # Extracts raw EEG data from DEAP .dat
```
