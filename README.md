# Chest X-Ray Image Classification

**Author:** Md. Farhan Uddin Jibon

An end-to-end Computer Vision and Deep Learning pipeline designed to classify pediatric chest X-ray radiographs into three classes: **Normal**, **Bacterial Pneumonia**, and **Viral Pneumonia**.

---

## 📌 Project Overview
- **Dataset:** 5,856 pediatric chest X-ray images (patients aged 1–5 years).
- **Target Classes:**
  1. `Normal`
  2. `Bacterial Pneumonia`
  3. `Viral Pneumonia`
- **Architecture:** Custom Dual-Branch Convolutional Neural Network (CNN) + Vision Transformer (ViT) hybrid classifier trained from scratch.
- **Explainable AI (XAI):** CNN-branch Grad-CAM activation maps paired with full-model occlusion sensitivity heatmaps for qualitative interpretability.

---

## 🏗️ Workflow & Pipeline

1. **Data Loading & Exploratory Profiling:**
   - Multi-backend image decoding verification (OpenCV, Pillow, TensorFlow).
   - Quantifying and plotting class imbalance across splits.
   - Auditing image dimensions, aspect ratios, file formats, and basic image-quality indicators.

2. **Image Preprocessing & Augmentation:**
   - Contrast and detail enhancement (adaptive gamma correction, CLAHE, unsharp masking, and Fourier high-frequency filtering).
   - Noise suppression (3 × 3 spatial average and median filtering) with unsupervised lung-region masking and morphological refinement.
   - Standardized 384 × 384 resizing with padding and training-only augmentation (rotation, horizontal flip, and zoom).
   - Patient-grouped stratified splitting to prevent patient-level data leakage.

3. **Model Implementation & Optimization:**
   - **Local CNN Branch:** Extracts localized focal opacities and textural lung features.
   - **Vision Transformer (ViT) Branch:** Encodes non-overlapping image patches through multi-head self-attention to capture broader global context.
   - **Softmax Classification Head:** Produces three-class probabilities trained under categorical cross-entropy with class balancing and validation-only post-training optimization (TTA + thresholds).

4. **Evaluation Metrics:**
   - Single-pass evaluation on 624 held-out preprocessed test radiographs.
   - Reported metrics: Accuracy, Macro/Weighted Precision, Recall, F1-score, Cross-entropy, and Confusion Matrices.
   - Directional cross-pneumonia error breakdown (`Bacterial` vs. `Viral`).

5. **Visualization & Explainable AI (XAI):**
   - Training and validation accuracy/loss curves across epochs.
   - Confusion matrices displayed as raw counts and row-normalized percentages.
   - Representative correct/misclassified cases, CNN Grad-CAM maps, and full-hybrid occlusion sensitivity heatmaps.

---

## 📂 Project Structure

```text
├── chest_xray_classification.ipynb   # Complete, executed end-to-end Jupyter notebook
├── artifacts/                        # Saved checkpoints, evaluation tables, and generated figures
│   ├── deep_features/               # Pre-extracted MobileNetV2 deep feature representations
│   ├── models/                      # Keras model checkpoints, metadata, and epoch histories
│   ├── post_training_optimization/  # Validation calibration, TTA, and threshold configs
│   ├── test_evaluation/             # Final held-out test metrics, predictions, and manifest
│   └── visualization_reporting/     # Learning curves, confusion matrices, and XAI plots
├── requirements.txt                  # Python package dependencies
├── .gitignore                       # Git ignore rules for environments and raw datasets
└── README.md                         # Repository documentation
```

---

## 🚀 Setup & Execution

### 1. Clone the repository
```bash
git clone https://github.com/3jibon/Chest_Xray_Classification.git
cd Chest_Xray_Classification
```

### 2. Set up a virtual environment
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux / macOS:
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the notebook
```bash
jupyter notebook chest_xray_classification.ipynb
```

---

## 📊 Dataset Note
The raw collection consists of 5,856 radiographs organized into `train` and `test` folders. Download the dataset from Kaggle ([Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)) and place the extracted `chest_xray` directory inside the project root folder.
