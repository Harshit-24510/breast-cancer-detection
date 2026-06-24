# 🧬 Breast Cancer Detection Engine

A deep learning system for binary classification of breast cancer diagnostics using TensorFlow and Keras — achieving **96.4% test accuracy** on cellular diagnostic data.

---

## 📌 Project Status: `Ongoing`

---

## 🚀 Overview

This project implements a deep neural network (DNN) pipeline to classify breast cancer as **malignant or benign** using cellular diagnostic features. The architecture is optimized using regularization techniques and validated using clinical performance metrics.

---

## 🧠 Model Architecture

- **Framework:** TensorFlow + Keras
- **Task:** Binary Classification
- **Regularization:** Dropout Layers + Batch Normalization
- **Optimization:** Hyperparameter tuning with validation tracking
- **Activation (Output):** Sigmoid

---

## 📊 Results

| Metric | Score |
|--------|-------|
| Test Accuracy | **96.4%** |
| Classification | Binary (Malignant / Benign) |

### Visualizations
- ✅ ROC Curve
- ✅ Confusion Matrix
- ✅ Training vs Validation Loss/Accuracy

---

## 🗂️ Project Structure

```
breast-cancer-detection/
├── data/
│   ├── raw/                  # Raw dataset files
│   └── processed/            # Preprocessed data
├── models/
│   └── saved_model/          # Trained model weights
├── notebooks/
│   └── exploration.ipynb     # EDA and experimentation
├── src/
│   ├── preprocess.py         # Data preprocessing pipeline
│   ├── model.py              # Neural network architecture
│   ├── train.py              # Training loop
│   └── evaluate.py           # Evaluation metrics & plots
├── results/
│   └── plots/                # ROC, Confusion Matrix outputs
├── tests/
│   └── test_model.py         # Unit tests
├── requirements.txt
└── README.md
```

---

## 🛠️ Tech Stack

- Python 3.10+
- TensorFlow 2.x
- Keras
- NumPy
- Matplotlib
- Scikit-learn

---

## ⚙️ Setup & Installation

```bash
# Clone the repository
git clone https://github.com/harshit-24510/breast-cancer-detection.git
cd breast-cancer-detection

# Install dependencies
pip install -r requirements.txt
```

---

## 📈 Usage

```bash
# Preprocess data
python src/preprocess.py

# Train the model
python src/train.py

# Evaluate and generate plots
python src/evaluate.py
```

---

## 📉 Training Progress *(sample)*

Model trained over 50 epochs with early stopping and dropout regularization to prevent overfitting. Validation accuracy tracked across all epochs.

---

## 🔬 Dataset

Using the **Wisconsin Breast Cancer Diagnostic Dataset** (UCI ML Repository) — 569 samples, 30 features, binary labels (M/B).

---

## 📌 Author

**Harshit** — [GitHub](https://github.com/harshit-24510)
