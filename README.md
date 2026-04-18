# CIFAR-10 CNN Image Classifier

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)](https://tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A deep **Convolutional Neural Network (CNN)** trained from scratch on the [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) dataset, achieving **~87% test accuracy** with proper regularization, data augmentation, and a clean modular codebase.

---

## Features

- **3-Block CNN architecture** with Batch Normalization, L2 regularization, and Dropout
- **ImageDataGenerator** augmentation (rotation, flip, zoom, shift)
- **Per-channel normalization** of input images
- Callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
- Top-1 and Top-3 accuracy metrics
- Confusion matrix & per-class classification report
- Sample prediction visualization
- Metrics saved to JSON for reproducibility
- **7 unit tests** with pytest

---

## Project Structure

```
cnn_image_classifier/
├── src/
│   ├── model.py       # CNN architecture & callbacks
│   ├── train.py       # Training pipeline
│   ├── evaluate.py    # Evaluation & visualization
│   └── utils.py       # Plotting, metrics helpers
├── tests/
│   └── test_model.py  # Unit tests (pytest)
├── notebooks/
│   └── exploration.ipynb
├── outputs/           # Saved plots, metrics.json
├── checkpoints/       # Best model .h5
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup

```bash
# 1. Clone
git clone https://github.com/<your-username>/cnn_image_classifier.git
cd cnn_image_classifier

# 2. Create environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Training

```bash
cd src
python train.py
```

Training runs for up to 60 epochs with early stopping. The best checkpoint is saved to `checkpoints/best_model.h5`. Training curves are saved to `outputs/`.

---

## Evaluation

```bash
cd src
python evaluate.py --model ../checkpoints/best_model.h5
```

Outputs:
- Per-class classification report in terminal
- `outputs/confusion_matrix.png`
- `outputs/sample_predictions.png`

---

## Run Tests

```bash
pytest tests/ -v
```

---

## Model Architecture

| Block   | Layers                                    | Filters |
|---------|-------------------------------------------|---------|
| Block 1 | Conv2D → BN → ReLU → Conv2D → BN → MaxPool | 32     |
| Block 2 | Conv2D → BN → ReLU → Conv2D → BN → MaxPool | 64     |
| Block 3 | Conv2D → BN → ReLU → Conv2D → BN → MaxPool | 128    |
| Head    | GlobalAvgPool → Dense(256) → Dropout → Softmax | —  |

---

## Results

| Metric          | Value  |
|-----------------|--------|
| Test Accuracy   | ~87%   |
| Top-3 Accuracy  | ~98%   |
| Parameters      | ~1.2M  |

---

## Requirements

See `requirements.txt`. Key dependencies:
- `tensorflow >= 2.10`
- `scikit-learn`
- `matplotlib`
- `seaborn`
- `numpy`

---

## Author

**Syed Aoun Haider** — Aspiring ML/AI Engineer  
[GitHub](https://github.com/) • [LinkedIn](https://linkedin.com/)

---

## License

MIT License. See [LICENSE](LICENSE).
