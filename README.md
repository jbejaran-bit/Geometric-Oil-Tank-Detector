# 🛰️ Geometric Deep Learning for Economic Intelligence: Oil Tank Detection

### 🎯 Project Abstract
This project implements a **Group Equivariant Convolutional Neural Network (G-CNN)** to classify satellite image patches as containing a crude oil storage tank or not (patch classification; the model does not output bounding boxes or localize tanks in a full scene). Unlike standard CNNs that struggle with rotation, this model mathematically encodes **$C_8$ Rotational Symmetry** (Abstract Algebra) directly into the network architecture.

**Goal:** To build a sample-efficient, low-compute tool for real-time **Global Oil Supply Estimation** and financial arbitrage.

### 📊 Key Results (Prototype v1)
* **Accuracy:** **97%** on the validation split of the original run (as reported at the time; see reproducibility note below).
* **Efficiency:** Trained to convergence in **<50 minutes** on a standard CPU laptop in the original run.
* **Architecture:** Uses `e2cnn` to enforce geometric guarantees, reducing the need for massive data augmentation.

### 🖼️ Model Output
*The model running in inference mode, correctly identifying tank geometry despite ground noise.*

![Model Output](demo_result.png)
*(Note: Green label = Correct Prediction)*

### 🛠️ Tech Stack
* **Core:** Python 3.10+, PyTorch
* **Geometric Deep Learning:** `e2cnn` (Equivariant CNNs)
* **Math:** Group Theory ($C_8$ cyclic groups), Representation Theory
* **Visualization:** Matplotlib, PIL

### 🚀 How to Run (Inference)
The repository includes the pre-trained weights (`tank_hunter_model.pth`), but **not** the training/validation data: `train.py`, `dataset.py` and `test_model.py` expect a local `Data/` folder (`Data/labels.json` + `Data/image_patches/`) that is not committed, so the 97% figure cannot be reproduced from a clone alone. It is the original run's reported result; `train.py` as committed does not itself compute a validation accuracy. Re-running needs the `Data/` folder supplied.

Once you have supplied that `Data/` folder locally:

```bash
# 1. Install dependencies
pip install torch torchvision e2cnn matplotlib

# 2. Run the test script (requires Data/labels.json + Data/image_patches/)
python test_model.py
```

Without `Data/`, `test_model.py` cannot run from a clone — it opens
`Data/labels.json` unconditionally.
📈 Future Work
Volumetric Estimation: Analyzing shadow geometry to calculate percentage capacity of floating-roof tanks.

Time-Series Analysis: correlating detected supply changes with WTI Crude Oil price movements.
