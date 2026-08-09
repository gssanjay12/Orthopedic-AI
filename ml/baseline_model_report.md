# Baseline Model Report — DenseNet121 Knee Osteoarthritis Classifier

## 1. Executive Summary

This report documents the performance of the initial **Baseline Model** for Knee Osteoarthritis Kellgren-Lawrence (KL) Grade 0–4 prediction.

The model utilizes an **ImageNet-pretrained DenseNet121** architecture trained on the patient-verified `train` split (5,778 images) using Class-Weighted Cross-Entropy Loss on an **NVIDIA GeForce RTX 4050 Laptop GPU**.

Model selection was performed strictly using **Validation Quadratic Weighted Kappa (QWK)** across 10 training epochs. The best checkpoint (saved at Epoch 10) was evaluated **once** on the holdout `test` set (1,656 images across 828 patients).

---

## 2. Model Architecture & Hyperparameters

| Component / Parameter | Specification |
| :--- | :--- |
| **Backbone Architecture** | DenseNet121 (`torchvision.models.densenet121`) |
| **Pretrained Weights** | ImageNet (`DenseNet121_Weights.DEFAULT`) |
| **Classifier Head** | Single Linear layer (`1024` $\to$ `5` logits) |
| **Compute Hardware** | NVIDIA GeForce RTX 4050 Laptop GPU (CUDA 13.0) |
| **Input Tensor Shape** | $(B, 3, 224, 224)$ (1-channel grayscale converted to 3-channel RGB) |
| **Optimizer** | AdamW (`lr = 0.0001`, `weight_decay = 0.01`) |
| **Loss Function** | Class-Weighted Cross-Entropy (Weights derived from `train` split only) |
| **Class Weights (Train Only)**| Class 0: `0.5055` \| Class 1: `1.1048` \| Class 2: `0.7623` \| Class 3: `1.5266` \| Class 4: `6.6798` |
| **LR Scheduler** | `ReduceLROnPlateau` (`mode='max'`, `factor=0.5`, `patience=2`) |
| **Model Selection Metric** | **Validation Quadratic Weighted Kappa (QWK)** |
| **Early Stopping** | Patience = 4 epochs |
| **Total Epochs Trained** | 10 Epochs |
| **Best Epoch** | **Epoch 10** |
| **Training Duration** | 12.55 minutes |
| **Random Seed** | `42` (Preserved across NumPy, PyTorch, and DataLoaders) |

---

## 3. Training & Validation Progression

Validation metrics were recorded after every epoch on the `val` split (826 images across 413 patients).

| Epoch | Train Loss | Val Loss | Val Acc (%) | Val Macro F1 | Val QWK | Val MAE | Checkpoint Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 1.1970 | 1.1028 | 49.39% | 0.5287 | 0.7015 | 0.6211 | Saved Checkpoint |
| 2 | 0.8694 | 0.9631 | 57.63% | 0.5650 | 0.7326 | 0.5460 | Saved Checkpoint |
| 3 | 0.7997 | 1.0126 | 53.51% | 0.5986 | 0.7203 | 0.5666 | — |
| 4 | 0.7551 | 1.1834 | 49.27% | 0.5313 | 0.6433 | 0.6719 | — |
| 5 | 0.7128 | 0.8511 | 63.80% | 0.6481 | 0.7819 | 0.4516 | Saved Checkpoint |
| 6 | 0.6687 | 0.9086 | 59.44% | 0.6273 | 0.7596 | 0.4903 | — |
| 7 | 0.6455 | 0.8761 | 63.44% | 0.6680 | 0.7604 | 0.4709 | — |
| 8 | 0.6024 | 0.8634 | 63.80% | 0.6644 | 0.7909 | 0.4358 | Saved Checkpoint |
| 9 | 0.5899 | 0.8889 | 62.59% | 0.6503 | 0.8002 | 0.4358 | Saved Checkpoint |
| **10** | **0.5628** | **0.8325** | **65.62%** | **0.6849** | **0.8061** | **0.4153** | **BEST CHECKPOINT** |

### Loss & QWK Progression Curves

![Training and Validation Loss Curve](C:/Users/SANJAY/.gemini/antigravity-ide/brain/869eb833-9314-485e-ac74-a3cc4d1700ca/loss_curve.png)

![Validation QWK Progression Curve](C:/Users/SANJAY/.gemini/antigravity-ide/brain/869eb833-9314-485e-ac74-a3cc4d1700ca/qwk_curve.png)

---

## 4. Final Test Set Evaluation Results

The best validation checkpoint (**Epoch 10**, `Val QWK = 0.8061`) was loaded and evaluated **once** on the holdout `test` split (1,656 images across 828 patients).

### Summary Metrics

| Metric | Validation Set (Best Epoch 10) | Final Holdout Test Set |
| :--- | :---: | :---: |
| **Loss** | 0.8325 | **0.8010** |
| **Accuracy** | 65.62% | **65.94%** |
| **Macro F1-Score** | 0.6849 | **0.6524** |
| **Quadratic Weighted Kappa (QWK)** | 0.8061 | **0.8295** |
| **Mean Absolute Error (MAE)** | 0.4153 | **0.3967** |

---

## 5. Per-Class Performance on Test Set

| Class | KL Grade | Precision | Recall | F1-Score | Support (Images) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **Class 0** | Normal | 0.7510 | 0.8404 | **0.7932** | 639 |
| **Class 1** | Doubtful | 0.3662 | 0.4020 | **0.3833** | 296 |
| **Class 2** | Mild | 0.7761 | 0.4497 | **0.5694** | 447 |
| **Class 3** | Moderate | 0.6475 | 0.8565 | **0.7375** | 223 |
| **Class 4** | Severe | 0.7097 | 0.8627 | **0.7788** | 51 |
| **Overall** | **Macro Avg** | **0.6501** | **0.6823** | **0.6524** | **1,656** |

---

## 6. Confusion Matrix & Clinical Interpretation

Below is the confusion matrix evaluated on the holdout `test` split:

![Test Set Confusion Matrix](C:/Users/SANJAY/.gemini/antigravity-ide/brain/869eb833-9314-485e-ac74-a3cc4d1700ca/confusion_matrix.png)

### Raw Confusion Matrix Values
| True \ Pred | Grade 0 | Grade 1 | Grade 2 | Grade 3 | Grade 4 | Total True |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Grade 0 (Normal)** | **537** | 89 | 10 | 3 | 0 | 639 |
| **Grade 1 (Doubtful)** | 124 | **119** | 38 | 15 | 0 | 296 |
| **Grade 2 (Mild)** | 53 | 112 | **201** | 79 | 2 | 447 |
| **Grade 3 (Moderate)** | 1 | 5 | 10 | **191** | 16 | 223 |
| **Grade 4 (Severe)** | 0 | 0 | 0 | 7 | **44** | 51 |

### Interpretation
1. **Near-Diagonal Distribution**: Errors are overwhelmingly concentrated on adjacent KL grades (e.g. misclassifying Grade 1 as Grade 0 or Grade 2). There are **zero extreme errors** between Grade 0 and Grade 4 (0 severe cases predicted as Normal, 0 Normal cases predicted as Severe).
2. **High QWK (0.8295) & Low MAE (0.3967)**: Because Quadratic Weighted Kappa heavily penalizes distant misclassifications, the concentration of errors along immediately adjacent categories drives an exceptionally high QWK score. On average, predictions are off by less than **0.4 of a grade**.
3. **Severe Grade 4 Sensitivity**: Thanks to class-weighted Cross-Entropy loss ($w_4 = 6.68$), the model achieved **86.27% recall on Class 4 (Severe)**, correctly detecting 44 out of 51 severe osteoarthritis cases.
4. **Class 1 (Doubtful) Challenge**: Grade 1 remains the most challenging decision boundary (F1 = 0.3833), with 124 Grade 1 samples predicted as Grade 0 (Normal) due to borderline radiographical features.

---

## 7. Model Limitations

1. **Standard Classification vs. Ordinal Nature**: Standard Cross-Entropy treats the 5 KL grades as independent unordered categories. Ordinal loss formulations (e.g. CORAL, Ordinal Entropy, or direct QWK optimization) should improve boundary resolution between adjacent grades (Grade 1 vs Grade 0/2).
2. **Single Backbone Architecture**: This baseline evaluates DenseNet121 only. Subsequent experiments should benchmark ResNet, EfficientNet, ConvNeXt, and Swin Transformer backbones.
3. **Image Resolution**: Inputs were resized to $224 \times 224$. Finer joint space narrowing details may benefit from higher input resolutions ($384 \times 384$ or $512 \times 512$).

---

## 8. Baseline Suitability & Recommendation

- **Baseline Benchmark**: **Strongly suitable.** A **Test QWK of 0.8295**, **Test Accuracy of 65.94%**, and **Test MAE of 0.3967** establish a solid baseline for all future model iterations.
- **Next Architectural Steps**:
  1. Experiment with ordinal loss functions / cost-sensitive ordinal regression.
  2. Evaluate alternative vision backbones (e.g., EfficientNet-B4, ConvNeXt-Tiny/Small).
  3. Explore test-time augmentation (TTA) and multi-scale inputs.

---

## IMPORTANT CLINICAL DISCLAIMER

> [!CAUTION]
> **NOT MEDICALLY VALIDATED FOR CLINICAL DIAGNOSIS**
> This machine learning model and report are strictly exploratory research artifacts created for algorithm baseline benchmarking.
> This model has **NOT** undergone clinical trial validation, FDA/CE regulatory clearance, or clinical safety auditing. It must **NEVER** be used as a substitute for professional radiologist evaluation, diagnostic decision-making, or clinical patient management.
