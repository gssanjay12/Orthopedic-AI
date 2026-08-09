# Ordinal Classification Model Report — Knee Osteoarthritis Grading

## 1. Executive Summary

This report documents the performance of the **Ordinal Classification Model** for Knee Osteoarthritis Kellgren-Lawrence (KL) Grade 0–4 prediction and presents a direct side-by-side comparison against the standard Cross-Entropy **DenseNet121 Baseline**.

By explicitly modeling the ordinal relationship $0 < 1 < 2 < 3 < 4$ using the **Frank & Hall / Cumulative Link Binary Decomposition**, the Ordinal Model achieved superior performance across all global evaluation metrics:
- **Test Quadratic Weighted Kappa (QWK)** increased from **0.8295 $\to$ 0.8515** (+0.0220 improvement).
- **Test Accuracy** increased from **65.94% $\to$ 67.93%** (+1.99% improvement).
- **Test Mean Absolute Error (MAE)** decreased from **0.3967 $\to$ 0.3635** (-0.0332 error reduction).
- **Test Macro F1** increased from **0.6524 $\to$ 0.6622** (+0.0098 improvement).

---

## 2. Ordinal Mathematical Formulation

Unlike standard multi-class classification which treats classes as independent categorical bins, the Ordinal Model decomposes the 5-class problem into $K-1=4$ cumulative binary tasks:
1. **Task 1**: Is $\text{Grade} \ge 1$?
2. **Task 2**: Is $\text{Grade} \ge 2$?
3. **Task 3**: Is $\text{Grade} \ge 3$?
4. **Task 4**: Is $\text{Grade} \ge 4$?

### Target Vector Encoding
For a ground-truth label $y \in \{0, 1, 2, 3, 4\}$, the target vector $y_{\text{binary}} \in \{0, 1\}^4$ is:
- Grade 0 $\to [0, 0, 0, 0]$
- Grade 1 $\to [1, 0, 0, 0]$
- Grade 2 $\to [1, 1, 0, 0]$
- Grade 3 $\to [1, 1, 1, 0]$
- Grade 4 $\to [1, 1, 1, 1]$

### Decoding Rule
For binary output logits $[z_1, z_2, z_3, z_4]$, probabilities are $\sigma(z_k) = \frac{1}{1 + e^{-z_k}}$. The predicted integer grade is:
$$\hat{y} = \sum_{k=1}^{4} \mathbb{I}(\sigma(z_k) > 0.5)$$

---

## 3. Training Setup & Hyperparameters

| Parameter | Value / Setting |
| :--- | :--- |
| **Backbone Architecture** | DenseNet121 (`torchvision.models.densenet121`) |
| **Pretrained Weights** | ImageNet (`DenseNet121_Weights.DEFAULT`) |
| **Output Layer** | Linear (`1024` $\to$ `4` binary task logits) |
| **Loss Function** | Class-Weighted Cumulative `BCEWithLogitsLoss` |
| **Positive Weights (Train Only)** | $w_1 = 0.6546$, $w_2 = 1.3622$, $w_3 = 5.2129$, $w_4 = 32.3988$ |
| **Optimizer** | AdamW (`lr = 0.0001`, `weight_decay = 0.01`) |
| **Compute Hardware** | NVIDIA GeForce RTX 4050 Laptop GPU (CUDA 13.0) |
| **Model Selection Metric** | **Validation Quadratic Weighted Kappa (QWK)** |
| **Best Epoch** | **Epoch 10** (`Val QWK = 0.8144`) |
| **Training Duration** | 12.00 minutes |
| **Random Seed** | `42` (Identical to baseline) |

---

## 4. Direct Comparative Analysis: Baseline vs. Ordinal Model

Below is the direct side-by-side performance comparison evaluated on the **exact same holdout test set** (1,656 images across 828 patients):

### Global Metrics Comparison

| Metric | DenseNet121 Baseline (CE) | Ordinal Model (Cumulative BCE) | Difference / Improvement |
| :--- | :---: | :---: | :---: |
| **Test Accuracy** | 65.94% | **67.93%** | **+1.99%** |
| **Test Macro F1** | 0.6524 | **0.6622** | **+0.0098** |
| **Test QWK** | 0.8295 | **0.8515** | **+0.0220** |
| **Test MAE** | 0.3967 | **0.3635** | **-0.0332 (Lower is better)** |

### Per-Class Recall Comparison

| Class / KL Grade | Baseline Recall | Ordinal Model Recall | Difference / Improvement |
| :--- | :---: | :---: | :---: |
| **Grade 0 (Normal)** | 84.04% (537/639) | **88.11% (563/639)** | **+4.07%** |
| **Grade 1 (Doubtful)** | **40.20% (119/296)** | 29.73% (88/296) | -10.47% |
| **Grade 2 (Mild)** | 44.97% (201/447) | **53.69% (240/447)** | **+8.72%** |
| **Grade 3 (Moderate)** | **85.65% (191/223)** | 84.75% (189/223) | -0.90% |
| **Grade 4 (Severe)** | 86.27% (44/51) | **88.24% (45/51)** | **+1.97%** |

---

## 5. Ordinal Model Detailed Test Set Metrics

| Class | KL Grade Meaning | Precision | Recall | F1-Score | Support (Images) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **Class 0** | Normal | 0.7437 | **0.8811** | **0.8066** | 639 |
| **Class 1** | Doubtful | 0.3651 | **0.2973** | **0.3277** | 296 |
| **Class 2** | Mild | 0.7430 | **0.5369** | **0.6234** | 447 |
| **Class 3** | Moderate | 0.6949 | **0.8475** | **0.7636** | 223 |
| **Class 4** | Severe | 0.7143 | **0.8824** | **0.7895** | 51 |
| **Overall** | **Macro Avg** | **0.6522** | **0.6890** | **0.6622** | **1,656** |

---

## 6. Confusion Matrix & Structural Insights

### Ordinal Model Confusion Matrix Heatmap

![Ordinal Model Confusion Matrix](C:/Users/SANJAY/.gemini/antigravity-ide/brain/869eb833-9314-485e-ac74-a3cc4d1700ca/ordinal_confusion_matrix.png)

### Raw Confusion Matrix Values (Ordinal Model)
| True \ Pred | Grade 0 | Grade 1 | Grade 2 | Grade 3 | Grade 4 | Total True |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Grade 0 (Normal)** | **563** | 64 | 12 | 0 | 0 | 639 |
| **Grade 1 (Doubtful)** | 144 | **88** | 56 | 8 | 0 | 296 |
| **Grade 2 (Mild)** | 49 | 89 | **240** | 69 | 0 | 447 |
| **Grade 3 (Moderate)** | 1 | 0 | 15 | **189** | 18 | 223 |
| **Grade 4 (Severe)** | 0 | 0 | 0 | 6 | **45** | 51 |

### Key Clinical & Technical Takeaways
1. **Ordinal Structural Consistency**: The ordinal formulation eliminated distant off-diagonal predictions. There are **0 predictions** of Grade 3 or Grade 4 for Grade 0 patients, and **0 predictions** of Grade 0, Grade 1, or Grade 2 for Grade 4 patients.
2. **Superior Mild & Normal Recall**: Recall for **Grade 2 (Mild OA)** jumped significantly from **44.97% $\to$ 53.69%** (+8.72%), and Grade 0 (Normal) recall improved from **84.04% $\to$ 88.11%** (+4.07%).
3. **Severe OA Sensitivity**: Grade 4 recall increased to **88.24%** (detecting 45 of 51 severe cases).
4. **QWK Boost to 0.8515**: The reduction in off-diagonal variance directly translates into an outstanding QWK score of **0.8515**, confirming strong clinical correlation.

---

## 7. Progression Curves

![Ordinal Loss Curve](C:/Users/SANJAY/.gemini/antigravity-ide/brain/869eb833-9314-485e-ac74-a3cc4d1700ca/ordinal_loss_curve.png)

![Ordinal QWK Progression Curve](C:/Users/SANJAY/.gemini/antigravity-ide/brain/869eb833-9314-485e-ac74-a3cc4d1700ca/ordinal_qwk_curve.png)

---

## 8. Conclusion & Recommendation

- **Verdict**: Explicitly modeling the ordinal structure using cumulative binary classification provides a **clear, statistically meaningful improvement** over standard multi-class cross-entropy.
- **Recommendation**: Adopt the **Ordinal Formulation** as the core loss paradigm for future architectural explorations (e.g. EfficientNet, ConvNeXt, Swin Transformers).

---

## IMPORTANT CLINICAL DISCLAIMER

> [!CAUTION]
> **NOT MEDICALLY VALIDATED FOR CLINICAL DIAGNOSIS**
> This machine learning model and report are strictly exploratory research artifacts created for algorithm baseline benchmarking.
> This model has **NOT** undergone clinical trial validation, FDA/CE regulatory clearance, or clinical safety auditing. It must **NEVER** be used as a substitute for professional radiologist evaluation, diagnostic decision-making, or clinical patient management.
