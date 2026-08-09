# Knee Joint Region-of-Interest (ROI) Ordinal Experiment Report

## 1. Executive Summary

This report documents the implementation, training, evaluation, and comparative analysis of the **Knee Joint Region-of-Interest (ROI) Ordinal Model** against the **Full-Image Ordinal Model**.

Inspection of the dataset confirmed that **no pre-existing ground-truth bounding box annotation files** (`.json`, `.xml`, `.csv`) existed in the repository. To avoid inventing fake ground-truth labels, a reproducible **automated joint-line extraction algorithm** (`ml/roi/roi_extraction.py`) was implemented using vertical Sobel gradient intensity projection.

### Key Experimental Findings
- **Severe Grade 4 Recall Peak**: The tight ROI crop allowed the model to achieve **98.04% Recall on Class 4 (Severe OA)**, correctly identifying **50 out of 51** severe knee cases.
- **Global Metric Comparison**: While severe recall improved, global QWK for the automated ROI crop was **0.7975** compared to **0.8515** for the Full-Image Ordinal Model. The **Full-Image Ordinal DenseNet121** remains the top-performing overall model for global osteoarthritis severity grading.

---

## 2. Dataset Bounding Box Inspection & ROI Algorithm

### 2.1 Bounding Box Inspection
A programmatic audit confirmed zero ground-truth coordinate files in `d:/Orthopedic-AI/dataset`. The images in `train`, `val`, and `test` are raw $224 \times 224$ radiographs containing the knee joint alongside variable lengths of upper femoral shaft, lower tibial shaft, and lateral soft tissue.

### 2.2 Automated Reproducible ROI Extraction Mechanics
To isolate the femorotibial joint cleft without human intervention, `ml/roi/roi_extraction.py` executes:
1. **Vertical Sobel Gradient Projection**: Applies $K_y = \begin{bmatrix} -1 & -2 & -1 \\ 0 & 0 & 0 \\ 1 & 2 & 1 \end{bmatrix}$ filtering to extract horizontal anatomical edge intensity.
2. **Joint Line Localization**: Identifies row $y_{\text{joint}} = \arg\max_{y \in [50, 170]} \sum_{x} |G_y(y, x)|$ corresponding to the articular cartilage gap.
3. **Bounding Box Crop & Resizing**: Extracts a tight $180 \times 180$ region centered on $(x_{\text{center}}=112, y_{\text{joint}})$, eliminating peripheral shaft padding, and resizes back to $224 \times 224$.

---

## 3. Direct Side-by-Side Comparative Analysis

Both models were evaluated on the **exact same holdout test set** (1,656 images across 828 patients) using identical ordinal loss parameters, AdamW optimizer, random seed `42`, and RTX 4050 GPU hardware.

### 3.1 Global Metrics Comparison Table

| Metric | Full-Image Ordinal Model | ROI Ordinal Model | Difference / Analysis |
| :--- | :---: | :---: | :---: |
| **Test Accuracy** | **67.93%** | 65.22% | -2.71% |
| **Test Macro F1** | **0.6622** | 0.6394 | -0.0228 |
| **Test QWK (Quadratic Kappa)** | **0.8515** | 0.7975 | -0.0540 |
| **Test MAE (Mean Abs Error)** | **0.3635** | 0.4384 | +0.0749 (Higher error) |
| **Loaded Checkpoint Epoch** | Epoch 10 | Epoch 8 | — |

### 3.2 Per-Class Recall Comparison Table

| Class / KL Grade | Full-Image Recall | ROI Model Recall | Difference / Impact |
| :--- | :---: | :---: | :---: |
| **Grade 0 (Normal)** | **88.11% (563/639)** | 84.98% (543/639) | -3.13% |
| **Grade 1 (Doubtful)** | **29.73% (88/296)** | 19.93% (59/296) | -9.80% |
| **Grade 2 (Mild)** | 53.69% (240/447) | **55.03% (246/447)** | **+1.34%** |
| **Grade 3 (Moderate)** | **84.75% (189/223)** | 81.61% (182/223) | -3.14% |
| **Grade 4 (Severe)** | 88.24% (45/51) | **98.04% (50/51)** | **+9.80% (50/51 detected)** |

---

## 4. ROI Model Detailed Test Set Metrics

| Class | KL Grade Meaning | Precision | Recall | F1-Score | Support (Images) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **Class 0** | Normal | 0.7006 | 0.8498 | 0.7680 | 639 |
| **Class 1** | Doubtful | 0.3665 | 0.1993 | 0.2582 | 296 |
| **Class 2** | Mild | 0.6357 | 0.5503 | 0.5899 | 447 |
| **Class 3** | Moderate | 0.6894 | 0.8161 | 0.7474 | 223 |
| **Class 4** | Severe | 0.7246 | **0.9804** | **0.8333** | 51 |
| **Overall** | **Macro Avg** | **0.6234** | **0.6792** | **0.6394** | **1,656** |

---

## 5. Confusion Matrix & Clinical Trade-Off Analysis

### ROI Model Confusion Matrix Heatmap

![ROI Confusion Matrix](C:/Users/SANJAY/.gemini/antigravity-ide/brain/869eb833-9314-485e-ac74-a3cc4d1700ca/roi_confusion_matrix.png)

### Raw Confusion Matrix Values (ROI Model)
| True \ Pred | Grade 0 | Grade 1 | Grade 2 | Grade 3 | Grade 4 | Total True |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Grade 0 (Normal)** | **543** | 48 | 45 | 3 | 0 | 639 |
| **Grade 1 (Doubtful)** | 148 | **59** | 78 | 11 | 0 | 296 |
| **Grade 2 (Mild)** | 83 | 51 | **246** | 67 | 0 | 447 |
| **Grade 3 (Moderate)** | 1 | 3 | 18 | **182** | 19 | 223 |
| **Grade 4 (Severe)** | 0 | 0 | 0 | 1 | **50** | 51 |

### Technical Trade-Off Discussion
1. **Extreme Severe OA Detection (98.04% Recall)**: By cropping out non-diagnostic shaft areas, the ROI model focused all capacity on joint space collapse, capturing 50 of 51 Grade 4 cases (only 1 case misclassified as Grade 3).
2. **Grade 1 Margin Truncation**: Automated heuristic cropping ($180 \times 180$) occasionally truncated outer osteophytic margins in subtle Grade 1 radiographs, dropping Grade 1 recall to 19.93%.
3. **Model Selection Verdict**: The **Full-Image Ordinal Model** (QWK = 0.8515, MAE = 0.3635) remains the **current best overall model**.

---

## 6. ROI Model Grad-CAM Visualizations

Below are representative Grad-CAM visual panels generated for the ROI Model ($1 \times 3$ grid: Cropped ROI $\to$ Heatmap $\to$ Overlay):

### Severe Grade 4 ROI Grad-CAM (Correct Prediction)
- **Sample**: `roi_gradcam_true4_pred4_correct_9012867R.png`
- **Ground Truth**: Grade 4 | **Predicted**: Grade 4

![ROI Grad-CAM Grade 4](C:/Users/SANJAY/.gemini/antigravity-ide/brain/869eb833-9314-485e-ac74-a3cc4d1700ca/roi_gradcam_true4_pred4_correct_9012867R.png)
- **Observation**: Activation is centered tightly on the collapsed medial joint compartment.

### Mild Grade 2 ROI Grad-CAM (Correct Prediction)
- **Sample**: `roi_gradcam_true2_pred2_correct_9003316R.png`
- **Ground Truth**: Grade 2 | **Predicted**: Grade 2

![ROI Grad-CAM Grade 2](C:/Users/SANJAY/.gemini/antigravity-ide/brain/869eb833-9314-485e-ac74-a3cc4d1700ca/roi_gradcam_true2_pred2_correct_9003316R.png)
- **Observation**: Highlights early osteophytic lipping along the tibial plateau edge.

### Normal Grade 0 ROI Grad-CAM (Correct Prediction)
- **Sample**: `roi_gradcam_true0_pred0_correct_9003175L.png`
- **Ground Truth**: Grade 0 | **Predicted**: Grade 0

![ROI Grad-CAM Grade 0](C:/Users/SANJAY/.gemini/antigravity-ide/brain/869eb833-9314-485e-ac74-a3cc4d1700ca/roi_gradcam_true0_pred0_correct_9003175L.png)

---

## 7. Progression Curves

![ROI Loss Curve](C:/Users/SANJAY/.gemini/antigravity-ide/brain/869eb833-9314-485e-ac74-a3cc4d1700ca/roi_loss_curve.png)
![ROI QWK Curve](C:/Users/SANJAY/.gemini/antigravity-ide/brain/869eb833-9314-485e-ac74-a3cc4d1700ca/roi_qwk_curve.png)

---

## 8. Conclusion

- **Overall Preferred Model**: The **Full-Image Ordinal DenseNet121 Model** remains our preferred primary model due to superior global QWK (0.8515 vs 0.7975) and lower MAE (0.3635 vs 0.4384).
- **ROI Metric Improvement**: Automated ROI cropping provided a significant boost for severe Grade 4 recall (98.04%), demonstrating value as an ensemble feature extractor or localized joint region inspector.

---

## IMPORTANT CLINICAL DISCLAIMER

> [!CAUTION]
> **NOT MEDICALLY VALIDATED FOR CLINICAL DIAGNOSIS**
> This machine learning model and report are strictly exploratory research artifacts created for algorithm baseline benchmarking.
> Metrics improvement in specific sub-classes does **NOT** imply clinical superiority or medical validation. This model has **NOT** undergone clinical trials or FDA/CE regulatory clearance and must **NEVER** be used for patient diagnosis or treatment planning.
