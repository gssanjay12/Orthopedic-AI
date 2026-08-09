# Model Explainability Module (Grad-CAM)

This module implements **Gradient-weighted Class Activation Mapping (Grad-CAM)** for the trained Ordinal DenseNet121 Knee Osteoarthritis Classifier.

## 1. Structure
- `gradcam.py`: Core `GradCAM` class managing forward and backward hooks on the DenseNet121 target feature layer (`model.backbone.features.norm5`).
- `generate_gradcam.py`: Script that scans dataset split samples, generates Grad-CAM heatmaps for representative correct and incorrect cases across KL Grades 0–4, and saves composite $1 \times 3$ overlay visualizations.
- `results/`: Output directory containing generated composite side-by-side figures.
- `analysis_report.md`: Detailed qualitative report analyzing feature layer selection, sensible vs. suspicious attention patterns, and clinical/technical limitations.

## 2. Usage
To generate Grad-CAM visualizations for test/validation samples:
```bash
python ml/explainability/generate_gradcam.py
```
Outputs are saved to `ml/explainability/results/`.
