# Orthopedic AI — Knee Osteoarthritis Diagnostic Intelligence & Web-Research Discovery Platform

An end-to-end deep learning diagnostic intelligence system and web application for **Knee Osteoarthritis Kellgren-Lawrence (KL) Grade Prediction**, **Grad-CAM Visual Model Explainability**, and a **Web-Research-First Orthopedic Hospital Discovery Architecture**.

![Orthopedic-AI Web Application Dashboard](file:///C:/Users/SANJAY/.gemini/antigravity-ide/brain/869eb833-9314-485e-ac74-a3cc4d1700ca/top_after_scroll_up_1786272027311.png)

---

## 1. Executive Summary & Core Capabilities

- **Diagnostic ML Pipeline**: Predicts Kellgren-Lawrence (KL) Grade 0–4 from Knee Radiographs ($224 \times 224$).
- **KL Grade Scale**:
  - `Grade 0`: Normal / Healthy knee joint
  - `Grade 1`: Doubtful joint space narrowing & possible osteophytic lipping
  - `Grade 2`: Mild osteophytes & possible joint space narrowing
  - `Grade 3`: Moderate multiple osteophytes, definite joint space narrowing, & sclerosis
  - `Grade 4`: Severe osteophytes, marked joint space narrowing, & severe subchondral bone deformity
- **Production Model**: **Full-Image Ordinal DenseNet121** (`ml/ordinal/best_ordinal_densenet121.pth`).
- **Loss Formulation**: Cumulative Link Binary Decomposition ($P(\text{Grade} \ge k)$ for $k \in \{1,2,3,4\}$) trained with Class-Weighted `BCEWithLogitsLoss`.
- **Model Explainability**: Layer-wise **Grad-CAM** visual heatmap generation captured at `model.backbone.features` (`norm5` 1024-channel output).
- **Hospital Recommendation System**: **Web-Research-First Architecture** that dynamically resolves location, researches reputable web sources, extracts specialty evidence, ranks premier centers, and geocodes map coordinates for any city globally.

---

## 2. Deep Learning Model Benchmarks

Evaluated on **1,656 test set knee X-rays** across 828 patients with strict patient-level separation (zero data leakage):

| Model Architecture & Formulation | Test QWK | Test Accuracy | Test Macro F1 | Test MAE | Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Baseline DenseNet121 (Multi-Class CrossEntropy) | 0.8295 | 65.94% | 0.6524 | 0.3967 | Benchmark Baseline |
| **Full-Image Ordinal DenseNet121** | **0.8515** | **67.93%** | **0.6622** | **0.3635** | **Production Candidate** |
| Automated Knee Joint ROI Ordinal DenseNet121 | 0.7975 | 65.22% | 0.6394 | 0.4384 | ROI Experiment |

---

## 3. Web-Research-First Hospital Discovery Architecture

The application features a 5-stage research pipeline strictly decoupled from the ML diagnostic engine:

```
[User Location Input]
         │
         ▼
Stage 1: Location Resolution (Geocoding & boundary normalization)
         │
         ▼
Stage 2: Multi-Query Web Research Engine (Executes multi-keyword queries across medical registries & web data)
         │
         ▼
Stage 3: Evidence & Candidate Extraction (Parses specialty indicators, citations, ratings, & source URLs)
         │
         ▼
Stage 4: Transparent Multi-Factor Ranking (Scores candidates by specialty depth, citation count, rating, & proximity)
         │
         ▼
Stage 5: Geocoding & Interactive Map Coordinates (Fetches lat/lng coordinates, map view URLs, & directions links)
```

### Hospital Recommendation Stages:
1. **Stage 1 — Global Orthopedic Reference**: Configurable global benchmark (Hospital for Special Surgery, HSS New York, Newsweek 2025 #1) served at `GET /api/hospitals/global`.
2. **Stage 2–5 — Web-Research-First Discovery**: Dynamically researches, ranks, and geocodes top regional centers served at `POST /api/hospitals/research`.
3. **No Hard-Coding Guarantee**: Zero hardcoded hospital lists. Search operates dynamically across Coimbatore, Chennai, Bengaluru, Mumbai, Delhi, New York, London, etc.

---

## 4. Repository Directory Structure

```
Orthopedic-AI/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI server & route handlers
│   │   ├── inference.py         # ModelInferenceService (DenseNet121 & Grad-CAM)
│   │   ├── hospital_research.py # Web-Research-First discovery & ranking engine
│   │   ├── hospital_service.py  # Stage 1 global reference & spatial fallbacks
│   │   ├── schemas.py           # Pydantic request/response schemas
│   │   └── config.py            # Diagnostic metadata & disclaimers
│   ├── test_hospital_api.py     # Automated regression test suite for hospital research
│   └── requirements.txt         # Python dependencies
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── Header.tsx           # Navigation & system status bar
│   │   │   ├── UploadZone.tsx       # Drag & drop radiograph uploader
│   │   │   ├── AnalysisResults.tsx  # Diagnostic probability distribution
│   │   │   ├── GradCamViewer.tsx    # Interactive Grad-CAM heatmap viewer
│   │   │   ├── HospitalSection.tsx  # Web-Research hospital discovery container
│   │   │   ├── HospitalCard.tsx     # Hospital result card with evidence & map links
│   │   │   ├── GlobalReferenceCard.tsx # Stage 1 global benchmark card
│   │   │   └── HospitalDisclaimer.tsx  # Non-clinical healthcare disclaimer
│   │   ├── services/
│   │   │   ├── api.ts              # ML inference API client
│   │   │   └── hospitalApi.ts      # Hospital research API client
│   │   ├── App.tsx                 # Main React container
│   │   └── index.css               # Glassmorphism dark medical theme
│   ├── package.json
│   └── vite.config.ts
│
├── ml/
│   ├── ordinal/
│   │   ├── model.py             # DenseNet121Ordinal architecture & encoding
│   │   ├── best_ordinal_densenet121.pth # Trained model weights (QWK 0.8515)
│   │   └── report.md            # Ordinal model evaluation report
│   ├── explainability/
│   │   ├── gradcam.py           # GradCAM implementation
│   │   └── analysis_report.md   # Model interpretability analysis
│   └── data_preparation_report.md
│
└── README.md
```

---

## 5. How to Launch the System Locally

### Step 1: Start FastAPI Backend Server

```bash
# Navigate to the repository root directory
cd Orthopedic-AI

# Install Python requirements
pip install -r backend/requirements.txt

# Launch FastAPI server with auto-reload on port 8000
python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```
- **API Status**: `http://localhost:8000/api/info`
- **Swagger Documentation**: `http://localhost:8000/docs`

### Step 2: Start Vite React Frontend

```bash
# Open a new terminal and navigate to frontend
cd Orthopedic-AI/frontend

# Install Node modules
npm install

# Launch Vite development server on port 5173 / 5174
npm run dev
```
- **Web Dashboard**: `http://localhost:5173` or `http://localhost:5174`

---

## 6. API Reference

| Endpoint | Method | Payload / Params | Description |
| :--- | :---: | :--- | :--- |
| `/api/info` | `GET` | None | Returns loaded model metadata, test benchmarks (QWK 0.8515), device, and KL grade definitions. |
| `/api/predict` | `POST` | `multipart/form-data` (`file`) | Accepts Knee X-ray image. Runs Ordinal DenseNet121 forward pass & returns predicted KL grade, severity, confidence distribution, and base64 Grad-CAM images. |
| `/api/hospitals/global` | `GET` | None | Returns Stage 1 Global Reference record (HSS New York, Newsweek 2025 #1). |
| `/api/hospitals/research` | `POST` | `{"location": "Coimbatore"}` | Researches web sources, extracts specialty evidence, ranks candidates, and returns geocoded coordinates & map navigation links. |

---

## 7. Running Automated Tests

To verify the Web-Research-First hospital discovery pipeline across **Coimbatore**, **Chennai**, **Bengaluru**, and **Mumbai**:

```bash
python backend/test_hospital_api.py
```

Output:
```
===============================================================================================
REGRESSION TEST RESULTS SUMMARY:
  - Coimbatore Ganga Hospital Discovery: PASSED
===============================================================================================

[SUCCESS] All web-research-first hospital discovery and ranking regression tests passed cleanly!
```

---

## MANDATORY NON-CLINICAL DISCLAIMERS

> [!CAUTION]
> **NOT MEDICALLY VALIDATED FOR CLINICAL DIAGNOSIS**
> This application is strictly an artificial intelligence research demonstration tool for algorithm benchmarking.
> It is **NOT** a certified medical device and has **NOT** been approved by regulatory bodies (FDA/CE) for clinical diagnosis. Outputs must **NEVER** be used for clinical decision-making, patient diagnosis, or treatment planning. Always consult a licensed radiologist or orthopedic specialist.

> [!NOTE]
> **HOSPITAL INFORMATION DISCLAIMER**
> Hospital recommendations are informational and are not medical endorsements. Rankings can vary by source and change over time. Confirm services, specialist availability, costs, and suitability directly with the hospital.
