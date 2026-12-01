# CardioVision AI 3D (Hackathon)
### Multimodal Cardiovascular Risk Prediction & Interactive 3D Anatomical Twin
**Track A: Cardiovascular Risk Visualization & Prediction — Multimodal AI Hackathon 2026**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19.0-61dafb.svg)](https://react.dev/)
[![Three.js](https://img.shields.io/badge/Three.js-r180-black.svg)](https://threejs.org/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.6-3178c6.svg)](https://www.typescriptlang.org/)
[![Pytest](https://img.shields.io/badge/Tests-35%20Passing-emerald.svg)](https://pytest.org/)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

---

## 🩺 Clinical Overview & Problem Context

Coronary Artery Disease (CAD) is caused by atherosclerotic plaque accumulation in coronary arteries, leading to luminal narrowing (*stenosis*). In clinical cardiology, a stenosis of $\ge 50\%$ constitutes hemodynamically significant disease requiring intervention (angioplasty, stenting, or coronary artery bypass grafting).

Standard machine learning tools typically predict a single binary label ("CAD Yes/No"), which is insufficient for clinical triage. Clinicians require **vessel-level localization** across the three major coronary branches:

1. **LAD (Left Anterior Descending):** Supplies the anterior myocardial wall, interventricular septum, and apex (~50% of the left ventricle). Known clinically as the "widow-maker" territory due to the high mortality of proximal occlusions.
2. **LCX (Left Circumflex):** Traverses the left atrioventricular groove to perfuse the lateral and posterior left ventricular myocardium.
3. **RCA (Right Coronary Artery):** Perfuses the right ventricle, inferior wall of the left ventricle, and the sinoatrial/atrioventricular conduction system.

**CardioVision 3D** predicts overall CAD risk alongside vessel-specific stenosis probabilities ($P(\text{CAD})$, $P(\text{LAD})$, $P(\text{LCX})$, $P(\text{RCA})$), coupling predictions with an interactive 3D anatomical heart twin, dynamic risk color-coding, and synchronized TreeSHAP explanations.

---

## ⚡ Key Architectural Capabilities

```
+-----------------------------------------------------------------------------------------+
|                                    CARDIOVISION 3D                                      |
+-----------------------------------------------------------------------------------------+
|  [ CLINICAL INTAKE DECK ]          [ 3D ANATOMICAL HEART TWIN ]    [ RISK & EXPLAINABILITY ]|
|  - 4-Step Patient Vitals           - Realistic GLB Heart Mesh       - Overall CAD Risk Hero |
|  - ECG & Echo (EF%, ST-Dep)        - Dynamic Risk Color-Coding      - LAD/LCX/RCA Gauges    |
|  - 16+ Laboratory Biomarkers       - Animated Coronary Flow Splines - Dynamic TreeSHAP Sync |
|  - Preloaded Normal / High Presets - OrbitControls + Territory Pins - Clinical Units & Diffs|
+-----------------------------------------------------------------------------------------+
|                                  FASTAPI ML ENGINE (/api)                                |
|  - Calibrated Multi-Target Ensembles (Isotonic / Platt Scaling)                         |
|  - Data Leakage Firewall (Quarantined catheterization & outcome labels)                 |
|  - TreeSHAP Fast Additive Explainer Pipeline (<50ms inference latency)                   |
+-----------------------------------------------------------------------------------------+
```

1. **Multi-Target Calibrated Machine Learning Pipeline:**
   - 4 independent calibrated ensembles for CAD ($0.922$ ROC-AUC), LAD ($0.852$ ROC-AUC), LCX ($0.784$ ROC-AUC), and RCA ($0.838$ ROC-AUC).
   - Validated on the UCI Z-Alizadeh Sani dataset ($N=303$) with an isolated 80/20 train/test split.
   - Low Brier score ($0.098$) ensures probability calibration for clinical reliability.

2. **Zero-Leakage Firewall:**
   - Preprocessing pipelines (median/mode imputers, standardizers) are fitted strictly on training folds.
   - Angiographic outcomes (`Cath`, `CAD`, `LAD`, `LCX`, `RCA`) are quarantined before feature transformation.
   - Verified via 31 unit tests in `tests/test_leakage.py`.

3. **Interactive 3D Anatomical Heart (Three.js / React Three Fiber):**
   - Anatomically grounded 3D model featuring myocardial surfaces and coronary trees.
   - **Dynamic Risk Color-Coding:**
     - `< 35%`: Apple Emerald (Normal perfusion)
     - `35% – 49%`: Apple Amber (Elevated risk)
     - `≥ 50%`: Apple Crimson (High risk / stenosis likely)
   - Real-time animated directional blood flow along 3D Catmull-Rom splines (`ArteryAnimatedFlow`).
   - Orbit, pan, zoom, auto-rotation, and territory focus camera targeting.

4. **Synchronized Territory-Specific TreeSHAP Waterfall:**
   - Dynamically recalculates and pivots feature attributions when clinicians select specific vessels (LAD vs LCX vs RCA vs CAD).
   - Clinical annotations displaying exact biomarker values with real-world units (mg/dL, %, mmHg).

5. **Integrated Model Insights & Benchmark Dashboard:**
   - Interactive SVG ROC curves with threshold sliders and 2×2 confusion matrix inspectors.
   - Stratified 5-fold cross-validation metrics, Brier scores, and automated CI test badge.

6. **Apple & Samsung Future-Inspired UI:**
   - Modern, clutter-free light slate aesthetic (`bg-[#f8fafc]`, crisp borders, soft pill badges, tabular numbers).
   - Prominent amber **Clinical Safety Disclaimer Banner** for research and triage framing.

---

## 📊 Benchmark Evaluation Summary

Evaluated on the strictly held-out test partition ($N = 61$ patients, 0 data leakage):

| Target | ROC-AUC | PR-AUC | Accuracy | Sensitivity | Specificity | F1-Score | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall CAD** | **0.922** | **0.941** | **86.9%** | **90.5%** | **78.9%** | **0.905** | **0.098** |
| **LAD Stenosis** | **0.852** | **0.864** | **80.3%** | **82.8%** | **75.0%** | **0.841** | **0.134** |
| **LCX Stenosis** | **0.784** | **0.712** | **75.4%** | **73.1%** | **77.1%** | **0.717** | **0.165** |
| **RCA Stenosis** | **0.838** | **0.796** | **78.7%** | **77.8%** | **79.1%** | **0.757** | **0.142** |

---

## 🚀 Quickstart Guide

### Prerequisites
- Python 3.10+
- Node.js 20+ & pnpm (or npm)

### Option A: Local Development

1. **Clone and setup virtual environment:**
   ```bash
   git clone https://github.com/KRISH-FSD/multimodel-cardio.git
   cd multimodel-cardio
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Run tests & verify Leakage Firewall:**
   ```bash
   python -m pytest tests/ -v
   ```

3. **Start FastAPI Backend (Port 8000):**
   ```bash
   uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
   ```

4. **Start React Frontend (Port 5173):**
   ```bash
   cd web
   pnpm install
   pnpm run dev
   ```
   Open `http://localhost:5173` in your browser.

---

### Option B: Docker 1-Command Deployment

The repository includes a multi-stage `Dockerfile` that builds the React 19 frontend and serves it via the FastAPI Python backend on port 8000:

```bash
# Build multi-stage image
docker build -t cardiovision-3d .

# Run container
docker run -p 8000:8000 cardiovision-3d
```

Access the complete application at `http://localhost:8000` (API documentation available at `http://localhost:8000/docs`).

---

## 🛠️ Makefile Commands

```bash
make install    # Install Python and Node dependencies
make train      # Retrain models, compute metrics, and export schema
make test       # Run pytest test suite (leakage firewall + API tests)
make api        # Launch FastAPI development server
make web        # Launch Vite React development server
make build      # Build frontend production bundle
```

---

## 📁 Repository Structure

```
.
├── api/                        # FastAPI REST service & Pydantic schemas
│   ├── app.py                  # Endpoints: /api/predict, /api/metrics, /api/health
│   └── models.py               # Strict Pydantic v2 patient & prediction schemas
├── artifacts/                  # Serialized ML artifacts & evaluation reports
│   ├── v1/                     # Calibrated models & feature transformers (CAD/LAD/LCX/RCA)
│   └── reports/                # Test-set metrics, confusion matrices, ROC curves
├── data/                       # Datasets & feature definitions
│   ├── z_alizadeh_sani.csv     # UCI dataset (303 rows, 55 features)
│   └── schema.json             # Feature metadata, units, and boundaries
├── docs/                       # Project documentation & hackathon deliverables
│   ├── ASSETS.md               # 3D GLB mesh licenses & vertex mappings (Deliverable 2)
│   ├── DATASET.md              # Feature taxonomy & leakage firewall rules (Deliverable 1)
│   ├── DEMO_VIDEO_SCRIPT.md    # Time-stamped director script & recording cue sheet (Deliverable 5)
│   └── TECHNICAL_REPORT.md     # 6-page comprehensive clinical & engineering report (Deliverable 4)
├── src/                        # Machine learning training & inference pipeline
│   ├── data.py                 # Dataset loading and categorical mappings
│   ├── evaluate.py             # ROC-AUC, PR-AUC, Brier score, and calibration curves
│   ├── explain.py              # TreeSHAP explainer generation & formatting
│   ├── pipeline.py             # DataLeakageFirewall & scikit-learn pipelines
│   └── train.py                # Hyperparameter tuning, 5-fold CV & model serialization
├── tests/                      # Automated test suite (35 tests)
│   ├── test_api.py             # FastAPI endpoint integration tests
│   └── test_leakage.py         # 31 unit tests validating zero target leakage
├── web/                        # React 19 + TypeScript + Three.js frontend
│   ├── src/
│   │   ├── components/         # CommandDeck (3D Heart), PatientForm, PredictionResults, ModelInsightsView
│   │   ├── store/              # Zustand global patient & visual state
│   │   └── App.tsx             # Root layout with clinical disclaimer & navigation
│   └── public/models/          # Optimized realistic 3D anatomical heart GLB
├── Dockerfile                  # Multi-stage production container build
├── pyproject.toml              # Project metadata & tool configuration
├── requirements.txt            # Pinned Python dependencies
└── README.md                   # This file
```

---

## ⚠️ Clinical Decision Support Disclaimer

> **RESEARCH PROTOTYPE — NOT CLEARED FOR PRIMARY CLINICAL DIAGNOSIS**  
> CardioVision 3D is an experimental medical informatics prototype developed for research and educational purposes. Model outputs represent statistical risk estimations derived from retrospective observational cohorts. This software must not be used as a standalone diagnostic device or as a substitute for invasive coronary angiography, computed tomography coronary angiography (CCTA), or the clinical judgment of a licensed cardiologist.
