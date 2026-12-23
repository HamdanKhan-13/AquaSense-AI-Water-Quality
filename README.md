# AquaSense AI — Surface Water Quality Classification

**AquaSense AI** is a full-stack machine-learning web application built for our university Artificial Intelligence project at **NUTECH | Islamabad** (submitted to **Mam Rabia Taj** by **Muhammad Kabeer Atif** and **Hamdan Khan**).

It evaluates six ML algorithms on the Figshare surface-water dataset (**2,818,006 cleaned observations**, **12 input features**, **61,689 sampling areas**) and deploys an **Area-Validated Decision Tree** (`99.87%` accuracy, `0.9969` Macro F1 across `12,338` unseen areas) through a FastAPI backend and modern interactive dashboard.

---

## Project Architecture

```text
AI Project/
├── backend/
│   ├── main.py                              # FastAPI REST API + static frontend mount
│   └── models/
│       └── aquasense_model_bundle.joblib    # Exported Decision Tree pipeline
├── frontend/
│   ├── index.html                           # Responsive Tailwind CSS dashboard (6 modules)
│   ├── style.css                            # Deep ocean-slate glassmorphic styles
│   ├── app.js                               # Chart.js visualizations & live API client
│   └── assets/
│       └── aquasense-hero.png               # Custom AI water-analytics hero illustration
├── Colab Training models/                   # Original Google Colab notebooks (untouched)
├── Dataset/                                 # Raw Combined_dataset.csv (git-ignored, >100 MB)
├── AI Project Proposal.docx                 # Project proposal submitted to Mam Rabia Taj
├── run.py                                   # Single-command launcher (opens browser automatically)
├── test_api.py                              # Automated FastAPI TestClient verification suite
├── requirements.txt                         # Python dependencies (unpinned for broad compatibility)
├── .gitignore                               # Keeps .venv, caches, and large CSVs out of Git
└── README.md
```

---

## Features & Proposal Modules

1. **Dataset Overview** — Animated KPI cards (`2,818,006` cleaned rows, `12` features, `5` classes, `61,689` areas), Doughnut & Bar charts for `CCME_WQI` class distribution (`Good`: 1,032,435, `Excellent`: 1,012,105, `Marginal`: 328,724, `Fair`: 317,774, `Poor`: 126,968), and waterbody coverage breakdown.
2. **Live Water Quality Prediction** — 3-column grouped input form for all 12 training features, **1-click sample presets** (*Excellent Mountain River*, *Fair Urban Lake*, *Poor Industrial Effluent*), radial confidence gauge, and animated 5-class probability bars via `POST /api/predict`.
3. **Model Performance Comparison** — Side-by-side table with "Best Model" badge and grouped bar chart for all 6 evaluated algorithms (`Decision Tree`: 99.87%, `XGBoost`: 99.24%, `Random Forest`: 99.17%, `MLP`: 95.99%, `Logistic Regression`: 92.02%, `SVM`: 83.71%) plus the **Area-Based Generalization** card (`99.87%` accuracy, `0.9969` Macro F1 across `12,338` unseen areas).
4. **ROC Curves** — Interactive One-vs-Rest multi-class ROC curves with AUC scores for all 5 classes (toggleable between **Area-Validated Decision Tree** and **Logistic Regression Baseline**).
5. **Confusion Matrix** — Toggleable heatmap matrices with counts / row-percentage switching and hover tooltips for both **Decision Tree** and **Logistic Regression**.
6. **Feature Importance** — Side-by-side horizontal bar charts comparing **Decision Tree Built-in Importance (Gini %)** and **Permutation Feature Importance (Macro F1 drop)**.

---

## Prerequisites

- **Python 3.10+** (verified on Python 3.15).
- Modern web browser (Chrome, Edge, Firefox, Safari) with internet access for CDN fonts/libraries (`Tailwind CSS`, `Chart.js`, `Lucide Icons`, `Google Fonts`).

---

## Step-by-Step Setup

### 1. Place the Trained Model File
Ensure the exported model bundle is located at:
```text
backend/models/aquasense_model_bundle.joblib
```
*(Already included in this repository folder. Do not move or rename it.)*

### 2. Create & Activate a Virtual Environment (`.venv`)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and retry.)*

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

| Package | Purpose |
| :--- | :--- |
| `fastapi` | High-performance REST API framework |
| `uvicorn` | ASGI server serving the API and static frontend |
| `joblib` | Loads `aquasense_model_bundle.joblib` |
| `pandas` | Builds ordered 1-row feature DataFrames for inference |
| `numpy` | Numerical array runtime |
| `scikit-learn` | Executes the trained preprocessing + Decision Tree pipeline |
| `pydantic` | Strict request validation for all 12 water-quality parameters |
| `httpx` | HTTP client used by FastAPI's `TestClient` |

---

## Running the Application

With `.venv` activated, run a single command:

```bash
python run.py
```

- Opens automatically at **http://127.0.0.1:8000**
- Interactive Swagger API documentation: **http://127.0.0.1:8000/docs**
- Health check endpoint: **http://127.0.0.1:8000/api/health**
- Analytics data endpoint: **http://127.0.0.1:8000/api/overview**

Press `Ctrl + C` in the terminal to stop the server.

---

## Running Automated Tests

To verify all API endpoints, static frontend assets, live preset predictions, and validation error handling:

```bash
python test_api.py
```

---

## REST API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Liveness status, loaded model metadata, encoder categories |
| `GET` | `/api/overview` | Dataset KPIs, class counts, benchmarks, ROC, confusion matrices, feature importances |
| `POST` | `/api/predict` | Validates 12 water-sample features and returns predicted `CCME_WQI` class & 5 probabilities |
| `GET` | `/` | Serves the static AquaSense AI frontend dashboard (zero CORS issues) |

---

## Responsible Use Disclaimer

AquaSense AI predicts surface-water quality classes derived from historical `CCME_WQI` labels in the Figshare monitoring dataset. It is an academic research and decision-support tool, not a replacement for certified laboratory water-safety testing.
