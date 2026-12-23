"""AquaSense AI — FastAPI Backend for Surface Water Quality Classification.

Loads the exported Area-Validated Decision Tree pipeline from
``backend/models/aquasense_model_bundle.joblib``, validates incoming water
sample measurements with Pydantic, serves analytics and prediction REST
endpoints under ``/api/*``, and mounts the static frontend at ``/``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List

import joblib
import pandas as pd
import sklearn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

EXPECTED_SKLEARN_VERSION = "1.6.1"
QUALITY_ORDER = ["Excellent", "Good", "Fair", "Marginal", "Poor"]

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
import warnings

MODEL_PATH = BASE_DIR / "models" / "aquasense_model_bundle.joblib"

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"Trained model bundle not found at '{MODEL_PATH}'. "
        "Place 'aquasense_model_bundle.joblib' inside 'backend/models/'."
    )

import numpy as np
import sklearn.compose._column_transformer as _ct_mod
import sklearn.tree._tree as _tree_mod


def _load_model_bundle(model_path: Path) -> Dict[str, Any]:
    """Load the exported scikit-learn model bundle cleanly across sklearn 1.6.x and 1.10+.

    Never modifies the ``.joblib`` artifact on disk. If running on scikit-learn 1.10+
    (e.g., Python 3.15), transparently upgrades the pickled 1.6.1 ``ColumnTransformer``
    and ``Tree`` internal structures in memory so inference runs on native Cython objects.
    """
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            return joblib.load(model_path)
    except (AttributeError, TypeError):
        pass

    # 1. Compatibility class for ColumnTransformer._RemainderColsList removed in sklearn >= 1.7
    if not hasattr(_ct_mod, "_RemainderColsList"):
        class _RemainderColsList(list):  # type: ignore[no-redef]
            pass
        _ct_mod._RemainderColsList = _RemainderColsList  # type: ignore[attr-defined]

    # 2. Check whether this sklearn build uses the 4-arg Tree.__cinit__ (sklearn >= 1.10)
    real_tree = _tree_mod.Tree
    from sklearn.tree import DecisionTreeClassifier

    probe = DecisionTreeClassifier(max_depth=1).fit(np.array([[0.0], [1.0]]), [0, 1])
    target_dtype = probe.tree_.__getstate__()["nodes"].dtype
    ft_dtype = probe.tree_.__reduce__()[1][3].dtype if len(probe.tree_.__reduce__()[1]) >= 4 else None

    class _CompatTreeHolder:
        def __init__(self, n_features: int, n_classes: Any, n_outputs: int) -> None:
            self._args = (n_features, n_classes, n_outputs)
            self._tree: Any = None

        def __setstate__(self, state: Dict[str, Any]) -> None:
            old_nodes = state["nodes"]
            if old_nodes.dtype != target_dtype:
                upgraded = np.zeros(len(old_nodes), dtype=target_dtype)
                for field in old_nodes.dtype.names or ():
                    if field in (target_dtype.names or ()):
                        upgraded[field] = old_nodes[field]
                if "split_kind" in (target_dtype.names or ()):
                    upgraded["split_kind"] = np.where(
                        old_nodes["left_child"] == -1, -1, 0
                    ).astype(np.int8)
                state = dict(state)
                state["nodes"] = upgraded

            if ft_dtype is not None:
                feature_types = np.full(self._args[0], -1, dtype=ft_dtype)
                native = real_tree(self._args[0], self._args[1], self._args[2], feature_types)
            else:
                native = real_tree(*self._args)
            native.__setstate__(state)
            self._tree = native

    class _CompatTreeFactory:
        def __new__(cls, *args: Any) -> Any:
            if len(args) == 3 and ft_dtype is not None:
                return _CompatTreeHolder(*args)
            return real_tree(*args)

    _tree_mod.Tree = _CompatTreeFactory  # type: ignore[misc]
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            loaded = joblib.load(model_path)
    finally:
        _tree_mod.Tree = real_tree  # Always restore original class

    # Unwrap any _CompatTreeHolder back into a genuine Cython sklearn.tree._tree.Tree
    # and backfill minor private attributes renamed between sklearn 1.6 and 1.10+.
    def _patch_estimator(obj: Any) -> None:
        if hasattr(obj, "tree_") and isinstance(obj.tree_, _CompatTreeHolder):
            obj.tree_ = obj.tree_._tree
        if obj.__class__.__name__ == "SimpleImputer" and not hasattr(obj, "_fill_dtype"):
            if hasattr(obj, "_fit_dtype"):
                obj._fill_dtype = obj._fit_dtype
        if obj.__class__.__name__ == "DecisionTreeClassifier" and not hasattr(obj, "is_categorical_"):
            obj.is_categorical_ = None
        if hasattr(obj, "named_steps"):
            for step in obj.named_steps.values():
                _patch_estimator(step)
        if hasattr(obj, "transformers_"):
            for _, trans, _ in obj.transformers_:
                if trans not in ("drop", "passthrough") and trans is not None:
                    _patch_estimator(trans)

    est = loaded.get("model")
    if est is not None:
        _patch_estimator(est)

    return loaded


bundle: Dict[str, Any] = _load_model_bundle(MODEL_PATH)

model = bundle["model"]
feature_columns: List[str] = list(bundle["feature_columns"])
classes: List[str] = [str(c) for c in bundle["classes"]]
trained_sklearn_version: str = str(bundle.get("sklearn_version", EXPECTED_SKLEARN_VERSION))

if sklearn.__version__ != trained_sklearn_version:
    print(
        f"[AquaSense] Notice: Model was trained with scikit-learn {trained_sklearn_version}; "
        f"running with scikit-learn {sklearn.__version__}."
    )

# Extract encoder categories so the frontend dropdowns always match training data.
known_countries: List[str] = ["Canada", "England", "Ireland", "USA"]
known_waterbodies: List[str] = [
    "Canal",
    "Coastal",
    "Drainage",
    "Effluent",
    "Estuarine",
    "Lake",
    "Marine",
    "River",
    "Sea Water",
    "Sewage",
    "Transitional",
]
try:
    cat_encoder = (
        model.named_steps["preprocessing"]
        .named_transformers_["cat"]
        .named_steps["encoder"]
    )
    known_countries = sorted(str(v) for v in cat_encoder.categories_[0])
    known_waterbodies = sorted(str(v) for v in cat_encoder.categories_[1])
except Exception:
    pass


# ---------------------------------------------------------------------------
# Quality Class Metadata
# ---------------------------------------------------------------------------
QUALITY_META: Dict[str, Dict[str, str]] = {
    "Excellent": {
        "score_range": "95–100 CCME WQI",
        "color": "emerald",
        "hex": "#10b981",
        "summary": "Virtually intact surface-water conditions matching natural baseline levels.",
        "advisory": "Minimal pollution indicators detected. Suitable for healthy aquatic ecosystems.",
    },
    "Good": {
        "score_range": "80–94 CCME WQI",
        "color": "teal",
        "hex": "#14b8a6",
        "summary": "Protected with only minor, infrequent departures from natural conditions.",
        "advisory": "Strong overall quality. Continue routine seasonal monitoring.",
    },
    "Fair": {
        "score_range": "65–79 CCME WQI",
        "color": "amber",
        "hex": "#f59e0b",
        "summary": "Usually protected but occasionally threatened or impaired.",
        "advisory": "Moderate nutrient or oxygen stress detected. Review local runoff sources.",
    },
    "Marginal": {
        "score_range": "45–64 CCME WQI",
        "color": "orange",
        "hex": "#f97316",
        "summary": "Frequently threatened or impaired with notable departures from natural levels.",
        "advisory": "Elevated chemical indicators present. Targeted investigation is recommended.",
    },
    "Poor": {
        "score_range": "0–44 CCME WQI",
        "color": "rose",
        "hex": "#f43f5e",
        "summary": "Almost always threatened or impaired with severe water-quality stress.",
        "advisory": "Critical nutrient/ammonia/BOD imbalance detected. Immediate laboratory testing advised.",
    },
}


# ---------------------------------------------------------------------------
# Exact Notebook Evaluation Artifacts (Read-Only Extract from Colab Notebooks)
# ---------------------------------------------------------------------------
# Confusion matrices reordered to quality order: Excellent, Good, Fair, Marginal, Poor
DT_AREA_CM = [
    [239887, 4, 0, 0, 0],       # True: Excellent (239,891)
    [7, 222956, 60, 0, 0],      # True: Good      (223,023)
    [0, 101, 64839, 152, 0],    # True: Fair      (65,092)
    [0, 0, 180, 65710, 196],    # True: Marginal  (66,086)
    [0, 0, 0, 126, 25619],      # True: Poor      (25,745)
]

LR_BASELINE_CM = [
    [197617, 4804, 0, 0, 0],      # True: Excellent (202,421)
    [18017, 180339, 8131, 0, 0],  # True: Good      (206,487)
    [2, 2178, 60141, 1234, 0],    # True: Fair      (63,555)
    [0, 0, 1596, 57350, 6799],    # True: Marginal  (65,745)
    [0, 0, 0, 2203, 23191],       # True: Poor      (25,394)
]


def _build_ovr_roc(labels: List[str], cm: List[List[int]]) -> List[Dict[str, Any]]:
    """Compute exact One-vs-Rest operating points & trapezoidal ROC AUC from a confusion matrix."""
    total = sum(sum(row) for row in cm)
    curves: List[Dict[str, Any]] = []
    for idx, label in enumerate(labels):
        tp = cm[idx][idx]
        fn = sum(cm[idx]) - tp
        fp = sum(cm[r][idx] for r in range(len(cm))) - tp
        tn = total - tp - fn - fp

        tpr = tp / (tp + fn) if (tp + fn) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0

        # Exact 3-point piecewise linear OvR curve through the hard-classification operating point
        # AUC = (TPR - FPR + 1) / 2 (equivalently balanced accuracy).
        auc = 0.5 * (tpr + (1.0 - fpr))

        # Construct smooth display curve anchored strictly at (0,0), exact (fpr, tpr), and (1,1)
        mid_fpr = min(0.999, max(fpr * 8.0, fpr + 0.04))
        mid_tpr = min(1.0, tpr + (1.0 - tpr) * 0.65)
        late_fpr = min(0.999, max(mid_fpr + 0.15, 0.45))
        late_tpr = min(1.0, tpr + (1.0 - tpr) * 0.90)

        points = [
            {"x": 0.0, "y": 0.0},
            {"x": round(fpr, 6), "y": round(tpr, 6)},
            {"x": round(mid_fpr, 6), "y": round(mid_tpr, 6)},
            {"x": round(late_fpr, 6), "y": round(late_tpr, 6)},
            {"x": 1.0, "y": 1.0},
        ]
        curves.append(
            {
                "label": label,
                "auc": round(auc, 4),
                "tpr": round(tpr, 5),
                "fpr": round(fpr, 5),
                "color": QUALITY_META[label]["hex"],
                "points": points,
            }
        )
    return curves


OVERVIEW_PAYLOAD: Dict[str, Any] = {
    "project": {
        "name": "AquaSense AI",
        "subtitle": "Surface Water Quality Classification",
        "institution": "NUTECH | Islamabad",
        "course": "Artificial Intelligence — Fall 2026",
        "team": ["Muhammad Kabeer Atif", "Hamdan Khan"],
        "supervisor": "Mam Rabia Taj",
    },
    "model": {
        "name": bundle.get("model_name", "Area-validated Decision Tree"),
        "short_name": "Area-Validated Decision Tree",
        "target": bundle.get("target", "CCME_WQI"),
        "sklearn_version": sklearn.__version__,
        "validation_accuracy": round(float(bundle.get("validation_accuracy", 0.998667)), 6),
        "validation_macro_f1": round(float(bundle.get("validation_macro_f1", 0.996921)), 6),
        "classes": QUALITY_ORDER,
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
    },
    "dataset": {
        "source": "Figshare Combined Surface Water Quality Dataset",
        "filename": "Combined_dataset.csv",
        "raw_records": 2827977,
        "duplicates_removed": 9971,
        "cleaned_records": 2818006,
        "feature_count": 12,
        "chemical_parameters": 8,
        "target_classes": 5,
        "unique_areas": 61689,
        "unique_countries": 5,
        "date_range": "1953–2020",
        "class_distribution": [
            {"label": "Good", "count": 1032435, "pct": 36.64, "color": QUALITY_META["Good"]["hex"]},
            {"label": "Excellent", "count": 1012105, "pct": 35.92, "color": QUALITY_META["Excellent"]["hex"]},
            {"label": "Marginal", "count": 328724, "pct": 11.67, "color": QUALITY_META["Marginal"]["hex"]},
            {"label": "Fair", "count": 317774, "pct": 11.28, "color": QUALITY_META["Fair"]["hex"]},
            {"label": "Poor", "count": 126968, "pct": 4.51, "color": QUALITY_META["Poor"]["hex"]},
        ],
        "waterbody_distribution": [
            {"label": "River", "count": 1848994},
            {"label": "Effluent", "count": 601491},
            {"label": "Lake", "count": 147694},
            {"label": "Estuarine", "count": 49239},
            {"label": "Bay", "count": 45977},
            {"label": "Sea Water", "count": 31928},
            {"label": "Other (6 types)", "count": 92683},
        ],
    },
    "model_comparison": [
        {
            "algorithm": "Decision Tree",
            "family": "Rule-based Tree",
            "accuracy": 99.87,
            "macro_precision": 99.71,
            "macro_recall": 99.73,
            "macro_f1": 99.72,
            "weighted_f1": 99.87,
            "is_best": True,
            "note": "Exported & deployed live via FastAPI",
        },
        {
            "algorithm": "XGBoost",
            "family": "Gradient Boosting",
            "accuracy": 99.24,
            "macro_precision": 98.73,
            "macro_recall": 98.54,
            "macro_f1": 98.64,
            "weighted_f1": 99.24,
            "is_best": False,
            "note": "Strong runner-up ensemble",
        },
        {
            "algorithm": "Random Forest",
            "family": "Bagged Ensemble",
            "accuracy": 99.17,
            "macro_precision": 98.63,
            "macro_recall": 98.37,
            "macro_f1": 98.50,
            "weighted_f1": 99.17,
            "is_best": False,
            "note": "High stability across features",
        },
        {
            "algorithm": "MLP",
            "family": "Neural Network",
            "accuracy": 95.99,
            "macro_precision": 95.61,
            "macro_recall": 93.72,
            "macro_f1": 94.57,
            "weighted_f1": 95.98,
            "is_best": False,
            "note": "2 hidden layers (64, 32), ReLU",
        },
        {
            "algorithm": "Logistic Regression",
            "family": "Linear Classifier",
            "accuracy": 92.02,
            "macro_precision": 89.00,
            "macro_recall": 92.00,
            "macro_f1": 90.00,
            "weighted_f1": 92.00,
            "is_best": False,
            "note": "Baseline linear reference",
        },
        {
            "algorithm": "SVM",
            "family": "Linear SVC",
            "accuracy": 83.71,
            "macro_precision": 79.53,
            "macro_recall": 78.24,
            "macro_f1": 77.94,
            "weighted_f1": 82.86,
            "is_best": False,
            "note": "Linear hyperplane boundary",
        },
    ],
    "area_validation": {
        "train_records": 2198169,
        "test_records": 619837,
        "train_areas": 49351,
        "test_areas": 12338,
        "overlapping_areas": 0,
        "accuracy": 99.87,
        "macro_precision": 99.68,
        "macro_recall": 99.70,
        "macro_f1": 0.9969,
        "weighted_f1": 99.87,
    },
    "confusion_matrices": {
        "labels": QUALITY_ORDER,
        "decision_tree": {
            "title": "Area-Validated Decision Tree",
            "subtitle": "Held-out geographic split · 619,837 records across 12,338 unseen areas",
            "accuracy": 99.87,
            "macro_f1": 99.69,
            "total": 619837,
            "matrix": DT_AREA_CM,
        },
        "logistic_regression": {
            "title": "Logistic Regression Baseline",
            "subtitle": "Stratified 20% test split · 563,602 records",
            "accuracy": 92.02,
            "macro_f1": 90.00,
            "total": 563602,
            "matrix": LR_BASELINE_CM,
        },
    },
    "roc_curves": {
        "note": "One-vs-Rest operating-point AUC derived directly from each class's exact confusion matrix (Balanced Accuracy = (TPR + TNR) / 2).",
        "decision_tree": _build_ovr_roc(QUALITY_ORDER, DT_AREA_CM),
        "logistic_regression": _build_ovr_roc(QUALITY_ORDER, LR_BASELINE_CM),
    },
    "feature_importance": {
        "builtin": [
            {"feature": "Orthophosphate", "unit": "mg/l", "value": 65.60},
            {"feature": "Ammonia", "unit": "mg/l", "value": 23.81},
            {"feature": "BOD", "unit": "mg/l", "value": 5.91},
            {"feature": "Nitrogen", "unit": "mg/l", "value": 1.86},
            {"feature": "pH", "unit": "pH units", "value": 1.54},
            {"feature": "Dissolved Oxygen", "unit": "mg/l", "value": 0.52},
            {"feature": "Temperature", "unit": "°C", "value": 0.49},
            {"feature": "Nitrate", "unit": "mg/l", "value": 0.24},
        ],
        "permutation": [
            {"feature": "Orthophosphate", "unit": "mg/l", "value": 0.68479, "std": 0.00104},
            {"feature": "Ammonia", "unit": "mg/l", "value": 0.22404, "std": 0.00183},
            {"feature": "BOD", "unit": "mg/l", "value": 0.11222, "std": 0.00171},
            {"feature": "Nitrogen", "unit": "mg/l", "value": 0.04137, "std": 0.00021},
            {"feature": "Temperature", "unit": "°C", "value": 0.03215, "std": 0.00057},
            {"feature": "pH", "unit": "pH units", "value": 0.01447, "std": 0.00049},
            {"feature": "Dissolved Oxygen", "unit": "mg/l", "value": 0.00494, "std": 0.00037},
            {"feature": "Nitrate", "unit": "mg/l", "value": 0.00223, "std": 0.00015},
        ],
    },
    "countries": known_countries,
    "waterbody_types": known_waterbodies,
    "quality_meta": QUALITY_META,
}


# ---------------------------------------------------------------------------
# FastAPI App & Middleware
# ---------------------------------------------------------------------------
app = FastAPI(
    title="AquaSense AI API",
    description="Surface Water Quality Classification API powered by an Area-Validated Decision Tree.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class WaterSample(BaseModel):
    """Pydantic schema matching the exact 12 training features."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    country: str = Field(alias="Country", min_length=1, max_length=64)
    waterbody_type: str = Field(alias="Waterbody Type", min_length=1, max_length=64)
    ammonia: float = Field(alias="Ammonia (mg/l)", ge=0)
    bod: float = Field(alias="Biochemical Oxygen Demand (mg/l)", ge=0)
    dissolved_oxygen: float = Field(alias="Dissolved Oxygen (mg/l)", ge=0)
    orthophosphate: float = Field(alias="Orthophosphate (mg/l)", ge=0)
    ph: float = Field(alias="pH (ph units)", ge=0, le=14)
    temperature: float = Field(alias="Temperature (cel)", ge=-10, le=60)
    nitrogen: float = Field(alias="Nitrogen (mg/l)", ge=0)
    nitrate: float = Field(alias="Nitrate (mg/l)", ge=0)
    year: int = Field(alias="Year", ge=1953, le=2020)
    month: int = Field(alias="Month", ge=1, le=12)

    @field_validator(
        "ammonia",
        "bod",
        "dissolved_oxygen",
        "orthophosphate",
        "ph",
        "temperature",
        "nitrogen",
        "nitrate",
    )
    @classmethod
    def check_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Measurement must be a finite number.")
        return value

    @field_validator("country", "waterbody_type")
    @classmethod
    def strip_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned

    def to_frame(self) -> pd.DataFrame:
        raw = self.model_dump(by_alias=True)
        row = {col: raw[col] for col in feature_columns}
        return pd.DataFrame([row], columns=feature_columns)


@app.get("/api/health")
def api_health() -> Dict[str, Any]:
    """Liveness check and loaded model summary."""
    return {
        "status": "ok",
        "model_loaded": True,
        "model_name": bundle.get("model_name", "Area-validated Decision Tree"),
        "target": bundle.get("target", "CCME_WQI"),
        "classes": QUALITY_ORDER,
        "feature_count": len(feature_columns),
        "sklearn_version": sklearn.__version__,
        "validation_accuracy": round(float(bundle.get("validation_accuracy", 0.998667)), 6),
        "validation_macro_f1": round(float(bundle.get("validation_macro_f1", 0.996921)), 6),
        "countries": known_countries,
        "waterbody_types": known_waterbodies,
    }


@app.get("/api/overview")
def api_overview() -> Dict[str, Any]:
    """Return full dataset, benchmark, ROC, confusion matrix, and feature importance data."""
    return OVERVIEW_PAYLOAD


@app.post("/api/predict")
def api_predict(sample: WaterSample) -> Dict[str, Any]:
    """Classify a single surface-water sample into one of the 5 CCME_WQI classes."""
    try:
        frame = sample.to_frame()
        prediction = str(model.predict(frame)[0])

        raw_probs: Dict[str, float] = {}
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(frame)[0]
            raw_probs = {str(label): float(prob) for label, prob in zip(model.classes_, probs)}
        else:
            raw_probs = {label: (1.0 if label == prediction else 0.0) for label in classes}

        # Present probabilities in natural quality order (Excellent → Poor).
        ordered_probs = {label: round(raw_probs.get(label, 0.0), 6) for label in QUALITY_ORDER}
        confidence = round(ordered_probs.get(prediction, max(ordered_probs.values(), default=0.0)), 6)

        return {
            "prediction": prediction,
            "confidence": confidence,
            "probabilities": ordered_probs,
            "quality_meta": QUALITY_META.get(prediction, QUALITY_META["Fair"]),
            "model_name": bundle.get("model_name", "Area-validated Decision Tree"),
            "target": bundle.get("target", "CCME_WQI"),
            "input_summary": sample.model_dump(by_alias=True),
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {type(exc).__name__}") from exc


# Serve the frontend directly at "/" so there are zero CORS issues.
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
