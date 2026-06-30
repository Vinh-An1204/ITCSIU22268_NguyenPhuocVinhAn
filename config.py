from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

IMAGE_SIZE = 224
NUM_CLASSES = 7

LABEL_INFO = {
    "akiec": {
        "full": "Actinic Keratosis",
        "risk": "HIGH",
        "color": "#ef4444",
    },
    "bcc": {
        "full": "Basal Cell Carcinoma",
        "risk": "HIGH",
        "color": "#f97316",
    },
    "bkl": {
        "full": "Benign Keratosis",
        "risk": "LOW",
        "color": "#22c55e",
    },
    "df": {
        "full": "Dermatofibroma",
        "risk": "LOW",
        "color": "#4ade80",
    },
    "mel": {
        "full": "Melanoma",
        "risk": "CRITICAL",
        "color": "#dc2626",
    },
    "nv": {
        "full": "Melanocytic Nevi",
        "risk": "LOW",
        "color": "#86efac",
    },
    "vasc": {
        "full": "Vascular Lesions",
        "risk": "MEDIUM",
        "color": "#eab308",
    },
}

LABELS = list(LABEL_INFO.keys())
RISK_COLOR = {
    "CRITICAL": "#dc2626",
    "HIGH": "#f97316",
    "MEDIUM": "#eab308",
    "LOW": "#22c55e",
}