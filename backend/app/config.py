from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_CHECKPOINT_PATH = BASE_DIR / "ml" / "ordinal" / "best_ordinal_densenet121.pth"
DATA_DIR = BASE_DIR / "dataset"

# Class Mapping & Severity Details
KL_GRADE_INFO = {
    0: {
        "name": "Normal",
        "severity": "Healthy / No OA",
        "color": "#10b981", # Emerald green
        "badge": "success",
        "description": "Radiographically normal knee joint. No evidence of joint space narrowing, osteophytes, or subchondral sclerosis."
    },
    1: {
        "name": "Doubtful",
        "severity": "Doubtful OA",
        "color": "#3b82f6", # Blue
        "badge": "info",
        "description": "Doubtful joint space narrowing and possible osteophytic lipping."
    },
    2: {
        "name": "Mild",
        "severity": "Minimal / Mild OA",
        "color": "#f59e0b", # Amber
        "badge": "warning",
        "description": "Definite osteophytes present with possible joint space narrowing."
    },
    3: {
        "name": "Moderate",
        "severity": "Moderate OA",
        "color": "#f97316", # Orange
        "badge": "warning",
        "description": "Multiple moderate osteophytes, definite joint space narrowing, subchondral sclerosis, and possible bone contour deformity."
    },
    4: {
        "name": "Severe",
        "severity": "Severe OA",
        "color": "#ef4444", # Red
        "badge": "danger",
        "description": "Large osteophytes, severe joint space narrowing, marked subchondral sclerosis, and definite bone end deformity."
    }
}

CLINICAL_DISCLAIMER = (
    "DISCLAIMER: This system is an artificial intelligence research demonstration tool for "
    "algorithm benchmarking. It is NOT a certified medical device and has NOT been approved by the FDA or CE "
    "for clinical diagnosis. Outputs must NEVER be used for clinical decision-making, patient diagnosis, "
    "or treatment planning. Always consult a licensed radiologist or orthopedic specialist."
)

HOSPITAL_DISCLAIMER = (
    "Hospital information and rankings are provided for informational purposes and are not medical endorsements. "
    "Rankings and services can change. Confirm services, availability, and suitability directly with the healthcare provider."
)
