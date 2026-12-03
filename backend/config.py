from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Put your downloaded LightGBM pickle here.
MODEL_PATH = BASE_DIR / "models" / "lgbm_final.pkl"

# IMPORTANT:
# "class" is normally the target column, not a model feature.
# Leave this False unless your trained model was explicitly trained
# with "class" as an input feature.
INCLUDE_CLASS_IN_MODEL_INPUT = False

# Exact model feature order requested in the project.
ALL_COLUMNS_IN_PROJECT_ORDER = [
    "checking_status",
    "duration",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_status",
    "employment",
    "installment_commitment",
    "personal_status",
    "other_parties",
    "residence_since",
    "property_magnitude",
    "age",
    "other_payment_plans",
    "housing",
    "existing_credits",
    "job",
    "num_dependents",
    "own_telephone",
    "foreign_worker",
    "class",
]

MODEL_FEATURE_ORDER = (
    ALL_COLUMNS_IN_PROJECT_ORDER
    if INCLUDE_CLASS_IN_MODEL_INPUT
    else [c for c in ALL_COLUMNS_IN_PROJECT_ORDER if c != "class"]
)
