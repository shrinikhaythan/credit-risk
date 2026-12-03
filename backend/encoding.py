from .config import ALL_COLUMNS_IN_PROJECT_ORDER, MODEL_FEATURE_ORDER, INCLUDE_CLASS_IN_MODEL_INPUT
import math 
ENCODING_MAPS = {
    "checking_status": {
        "<0": 0,
        "0<=X<200": 1,
        ">=200": 2,
        "no checking": 3,
    },
    "credit_history": {
        "critical/other existing credit": 0,
        "delayed previously": 1,
        "existing paid": 2,
        "all paid": 3,
        "no credits/all paid": 4,
    },
    "purpose": {
        "radio/tv": 0,
        "education": 1,
        "furniture/equipment": 2,
        "new car": 3,
        "used car": 4,
        "business": 5,
        "domestic appliance": 6,
        "repairs": 7,
        "other": 8,
        "retraining": 9,
    },
    "savings_status": {
        "no known savings": 0,
        "<100": 1,
        "100<=X<500": 2,
        "500<=X<1000": 3,
        ">=1000": 4,
    },
    "employment": {
        "unemployed": 0,
        "<1": 1,
        "1<=X<4": 2,
        "4<=X<7": 3,
        ">=7": 4,
    },
    "personal_status": {
        "male single": 0,
        "female div/dep/mar": 1,
        "male div/sep": 2,
        "male mar/wid": 3,
    },
    "other_parties": {
        "none": 0,
        "guarantor": 1,
        "co applicant": 2,
    },
    "property_magnitude": {
        "real estate": 0,
        "life insurance": 1,
        "car": 2,
        "no known property": 3,
    },
    "other_payment_plans": {
        "none": 0,
        "bank": 1,
        "stores": 2,
    },
    "housing": {
        "own": 0,
        "rent": 1,
        "for free": 2,
    },
    "job": {
        "unemp/unskilled non res": 0,
        "unskilled resident": 1,
        "skilled": 2,
        "high qualif/self emp/mgmt": 3,
    },
    "own_telephone": {
        "none": 0,
        "yes": 1,
    },
    "foreign_worker": {
        "no": 0,
        "yes": 1,
    },
    "class": {
        "bad": 0,
        "good": 1,
    },
}

NUMERIC_FIELDS = {
    "duration",
    "credit_amount",
    "installment_commitment",
    "residence_since",
    "age",
    "existing_credits",
    "num_dependents",
}

CATEGORICAL_FIELDS = set(ENCODING_MAPS) - NUMERIC_FIELDS
def convert_checking_status(value):

    value = float(value)

    if value == -1:
        return "no checking"
    elif value < 0:
        return "<0"
    elif value < 200:
        return "0<=X<200"
    else:
        return ">=200"

def convert_savings_status(value):

    value = float(value)

    if value == -1:
        return "no known savings"
    elif value < 100:
        return "<100"
    elif value < 500:
        return "100<=X<500"
    elif value < 1000:
        return "500<=X<1000"
    else:
        return ">=1000"

def convert_installment_commitment(value) : 
    value=float(value) 
    if(value<20) :
        return 4
    elif(value>20 and  value<=35) :
        return 3
    elif(value>35 and value<=55) :
        return 2
    else : 
        return 1 





def convert_employment(value):

    value = float(value)

    if value == 0:
        return "unemployed"
    elif value < 1:
        return "<1"
    elif value < 4:
        return "1<=X<4"
    elif value < 7:
        return "4<=X<7"
    else:
        return ">=7"




def encode_payload(payload: dict) -> dict:
    """
    Converts frontend numerical/text values into the exact encoded
    representation expected by the trained ML model.
    """

    payload = payload.copy()
    payload["installment_commitment"]=convert_installment_commitment(payload["installment_commitment"])

    # STEP 1: Convert numerical inputs into categorical labels

    if "checking_status" in payload and payload["checking_status"] not in ("", None):
        payload["checking_status"] = convert_checking_status(
            payload["checking_status"]
        )

    if "savings_status" in payload and payload["savings_status"] not in ("", None):
        payload["savings_status"] = convert_savings_status(
            payload["savings_status"]
        )

    if "employment" in payload and payload["employment"] not in ("", None):
        payload["employment"] = convert_employment(
            payload["employment"]
        )

    # STEP 2: Check required fields

    required = set(MODEL_FEATURE_ORDER)

    if not INCLUDE_CLASS_IN_MODEL_INPUT:
        required.discard("class")

    missing = [
        field for field in required
        if field not in payload or payload[field] in ("", None)
    ]

    if missing:
        raise ValueError(
            "Missing required fields: " + ", ".join(sorted(missing))
        )

    # STEP 3: Encode all features

    encoded = {}

    for field in ALL_COLUMNS_IN_PROJECT_ORDER:

        if field == "class" and not INCLUDE_CLASS_IN_MODEL_INPUT:
            continue

        value = payload.get(field)

        # Categorical features
        if field in ENCODING_MAPS and field not in NUMERIC_FIELDS:

            if isinstance(value, str):

                normalized = value.strip().lower()

                lookup = {
                    str(k).lower(): v
                    for k, v in ENCODING_MAPS[field].items()
                }

                if normalized not in lookup:
                    allowed = ", ".join(ENCODING_MAPS[field].keys())

                    raise ValueError(
                        f"Invalid value for {field}: '{value}'. "
                        f"Allowed values: {allowed}"
                    )

                encoded[field] = lookup[normalized]

            else:
                raise ValueError(
                    f"{field} must be provided as a valid category."
                )

        # Numerical features
        elif field in NUMERIC_FIELDS:

            try:
                number = float(value)

            except (TypeError, ValueError):
                raise ValueError(f"{field} must be numeric.")

            if not math.isfinite(number):
                raise ValueError(f"{field} must be finite.")

            encoded[field] = number

        # Class feature
        elif field == "class":

            normalized = str(value).strip().lower()

            if normalized not in {"bad", "good"}:
                raise ValueError("class must be 'bad' or 'good'.")

            encoded[field] = ENCODING_MAPS["class"][normalized]

    # STEP 4: Return features in the exact model order

    return {
        field: encoded[field]
        for field in MODEL_FEATURE_ORDER
    }



def encoding_options():
    """Used by the frontend metadata endpoint."""
    options = {
        field: list(mapping.keys())
        for field, mapping in ENCODING_MAPS.items()
        if field != "class" or INCLUDE_CLASS_IN_MODEL_INPUT
    }

    options.pop("checking_status", None)
    options.pop("savings_status", None)
    options.pop("employment", None)

    return options