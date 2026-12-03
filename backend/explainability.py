REASON_TAXONOMY = {
    "checking_status": {
        "category": "Liquidity",
        "reason_code": "RC01",
        "message": "Your available checking-account balance indicates limited short-term financial capacity.",
        "actionable": True,
    },
    "duration": {
        "category": "Loan Request",
        "reason_code": "RC02",
        "message": "The requested repayment duration is relatively long.",
        "actionable": True,
    },
    "credit_history": {
        "category": "Credit History",
        "reason_code": "RC03",
        "message": "Your previous repayment history indicates increased credit risk.",
        "actionable": False,
    },
    "purpose": {
        "category": "Loan Characteristics",
        "reason_code": "RC04",
        "message": "The stated loan purpose is associated with a higher observed repayment risk.",
        "actionable": False,
    },
    "credit_amount": {
        "category": "Loan Request",
        "reason_code": "RC05",
        "message": "The requested credit amount is high relative to your current financial profile.",
        "actionable": True,
    },
    "savings_status": {
        "category": "Financial Reserves",
        "reason_code": "RC06",
        "message": "Your available savings indicate limited financial reserves.",
        "actionable": True,
    },
    "employment": {
        "category": "Employment Stability",
        "reason_code": "RC07",
        "message": "Your employment history indicates limited employment stability.",
        "actionable": True,
    },
    "installment_commitment": {
        "category": "Repayment Capacity",
        "reason_code": "RC08",
        "message": "The expected instalment obligation is high relative to your financial profile.",
        "actionable": True,
    },
    "other_parties": {
        "category": "Loan Support",
        "reason_code": "RC10",
        "message": "The available guarantor or co-applicant information indicates additional risk.",
        "actionable": False,
    },
    "residence_since": {
        "category": "Residential Stability",
        "reason_code": "RC11",
        "message": "The available records indicate limited residential stability.",
        "actionable": False,
    },
    "property_magnitude": {
        "category": "Asset Profile",
        "reason_code": "RC12",
        "message": "The available asset profile provides limited financial security.",
        "actionable": False,
    },
    "age": {
        "category": "Restricted Attribute",
        "reason_code": "RC13",
        "message": "Age-related information influenced the prediction.",
        "actionable": False,
    },
    "other_payment_plans": {
        "category": "Existing Obligations",
        "reason_code": "RC14",
        "message": "Other payment obligations increase your total repayment burden.",
        "actionable": True,
    },
    "housing": {
        "category": "Housing Profile",
        "reason_code": "RC15",
        "message": "The current housing profile is associated with increased repayment risk.",
        "actionable": False,
    },
    "existing_credits": {
        "category": "Existing Obligations",
        "reason_code": "RC16",
        "message": "Multiple existing credit obligations increase your repayment burden.",
        "actionable": True,
    },
    "job": {
        "category": "Employment Stability",
        "reason_code": "RC17",
        "message": "The available occupational profile indicates limited income stability.",
        "actionable": False,
    },
    "num_dependents": {
        "category": "Financial Commitments",
        "reason_code": "RC18",
        "message": "Existing dependent-related commitments may reduce repayment capacity.",
        "actionable": False,
    },
    "own_telephone": {
        "category": "Contact Information",
        "reason_code": "RC19",
        "message": "The available contact profile contributed to the model prediction.",
        "actionable": False,
    },
    "foreign_worker": {
        "category": "Restricted Attribute",
        "reason_code": "RC20",
        "message": "Nationality or worker-status information influenced the prediction.",
        "actionable": False,
    },
}


def _feature_names_from_result(result: dict) -> list[str]:
    """
    Extract feature names from the model/recommender result.
    Supports:
      - negative_shap: pandas Series/dict
      - top_interaction_features: pandas Series/dict
      - individual_results: list of dicts with `feature` / `features`
      - interaction_results: list of dicts with `features`
    """
    names = []

    for key in ("negative_shap", "top_interaction_features"):
        value = result.get(key, {})
        if hasattr(value, "index"):
            names.extend([str(x) for x in value.index])
        elif isinstance(value, dict):
            names.extend([str(x) for x in value.keys()])

    for key in ("individual_results", "interaction_results"):
        value = result.get(key, []) or []
        if isinstance(value, list):
            for item in value:
                if not isinstance(item, dict):
                    continue
                if "feature" in item:
                    names.append(str(item["feature"]))
                for feature in item.get("features", []) or []:
                    names.append(str(feature))

    # Preserve order and remove duplicates.
    return list(dict.fromkeys(names))


def build_explanations(result: dict) -> list[dict]:
    """Build human-readable taxonomy explanations without exposing probabilities."""
    explanations = []

    for feature in _feature_names_from_result(result):
        taxonomy = REASON_TAXONOMY.get(feature)
        if not taxonomy:
            continue

        explanations.append({
            "feature": feature,
            "category": taxonomy["category"],
            "reason_code": taxonomy["reason_code"],
            "message": taxonomy["message"],
            "actionable": taxonomy["actionable"],
        })

    return explanations
