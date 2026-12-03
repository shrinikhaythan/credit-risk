"""
MODEL INTEGRATION POINT
=======================

This is the main file you need to edit.

Your existing project already has:
1. LightGBM inference.
2. SHAP/feature analysis.
3. Recommendation/interaction logic.
4. A result dictionary.

Plug that existing logic into `run_model_and_recommender()`.

The backend passes an ENCODED feature dictionary in the exact order defined
in config.py.

Do not put the frontend/UI logic here.
"""
import numpy as np
import pandas as pd
import shap
import itertools




ACCEPT_THRESHOLD = 0.52
MAX_NUMERIC_CHANGE = 0.80
CREDIT_AMOUNT_STEP = 0.01
DURATION_STEP = 1
TOP_K_INTERACTION = 4



SHORT_TERM_FEATURES = [
    "credit_amount",
    "duration",
    "installment_commitment",
    "other_parties",
    "other_payment_plans",
    "existing_credits"
]



CATEGORICAL_VALUES = {

    "installment_commitment": [1, 2, 3, 4],

    "other_parties": [0, 1, 2],

    "other_payment_plans": [0, 1, 2],

}


from pathlib import Path
import joblib
import pandas as pd

from .config import MODEL_PATH, MODEL_FEATURE_ORDER


_model = None


def load_model():
    global _model

    if _model is None:
        if not Path(MODEL_PATH).exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. "
                "Put your downloaded lgbm_model.pkl in the models/ directory."
            )
        _model = joblib.load(MODEL_PATH)

    return _model


def run_model_and_recommender(features: dict) -> dict:
    """
    ============================================================
    PLUG YOUR EXISTING INFERENCE + RECOMMENDATION CODE HERE.
    ============================================================

    `features` is already encoded, for example:

        {
            "checking_status": 3,
            "duration": 12.0,
            ...
        }

    The order is guaranteed by MODEL_FEATURE_ORDER.

    Your existing code can return the exact structure you showed:

        {
            "current_probability": ...,
            "negative_shap": ...,
            "top_interaction_features": ...,
            "individual_results": [...],
            "interaction_results": [...]
        }

    IMPORTANT:
    The API layer strips the probability before sending the response
    to the browser.
    """

    # ------------------------------------------------------------
    # EXAMPLE ONLY.
    # Delete this example and paste/call your actual logic.
    # ------------------------------------------------------------

    model = load_model()

    # Convert to one-row DataFrame with exact column order.


    # Example model call:
    # prediction = model.predict(X)
    
    # IMPORTANT:
    # Replace everything below with your existing inference code,
    # SHAP code and recommendation code.
    #
    # Example:
    #
    # result = your_existing_inference_function(
    #     model=model,
    #     input_df=X,
    # )
    # return result
    X_input = pd.DataFrame(
    [features],
    columns=MODEL_FEATURE_ORDER
)
    results = generate_short_term_counterfactuals(
    model=model,
    X=X_input,
    threshold=0.52)
    filtered_results=remove_redundant_counterfactuals(results, threshold=0.52)
    return filtered_results

def generate_short_term_counterfactuals(
    model,
    X,
    threshold=ACCEPT_THRESHOLD,
    top_k=TOP_K_INTERACTION
):
    """
    Complete short-term counterfactual pipeline.
    """

    current_probability = get_accept_probability(
        model,
        X
    )

    if current_probability >= threshold:

        return {
            "current_probability": current_probability,
            "negative_shap": None,
            "individual_results": [],
            "interaction_results": []
        }

    # --------------------------------------------------------
    # Negative Class-0 SHAP
    # --------------------------------------------------------

    negative_shap = get_actionable_short_term_features(
        model,
        X
    )

    if negative_shap.empty:

        return {
            "current_probability": current_probability,
            "negative_shap": negative_shap,
            "individual_results": [],
            "interaction_results": []
        }

    # --------------------------------------------------------
    # Individual Feature Search
    # --------------------------------------------------------

    individual_results = search_all_individual_features(
        model,
        X,
        negative_shap.index.tolist(),
        threshold
    )

    # --------------------------------------------------------
    # Top-K Features for Interaction
    # --------------------------------------------------------

    top_features = get_top_interaction_features(
        negative_shap,
        k=top_k
    )

    # --------------------------------------------------------
    # Interaction Search
    # --------------------------------------------------------

    interaction_results = search_all_interactions(
        model,
        X,
        top_features.index.tolist(),
        threshold
    )

    # --------------------------------------------------------
    # Return Everything
    # --------------------------------------------------------

    return {
        "current_probability": current_probability,
        "negative_shap": negative_shap,
        "top_interaction_features": top_features,
        "individual_results": individual_results,
        "interaction_results": interaction_results
    }

def get_accept_probability(model, X):
    """
    Returns P(Class 0 / Accept).
    """

    return model.predict_proba(X)[0][0]



def get_class0_shap_values(model, X):
    """
    Returns Class-0-oriented SHAP values.

    The current LightGBM TreeExplainer setup explains
    the Class-1 raw margin, so signs are reversed to obtain
    Class-0 direction.
    """

    explainer = shap.TreeExplainer(model)

    shap_explanation = explainer(X)

    class1_values = shap_explanation.values[0]

    class0_values = -class1_values

    return pd.Series(
        class0_values,
        index=X.columns
    )



def get_negative_shap_features(model, X):
    """
    Returns features whose Class-0 SHAP value is negative.
    """

    shap_values = get_class0_shap_values(model, X)

    negative_features = shap_values[
        shap_values < 0
    ].sort_values()

    return negative_features



def get_actionable_short_term_features(model, X):
    """
    Returns negative-SHAP features that belong to the
    short-term actionable feature group.
    """

    negative_features = get_negative_shap_features(model, X)

    features = [
        feature
        for feature in negative_features.index
        if feature in SHORT_TERM_FEATURES
    ]

    return negative_features.loc[features]

def generate_credit_amount_candidates(
    current_value,
    step=CREDIT_AMOUNT_STEP,
    max_change=MAX_NUMERIC_CHANGE
):
    """
    Generates credit amount candidates.

    Each iteration reduces the ORIGINAL value by `step`.
    Maximum total reduction = `max_change`.
    """

    candidates = []

    reduction = step

    while reduction <= max_change:

        new_value = current_value * (1 - reduction)

        candidates.append(new_value)

        reduction += step

    return candidates



def generate_duration_candidates(
    current_value,
    max_change=MAX_NUMERIC_CHANGE
):
    """
    Generates duration candidates.

    Duration decreases by one month per iteration.
    Maximum total reduction = 15%.
    """

    minimum_value = current_value * (1 - max_change)

    candidates = []

    new_value = current_value - DURATION_STEP

    while new_value >= minimum_value:

        candidates.append(int(new_value))

        new_value -= DURATION_STEP

    return candidates

def generate_existing_credits_candidates(current_value):
    current_value = int(current_value)

    return [
        value
        for value in range(current_value - 1, 1, -1)
    ]

def generate_installment_commitment_candidates(current_value) :
    current_value=int(current_value)
    return [
        value 
        for value in range(current_value+1,5,1 ) 
    ]


def generate_categorical_candidates(
    feature,
    current_value
):
    """
    Returns all valid alternative categories.
    """

    valid_values = CATEGORICAL_VALUES[feature]

    candidates = [
        value
        for value in valid_values
        if value != current_value
    ]

    return candidates

def generate_candidates(feature, current_value):
    """
    Selects the appropriate candidate-generation strategy
    based on the feature.
    """

    if feature == "credit_amount":

        return generate_credit_amount_candidates(
            current_value=current_value,
            step=CREDIT_AMOUNT_STEP,
            max_change=MAX_NUMERIC_CHANGE
        )
    elif feature == "existing_credits":
        return generate_existing_credits_candidates(
            current_value
        )

    elif feature == "duration":

        return generate_duration_candidates(
            current_value=current_value,
            max_change=MAX_NUMERIC_CHANGE
        )
    elif feature=="installment_commitment" : 
        return generate_installment_commitment_candidates(current_value)

    elif feature in CATEGORICAL_VALUES:

        return generate_categorical_candidates(
            feature=feature,
            current_value=current_value
        )

    else:

        return []



def create_single_counterfactual(
    X,
    feature,
    new_value
):
    """
    Creates a copy of X with only one feature changed.
    """

    X_new = X.copy()

    X_new.loc[:, feature] = new_value

    return X_new

def search_single_feature(
    model,
    X,
    feature,
    threshold=ACCEPT_THRESHOLD
):
    """
    Searches one feature independently.

    Stops at the FIRST candidate that reaches
    the acceptance threshold.
    """

    current_value = X.iloc[0][feature]

    candidates = generate_candidates(
        feature,
        current_value
    )

    for new_value in candidates:

        X_new = create_single_counterfactual(
            X,
            feature,
            new_value
        )

        probability = get_accept_probability(
            model,
            X_new
        )

        if probability >= threshold:

            return {
                "type": "individual",
                "features": [feature],
                "original_values": {
                    feature: current_value
                },
                "new_values": {
                    feature: new_value
                },
                "probability": probability
            }

    return None



def search_all_individual_features(
    model,
    X,
    features,
    threshold=ACCEPT_THRESHOLD
):
    """
    Searches every feature independently.

    A successful feature does NOT stop the overall search.
    """

    results = []

    for feature in features:

        result = search_single_feature(
            model,
            X,
            feature,
            threshold
        )

        if result is not None:

            results.append(result)

    return results

def get_top_interaction_features(
    shap_values,
    k=TOP_K_INTERACTION
):
    """
    Returns the K most negative SHAP features.
    """

    return shap_values.sort_values().head(k)




def generate_interaction_subsets(features):
    """
    Generates all non-empty subsets.

    For 3 features:

    A
    B
    C
    A+B
    A+C
    B+C
    A+B+C
    """

    subsets = []

    for r in range(1, len(features) + 1):

        combinations = itertools.combinations(
            features,
            r
        )

        subsets.extend(combinations)

    return subsets



def generate_combination_candidates(
    X,
    features
):
    """
    Generates all possible candidate combinations
    for the selected features.
    """

    candidate_lists = []

    for feature in features:

        current_value = X.iloc[0][feature]

        candidates = generate_candidates(
            feature,
            current_value
        )

        candidate_lists.append(candidates)

    return itertools.product(*candidate_lists)

def create_combination_counterfactual(
    X,
    features,
    new_values
):
    """
    Creates a counterfactual with multiple feature changes.
    """

    X_new = X.copy()

    for feature, value in zip(features, new_values):

        X_new.loc[:, feature] = value

    return X_new



def search_feature_interaction(
    model,
    X,
    features,
    threshold=ACCEPT_THRESHOLD
):
    """
    Searches one feature combination.

    Stops at the FIRST combination that reaches
    the acceptance threshold.
    """

    combination_candidates = generate_combination_candidates(
        X,
        features
    )

    for new_values in combination_candidates:

        X_new = create_combination_counterfactual(
            X,
            features,
            new_values
        )

        probability = get_accept_probability(
            model,
            X_new
        )

        if probability >= threshold:

            original_values = {
                feature: X.iloc[0][feature]
                for feature in features
            }

            new_values_dict = {
                feature: value
                for feature, value in zip(
                    features,
                    new_values
                )
            }

            return {
                "type": "interaction",
                "features": list(features),
                "original_values": original_values,
                "new_values": new_values_dict,
                "probability": probability
            }

    return None

def search_all_interactions(
    model,
    X,
    top_features,
    threshold=ACCEPT_THRESHOLD
):
    """
    Searches all non-empty combinations of the top features.

    Every interaction has its own stopping condition.
    """

    results = []

    subsets = generate_interaction_subsets(
        top_features
    )

    for subset in subsets:

        result = search_feature_interaction(
            model,
            X,
            subset,
            threshold
        )

        if result is not None:

            results.append(result)

    return results

def remove_redundant_counterfactuals(results, threshold=0.52):

    filtered_results = results.copy()

    individual_results = results.get("individual_results", [])
    interaction_results = results.get("interaction_results", [])

    # --------------------------------------------------
    # 1. Keep valid individual results
    # --------------------------------------------------

    filtered_individual = []

    for result in individual_results:

        if result["probability"] >= threshold:
            filtered_individual.append(result)

    # --------------------------------------------------
    # 2. Remove single-feature entries from interactions
    # --------------------------------------------------

    interaction_results = [
        result
        for result in interaction_results
        if len(result["features"]) > 1
        and result["probability"] >= threshold
    ]

    # --------------------------------------------------
    # 3. Remove redundant interactions
    # --------------------------------------------------

    filtered_interactions = []

    # All already-valid solutions
    existing_results = filtered_individual.copy()

    for current in interaction_results:

        current_changes = set(
            current["new_values"].items()
        )

        is_redundant = False

        for other in existing_results:

            other_changes = set(
                other["new_values"].items()
            )

            # Other solution must contain fewer changes
            if len(other_changes) >= len(current_changes):
                continue

            # Every feature-value change in the smaller
            # solution must be exactly the same
            if other_changes.issubset(current_changes):

                is_redundant = True
                break

        if not is_redundant:
            filtered_interactions.append(current)

    # --------------------------------------------------
    # 4. Also compare interactions against each other
    # --------------------------------------------------

    final_interactions = []
    for current in filtered_interactions:

        current_changes = set(
            current["new_values"].items()
        )

        is_redundant = False

        for other in filtered_interactions:

            if current is other:
                continue

            other_changes = set(
                other["new_values"].items()
            )

            # Smaller interaction
            if len(other_changes) >= len(current_changes):
                continue

            # Same feature-value changes contained inside
            if other_changes.issubset(current_changes):

                is_redundant = True
                break

        if not is_redundant:
            final_interactions.append(current)

    # --------------------------------------------------
    # 5. Put everything back into the original dictionary
    # --------------------------------------------------

    filtered_results["individual_results"] = filtered_individual
    filtered_results["interaction_results"] = final_interactions

    return filtered_results