from flask import Flask, jsonify, request
from flask import Flask, jsonify, request, url_for

from .visualization import generate_shap_visualization
from flask_cors import CORS

from .config import MODEL_FEATURE_ORDER
from .encoding import encode_payload, encoding_options
from .explainability import build_explanations
from .model_inference import run_model_and_recommender
from .recommendations import generate_short_term_goals

app = Flask(__name__)
CORS(app)


@app.get("/api/health")
def health():
    return jsonify({
        "success": True,
        "message": "Credit Risk API is running."
    })


@app.get("/api/options")
def options():
    return jsonify({
        "success": True,
        "options": encoding_options(),
        "model_feature_order": MODEL_FEATURE_ORDER,
    })


@app.post("/api/predict")
def predict():
    try:
        payload = request.get_json(silent=True)

        if not isinstance(payload, dict):
            return jsonify({
                "success": False,
                "error": "Request body must be JSON."
            }), 400

        encoded = encode_payload(payload)

        # Run model inference
        result = run_model_and_recommender(encoded)

        # Get probability of acceptance
        probability = result["current_probability"]

        # Decision-making
        if probability < 0.41:
            decision = "Rejected"

            # Generate explanations only for rejected records
            explanations = build_explanations(result)

            recommendations = generate_short_term_goals(result)

        elif probability <= 0.52:
            decision = "Manual Review"
            explanations = None
            recommendations = None

        else:
            decision = "Accepted"
            explanations = None
            recommendations = None
                # Generate SHAP visualization for applicants below acceptance threshold
        shap_plot_url = None

        if probability < 0.52:
            filename = generate_shap_visualization(
                encoded,
                app.static_folder + "/shap_plots"
            )

            shap_plot_url = url_for(
                "static",
                filename=f"shap_plots/{filename}"
            )

        return jsonify({
            "success": True,
            "decision": decision,
            "probability": probability,
            "explanations": explanations,
            "recommendations": recommendations,
            "shap_plot_url":  shap_plot_url      # Generate SHAP visualization for applicants below acceptance threshold
  

     
        })

    except NotImplementedError as exc:
        return jsonify({
            "success": False,
            "error": str(exc),
            "setup_required": True,
        }), 501

    except ValueError as exc:
        return jsonify({
            "success": False,
            "error": str(exc),
        }), 400

    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({
            "success": False,
            "error": f"Prediction failed: {exc}",
        }), 500



if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
