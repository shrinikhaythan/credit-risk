# Credit Risk Recommendation System — Web App

A simple Flask + HTML/CSS/JavaScript application for the German Credit Risk project.

## Architecture

Browser
  -> POST /api/predict
  -> Flask backend
  -> text-to-integer encoding
  -> `backend/model_inference.py`
  -> your LightGBM inference + recommendation logic
  -> taxonomy-based explanations + action plans
  -> JSON
  -> frontend renders text/cards

## Project structure

```text
credit-risk-recommendation-app/
├── backend/
│   ├── app.py
│   ├── config.py
│   ├── encoding.py
│   ├── model_inference.py       # PLUG YOUR MODEL/RECOMMENDER LOGIC HERE
│   ├── recommendations.py       # Converts model output to action plans
│   ├── explainability.py        # Taxonomy-based explanations
│   ├── requirements.txt
│   └── __init__.py
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── models/
│   └── lgbm_model.pkl           # Put your downloaded model here
└── README.md
```

## Important: `class` is normally the target

Your dataframe listing contains:

```text
...
foreign_worker
class
```

`class` is normally the target (`bad=0`, `good=1`) and should NOT be entered by the applicant.

This scaffold therefore has `class` excluded from the default prediction feature vector.

If your trained LightGBM model genuinely expects `class` as an input feature, change `INCLUDE_CLASS_IN_MODEL_INPUT = True` in `backend/config.py` and add the field in the frontend.

The final feature order must exactly match the order expected by the trained model.

## 1. Put the model in the project

Copy your downloaded file to:

```text
models/lgbm_model.pkl
```

If the filename is different, update `MODEL_PATH` in `backend/config.py`.

## 2. Install dependencies

```bash
cd credit-risk-recommendation-app
python -m venv .venv
source .venv/bin/activate       # macOS/Linux
# .venv\Scripts\activate        # Windows

pip install -r backend/requirements.txt
```

## 3. Plug in your inference code

Open:

```text
backend/model_inference.py
```

The function:

```python
run_model_and_recommender(features)
```

is the ONLY main place where your existing LightGBM inference + recommendation code needs to be plugged in.

It receives an encoded dictionary such as:

```python
{
    "checking_status": 3,
    "duration": 12.0,
    "credit_history": 2,
    ...
}
```

It must return your existing result dictionary.

Example:

```python
def run_model_and_recommender(features):
    # YOUR EXISTING CODE
    result = your_existing_function(features)
    return result
```

You do not need to expose probabilities to the frontend.
to run, first enalble the .venv from root , then go to backend install req , some matplotlib error may come ,so install tht separately  then :  

## 4. Start the server
to start the backend : port is 5000

From the project root:

```bash
python3 -m backend.app         
```
to start the frontend : 

From the project root in another terminal :

```bash
python3 -m http.server 5500 --directory frontend       
```


Open:

```text
http://127.0.0.1:5500
```

## API

### POST `/api/predict`

The frontend sends categorical values as text and numeric values as numbers.

The backend encodes the categorical values before calling your model.

The backend response contains:

- `success`
- `explanations`
- `recommendations`
- `interaction_actions`

Probabilities are intentionally not returned to the frontend.

## Notes

- The categorical encoding maps are copied from the project specification.
- Unknown categorical values are rejected with a clear validation error.
- The backend validates all required fields.
- NumPy scalar values are converted to JSON-safe Python values.
- The taxonomy is used independently from the recommendation engine.
