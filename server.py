import os
import logging
import joblib
import pandas as pd
import requests

from pathlib import Path
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv

# --------------------------------------------------
# 1. APPLICATION CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static"
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATASET_PATH = BASE_DIR / "ppa_dataset.csv"
MODEL_PATH = BASE_DIR / "ppa_models.pkl"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

GEMINI_URL = (
    f"https://generativelanguage.googleapis.com/v1beta/"
    f"models/{GEMINI_MODEL}:generateContent"
)

# --------------------------------------------------
# 2. DATASET AND MODEL VARIABLES
# --------------------------------------------------

REQUIRED_COLUMNS = [
    "Circuit_Name",
    "Category",
    "Gate_Count",
    "Bit_Width",
    "Power_mW",
    "Delay_ns",
    "Area_um2"
]

FEATURES = [
    "Category",
    "Gate_Count",
    "Bit_Width"
]

TARGETS = [
    "Power_mW",
    "Delay_ns",
    "Area_um2"
]

df = None
model_data = None
final_model = None


# --------------------------------------------------
# 3. LOAD DATASET
# --------------------------------------------------

def load_dataset():

    global df

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    data = pd.read_csv(DATASET_PATH)

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing dataset columns: {missing}"
        )

    data["Circuit_Name"] = (
        data["Circuit_Name"].astype(str).str.strip()
    )

    data["Category"] = (
        data["Category"].astype(str).str.strip()
    )

    numeric_columns = [
        "Gate_Count",
        "Bit_Width",
        "Power_mW",
        "Delay_ns",
        "Area_um2"
    ]

    for col in numeric_columns:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    data = data.dropna(
        subset=REQUIRED_COLUMNS
    )

    data = data[
        (data["Gate_Count"] >= 0) &
        (data["Bit_Width"] > 0)
    ]

    if data["Circuit_Name"].duplicated().any():
        raise ValueError(
            "Duplicate Circuit_Name values found in dataset."
        )

    if data.empty:
        raise ValueError("Dataset is empty.")

    df = data.reset_index(drop=True)

    logger.info(
        "Dataset loaded successfully: %s circuits",
        len(df)
    )

    return df


# --------------------------------------------------
# 4. LOAD TRAINED MODEL
# --------------------------------------------------

def load_trained_model():

    global model_data, final_model

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "ppa_models.pkl not found. "
            "Run train_model.py first."
        )

    model_data = joblib.load(MODEL_PATH)

    # New model format:
    # {
    #     "model": trained_pipeline,
    #     "features": [...],
    #     "targets": [...]
    # }

    if isinstance(model_data, dict):

        if "model" not in model_data:
            raise ValueError(
                "The model dictionary does not contain 'model'. "
                "Check train_model.py save_final_model()."
            )

        final_model = model_data["model"]

    else:
        # Supports an older format where the pipeline
        # itself was saved directly.
        final_model = model_data

    if not hasattr(final_model, "predict"):
        raise ValueError(
            "Loaded model does not have a predict() method."
        )

    logger.info("Trained model loaded successfully.")

    return final_model


# --------------------------------------------------
# 5. INITIALIZE APPLICATION DATA
# --------------------------------------------------

try:
    load_dataset()
    load_trained_model()

except Exception as error:
    logger.exception(
        "Application initialization error: %s",
        error
    )


# --------------------------------------------------
# 6. HOME PAGE
# --------------------------------------------------

@app.route("/")
def home():

    return render_template("index.html")


# --------------------------------------------------
# 7. APPLICATION INFORMATION
# --------------------------------------------------

@app.route("/api/info")
def api_info():

    return jsonify({
        "project": "Digital VLSI PPA Estimation",
        "features": FEATURES,
        "targets": TARGETS,
        "dataset_available": df is not None,
        "model_available": final_model is not None
    })


# --------------------------------------------------
# 8. HEALTH CHECK
# --------------------------------------------------

@app.route("/api/health")
def health():

    return jsonify({
        "status": "healthy",
        "dataset_loaded": df is not None,
        "model_loaded": final_model is not None,
        "gemini_configured": bool(GEMINI_API_KEY)
    })


# --------------------------------------------------
# 9. GET CIRCUIT CATEGORIES
# --------------------------------------------------

@app.route("/api/categories")
def get_categories():

    if df is None:
        return jsonify({
            "error": "Dataset is not loaded."
        }), 500

    categories = sorted(
        df["Category"].dropna().unique().tolist()
    )

    return jsonify({
        "categories": categories
    })


# --------------------------------------------------
# 10. GET CIRCUITS BY CATEGORY
# --------------------------------------------------

@app.route("/api/circuits")
def get_circuits():

    if df is None:
        return jsonify({
            "error": "Dataset is not loaded."
        }), 500

    category = request.args.get("category", "").strip()

    if not category:
        return jsonify({
            "error": "Please select a category."
        }), 400

    circuits = df.loc[
        df["Category"] == category,
        "Circuit_Name"
    ].tolist()

    return jsonify({
        "circuits": circuits
    })


# --------------------------------------------------
# 11. PREDICT POWER, DELAY AND AREA
# --------------------------------------------------

@app.route("/api/predict", methods=["POST"])
def predict_ppa():

    try:

        if df is None:
            return jsonify({
                "error": "Dataset is not loaded."
            }), 500

        if final_model is None:
            return jsonify({
                "error": "Trained model is not loaded."
            }), 500

        data = request.get_json(silent=True) or {}

        circuit_name = data.get(
            "circuit_name", ""
        ).strip()

        if not circuit_name:
            return jsonify({
                "error": "Please select a digital circuit."
            }), 400

        selected = df[
            df["Circuit_Name"] == circuit_name
        ]

        if selected.empty:
            return jsonify({
                "error": "Selected circuit not found."
            }), 404

        row = selected.iloc[0]

        # Input features must match train_model.py
        input_data = pd.DataFrame([{
            "Category": row["Category"],
            "Gate_Count": row["Gate_Count"],
            "Bit_Width": row["Bit_Width"]
        }])

        prediction = final_model.predict(input_data)

        prediction = prediction[0]

        if len(prediction) != 3:
            raise ValueError(
                "Model must return exactly 3 outputs: "
                "Power, Delay and Area."
            )

        results = {
            "Power_mW": round(float(prediction[0]), 6),
            "Delay_ns": round(float(prediction[1]), 6),
            "Area_um2": round(float(prediction[2]), 6)
        }

        return jsonify({
            "success": True,
            "circuit_name": circuit_name,
            "category": row["Category"],
            "results": results
        })

    except Exception as error:

        logger.exception("Prediction failed.")

        return jsonify({
            "error": str(error)
        }), 500


# --------------------------------------------------
# 12. GEMINI AI STATUS
# --------------------------------------------------

@app.route("/api/ollama/status")
def ai_status():

    return jsonify({
        "configured": bool(GEMINI_API_KEY),
        "provider": "Gemini AI",
        "model": GEMINI_MODEL
    })


# --------------------------------------------------
# 13. GEMINI AI ASSISTANT
# --------------------------------------------------

@app.route("/api/ask", methods=["POST"])
def ask_ai():

    try:

        if not GEMINI_API_KEY:
            return jsonify({
                "error": "Gemini API key is not configured."
            }), 503

        data = request.get_json(silent=True) or {}

        circuit_name = data.get(
            "circuit_name", "Digital circuit"
        )

        question = data.get(
            "question", ""
        ).strip()

        results = data.get("results", {})

        if not question:
            return jsonify({
                "error": "Please enter your question."
            }), 400

        prompt = f"""
You are a Digital VLSI design expert.

Project: Digital VLSI PPA Estimation.

Selected circuit: {circuit_name}

Predicted Power: {results.get('Power_mW', 'Not available')} mW

Predicted Delay: {results.get('Delay_ns', 'Not available')} ns

Predicted Area: {results.get('Area_um2', 'Not available')} square micrometers.

User question:
{question}

Explain in simple English.

Discuss:
1. What the circuit does.
2. Power consumption.
3. Delay and performance.
4. Area utilization.
5. Possible VLSI optimization techniques.

Important:
These are machine-learning predictions, not guaranteed
physical measurements. Do not invent additional measurement values.
"""

        response = requests.post(
            GEMINI_URL,
            params={"key": GEMINI_API_KEY},
            json={
                "contents": [{
                    "parts": [{
                        "text": prompt
                    }]
                }]
            },
            timeout=40
        )

        response.raise_for_status()

        response_data = response.json()

        answer = (
            response_data["candidates"][0]
            ["content"]["parts"][0]["text"]
        )

        return jsonify({
            "success": True,
            "answer": answer
        })

    except requests.exceptions.RequestException as error:

        logger.exception("Gemini API request failed.")

        return jsonify({
            "error": f"Gemini API error: {str(error)}"
        }), 502

    except Exception as error:

        logger.exception("AI request failed.")

        return jsonify({
            "error": str(error)
        }), 500


# --------------------------------------------------
# 14. RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )