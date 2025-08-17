import os
import json
import joblib
import pandas as pd
from flask import Flask, request, jsonify
from google.cloud import storage

# ====== Config ======
# Expected feature names & order (must match what you trained on)
EXPECTED_FEATURES = [
    "pickup_hour", "pickup_dow", "pickup_month", "PULocationID",
    "DOLocationID", "passenger_count", "trip_distance", "fare_amount",
    "extras", "mta_tax", "tolls_amount", "payment_type", "ratecodeid"
]

MODEL_LOCAL_PATH = "/model/model.joblib"      # Where we store the model in the container
MODEL_GCS_URI_ENV = "MODEL_GCS_URI"           # e.g. gs://<bucket>/path/to/model.joblib

app = Flask(__name__)
_model = None
_model_load_error = None


def _download_from_gcs(gcs_uri: str, local_path: str):
    if not gcs_uri.startswith("gs://"):
        raise ValueError(f"MODEL_GCS_URI must start with gs://, got: {gcs_uri}")
    bucket_name, blob_path = gcs_uri[5:].split("/", 1)
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(blob_path)
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    blob.download_to_filename(local_path)


def _load_model():
    global _model, _model_load_error
    try:
        # Option A: already baked or previously downloaded
        if os.path.exists(MODEL_LOCAL_PATH):
            _model = joblib.load(MODEL_LOCAL_PATH)
            return

        # Option B: download from GCS on startup
        gcs_uri = os.environ.get(MODEL_GCS_URI_ENV)
        if not gcs_uri:
            raise RuntimeError(
                f"No model found at {MODEL_LOCAL_PATH} and no {MODEL_GCS_URI_ENV} env var provided."
            )
        _download_from_gcs(gcs_uri, MODEL_LOCAL_PATH)
        _model = joblib.load(MODEL_LOCAL_PATH)
    except Exception as e:
        _model_load_error = str(e)
        _model = None


def _coerce_dataframe(instances):
    """Validate & coerce incoming instances to the exact feature frame expected by the model."""
    if isinstance(instances, dict):
        # If user sent {"instances": {...}} instead of [{"..."}]
        instances = [instances]
    df = pd.DataFrame(instances)

    # Ensure all expected columns exist
    for col in EXPECTED_FEATURES:
        if col not in df.columns:
            df[col] = 0  # default fill if missing

    # Drop any extra columns the model wasn’t trained on (to avoid mismatch)
    df = df[EXPECTED_FEATURES].copy()

    # Basic type coercion (all numeric)
    for col in EXPECTED_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.fillna(0)

    return df


@app.route("/health", methods=["GET"])
def health():
    if _model is None:
        return jsonify({"status": "unhealthy", "error": _model_load_error}), 503
    return jsonify({"status": "ok"}), 200


@app.route("/predict", methods=["POST"])
def predict():
    if _model is None:
        return jsonify({"error": f"Model not loaded: {_model_load_error}"}), 503

    try:
        payload = request.get_json(force=True, silent=False)
        if "instances" in payload:
            instances = payload["instances"]
        else:
            # Accept raw list/object too
            instances = payload

        df = _coerce_dataframe(instances)
        preds = _model.predict(df)
        return jsonify({"predictions": preds.tolist()})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    # Local run: download/load model at startup
    _load_model()
    port = int(os.environ.get("PORT", "8080"))
    app.run(host="0.0.0.0", port=port)
