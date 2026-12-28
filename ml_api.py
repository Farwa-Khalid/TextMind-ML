"""
JSON API wrapper for the ML modules.
Runs on port 5000. Called by the main FastAPI backend.
"""
from flask import Flask, request, jsonify

from shared_utils.preprocessing import preprocess_text
from neuroticism_module.neuroticism_model import predict_neuroticism


app = Flask(__name__)


# ================= TEXT ANALYSIS =================

@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()

    if not text:
        return jsonify({"error": "Missing 'text' field"}), 400

    return jsonify({"neuroticism": predict_neuroticism(text)})


# ================= HEALTH =================

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "ml-api"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)