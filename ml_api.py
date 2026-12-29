"""
JSON API wrapper for the ML modules.
Runs on port 5000. Called by the main FastAPI backend.
"""

from flask import Flask, request, jsonify

from emotion_module.emotion_model import detect_emotions
from sentiment_module.sentiment_model import detect_sentiment, explain_sentiment, quick_mixed
from toxicity_module.toxicity_model import detect_toxicity
from neuroticism_module.neuroticism_model import predict_neuroticism
from explainability import explain as explain_prediction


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

# ================= EMOTION =================
@app.route("/api/analyze/emotion", methods=["POST"])
def api_analyze_emotion():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Missing 'text' field"}), 400
    try:
        result = detect_emotions(text)
        return jsonify({"emotion": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ================= SENTIMENT =================
@app.route("/api/analyze/sentiment", methods=["POST"])
def api_analyze_sentiment():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Missing 'text' field"}), 400
    try:
        result = detect_sentiment(text)
        # Add the fast mixed check (no SHAP). If it fails, still return the plain label.
        try:
            result.update(quick_mixed(text, result["predictions"][0]["label"]))
        except Exception as e:
            print(f"quick_mixed failed: {e}")
        return jsonify({"sentiment": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/explain/sentiment", methods=["POST"])
def api_explain_sentiment():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Missing 'text' field"}), 400
    try:
        result = explain_sentiment(text) 
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ================= TOXICITY =================
@app.route("/api/analyze/toxicity", methods=["POST"])
def api_analyze_toxicity():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Missing 'text' field"}), 400
    try:
        result = detect_toxicity(text)
        return jsonify({"toxicity": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ================= EXPLAINABILITY ENDPOINT =================
@app.route("/api/explain/<module>", methods=["POST"])
def api_explain(module):
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    
    if not text:
        return jsonify({"error": "Missing 'text' field"}), 400
    
    if module not in ("sentiment", "toxicity", "emotion"):
        return jsonify({"error": f"Explainability not supported for module: {module}"}), 400
        
    try:
        result = explain_prediction(module, text)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)