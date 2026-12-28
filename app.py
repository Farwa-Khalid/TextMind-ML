
from flask import Flask, render_template, request

from shared_utils.preprocessing import preprocess_text

from emotion_module.emotion_model import detect_emotions
from toxicity_module.toxicity_model import detect_toxicity
from sentiment_module.sentiment_model import detect_sentiment
from neuroticism_module.neuroticism_model import predict_neuroticism

app = Flask(__name__)

# ============================================================
# MAIN TEXT ANALYSIS PAGE
# ============================================================

@app.route("/", methods=["GET", "POST"])
def home():

    result = None

    if request.method == "POST":

        text = request.form["text"]

        processed_text = preprocess_text(text)

        result = {
            "emotion": detect_emotions(processed_text),
            "toxicity": detect_toxicity(processed_text),
            "sentiment": detect_sentiment(processed_text),
            "neuroticism": predict_neuroticism(processed_text)
        }

    return render_template(
        "index.html",
        result=result
    )


# ============================================================
# RUN FLASK
# ============================================================

if __name__ == "__main__":
    app.run(debug=True)

