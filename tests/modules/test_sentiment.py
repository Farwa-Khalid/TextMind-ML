import json

from sentiment_module.sentiment_model import detect_sentiment
from sentiment_module.sentiment_model import explain_sentiment
from shared_utils.preprocessing import preprocess_text

text = input("Enter text: ")

processed_text = preprocess_text(text)

print("Original:", text)
print("Processed:", processed_text)

print("\n--- Prediction ---")
print(detect_sentiment(processed_text))

print("\n--- Explanation ---")
result = explain_sentiment(processed_text)
print(json.dumps(result, indent=2))
print("\n", result["summary"])