import json

from sentiment_module.sentiment_model import detect_sentiment
from sentiment_module.sentiment_model import explain_sentiment

text = input("Enter text: ").strip()
if not text:
    raise SystemExit("Please enter some text.")

print("\n--- Prediction (base model) ---")
prediction = detect_sentiment(text)["predictions"][0]
print(f"{prediction['label']} ({prediction['score']:.1%})")

print("\n--- Explanation ---")
result = explain_sentiment(text)
print("Sentence label:", result["sentence_label"])
print("Summary:       ", result["summary"])

print("\nAspects:")
for aspect in result["aspects"]:
    words = ", ".join(f"{o['word']} ({o['polarity']})" for o in aspect["opinions"])
    print(f"  {aspect['aspect']}: {aspect['polarity']}" + (f"  [{words}]" if words else ""))
if not result["aspects"]:
    print("  none")

print("\nOpinion words:")
for opinion in result["opinions"]:
    print(f"  {opinion['phrase']}: {opinion['polarity']} (SHAP {opinion['shap']:+.2f})")
if not result["opinions"]:
    print("  none")

if result["contrast"]:
    print(f"\nContrast word '{result['contrast']['word']}':")
    for clause in result["contrast"]["clauses"]:
        print(f"  '{clause['text']}': {clause['polarity']}")

print("\n--- Full output (JSON) ---")
print(json.dumps(result, indent=2, ensure_ascii=False))
