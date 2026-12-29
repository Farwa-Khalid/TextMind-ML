import json

from emotion_module.emotion_model import detect_emotions

text = input("Enter text: ").strip()
if not text:
    raise SystemExit("Please enter some text.")

# detect_emotions() interprets slang and emojis itself, then classifies
result = detect_emotions(text)
metadata = result["enrichment_metadata"]

print("\n--- Slang ---")
for item in metadata["slang_interpretations"]:
    meaning = item["selected_interpretation"] or "ambiguous, nothing added"
    print(f"  {item['term']}: {meaning}")
if not metadata["slang_interpretations"]:
    print("  none")

print("\n--- Emojis ---")
for item in metadata["emoji_interpretations"]:
    meaning = item["selected_interpretation"] or "ambiguous, nothing added"
    print(f"  {item['emoji']}: {meaning}")
if not metadata["emoji_interpretations"]:
    print("  none")

print("\n--- Text sent to the model ---")
print(" ", result["enriched_text"])
print("  Context added:", result["context_phrases"] or "none")

print("\n--- Top emotions ---")
for prediction in result["predictions"]:
    print(f"  {prediction['label']}: {prediction['score']:.1%}")

print("\n--- Full output (JSON) ---")
print(json.dumps(result, indent=2, ensure_ascii=False))
