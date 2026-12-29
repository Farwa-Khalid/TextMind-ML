import json

from toxicity_module.toxicity_model import detect_toxicity

text = input("Enter text: ").strip()
if not text:
    raise SystemExit("Please enter some text.")

result = detect_toxicity(text)

print("\n--- Toxicity scores ---")
for prediction in result["predictions"]:
    print(f"  {prediction['label']}: {prediction['score']:.1%}")

print("\n--- Sarcasm signal ---")
print("  Sarcastic:", result["is_sarcastic"])
print(f"  Score:     {result['sarcasm_score']:.1%}")

print("\n--- Full output (JSON) ---")
print(json.dumps(result, indent=2, ensure_ascii=False))
