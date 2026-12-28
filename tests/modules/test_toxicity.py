from toxicity_module.toxicity_model import detect_toxicity
from shared_utils.preprocessing import preprocess_text

text = input("Enter text: ")
processed_text = preprocess_text(text)

print(processed_text)
results = detect_toxicity(processed_text)

print(results)