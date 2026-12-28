from shared_utils.slang_mapper import detect_slang
from shared_utils.context_processor import interpret_context


text = "ngl brooooo I am cooked fr, idk what to do rn"


# ==========================================
# SLANG DETECTION
# ==========================================

detected = detect_slang(text)

print("DETECTED SLANG:")
for item in detected:
    print(f"  {item['term']}  ->  {item['possible_meanings']}")

assert [item["normalized_term"] for item in detected] == ["ngl", "cooked", "fr", "idk", "rn"]


# ==========================================
# CONTEXT INTERPRETATION
# ==========================================

interpretations = {
    item["term"]: item
    for item in interpret_context(text)["slang_interpretations"]
}

print("\nCONTEXT INTERPRETATION:")
for term, item in interpretations.items():
    print(f"  {term}  ->  {item['selected_interpretation']}  ({item['status']})")

assert interpretations["idk"]["status"] == "interpreted"
assert interpretations["idk"]["selected_interpretation"] == "uncertainty or lack of knowledge"

# Nothing in this sentence says whether "cooked" means exhausted or in trouble,
# so the system must leave it ambiguous instead of guessing.
assert interpretations["cooked"]["status"] == "ambiguous"
assert interpretations["cooked"]["selected_interpretation"] is None

print("\nPASS: slang detection and context interpretation work as expected.")
