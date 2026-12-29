from shared_utils.emoji_mapper import detect_emojis
from shared_utils.compact_enrichment import generate_compact_enriched_text


text = "I have three assignments tomorrow 😭💀💀"


# ==========================================
# EMOJI DETECTION
# ==========================================

detected = detect_emojis(text)

print("DETECTED EMOJIS:")
for item in detected:
    print(f"  {item['emoji']}  {item['standard_meaning']}  ->  {item['genz_interpretations']}")

assert [item["emoji"] for item in detected] == ["😭", "💀", "💀"]
assert all(item["genz_interpretations"] for item in detected), \
    "Every emoji here has custom Gen Z meanings"


# ==========================================
# EMOJI ANALYSIS (context phrases)
# ==========================================

result = generate_compact_enriched_text(text)

print("\nEMOJI COUNTS:")
print(" ", result["metadata"]["emoji_counts"])

print("\nCONTEXT PHRASES:")
print(" ", result["context_phrases"])

assert result["metadata"]["emoji_counts"]["💀"] == 2
assert "repeated emoji emphasis" in result["context_phrases"], \
    "Repeated 💀 should add the repeated emoji cue"
assert "academic stress" in result["context_phrases"], \
    "'assignments' should add the academic stress cue"

print("\nPASS: emoji detection and emoji analysis work as expected.")
