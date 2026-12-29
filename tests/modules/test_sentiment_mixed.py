from sentiment_module.sentiment_model import explain_sentiment, quick_mixed


# ==========================================
# MIXED SENTENCES
# ==========================================

mixed_cases = [
    # one aspect with two opposite opinions (the case reported in evaluation)
    ("The seminar was disappointing but helpful.", "POSITIVE"),
    ("the seminar was disappointing but helpful", "POSITIVE"),
    # no noun to attach the opinions to
    ("It was disappointing but helpful.", "POSITIVE"),
    # two aspects with opposite opinions
    ("The food was great but the service was slow.", "NEGATIVE"),
]

for text, leaning in mixed_cases:
    result = explain_sentiment(text)
    print(f"\n{text}")
    print("  sentence_label:", result["sentence_label"])
    print("  opinions:", [(o["phrase"], o["polarity"]) for o in result["opinions"]])
    print("  summary:", result["summary"])

    assert result["is_mixed"], text
    assert result["sentence_label"] == "MIXED", text
    assert result["overall_label"] == leaning, text
    polarities = {o["polarity"] for o in result["opinions"]}
    assert polarities == {"positive", "negative"}, text
    assert "All opinion words agree" not in result["summary"], text
    # the fast check used by the main result card agrees
    assert quick_mixed(text)["sentence_label"] == "MIXED", text


# the seminar itself is a mixed aspect, with both words as its evidence
seminar = explain_sentiment("The seminar was disappointing but helpful.")["aspects"]
assert [a["aspect"] for a in seminar] == ["seminar"]
assert seminar[0]["polarity"] == "mixed"
assert [o["word"] for o in seminar[0]["opinions"]] == ["disappointing", "helpful"]


# ==========================================
# SENTENCES THAT ARE NOT MIXED
# ==========================================

not_mixed_cases = [
    ("The seminar was disappointing.", "NEGATIVE"),
    ("The seminar was not helpful.", "NEGATIVE"),
    ("The staff was friendly and the food was great.", "POSITIVE"),
]

for text, label in not_mixed_cases:
    result = explain_sentiment(text)
    print(f"\n{text}")
    print("  sentence_label:", result["sentence_label"])
    print("  summary:", result["summary"])

    assert not result["is_mixed"], text
    assert result["sentence_label"] == label, text
    assert quick_mixed(text)["sentence_label"] == label, text


print("\nPASS: mixed sentiment is detected and explained as expected.")
