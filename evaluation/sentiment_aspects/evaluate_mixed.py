"""
Evaluate mixed-sentiment detection on SemEval-2014 Task 4.

Gold label: a sentence is MIXED when its aspect terms include both a positive
and a negative one, or any aspect marked 'conflict' (SemEval's label for one
aspect with both opinions, e.g. "the seminar was disappointing but helpful").
Sentences without aspect terms have no gold label and are skipped.

Detectors compared
  1. base_model    : the sentiment model alone gives one label, so it is never mixed
  2. contrast_word : mixed if the sentence contains but/however/yet/although/though/while/whereas
  3. opinion_words : opinion words, each scored on its own by the same model, disagree
                     (shown to explain the design: alone, this raises many false alarms)
  4. ours          : the parts of explain_sentiment() that need no SHAP: the two sides
                     of a contrast word disagree, or there is a contrast word and the
                     opinion words disagree

Splits (same boundary as evaluate_aspects.py):
  --split dev      sentences up to the 100th mixed sentence (used for development)
  --split heldout  the remaining sentences (not looked at during development)
  --split all      every sentence (use for the laptop domain)

Run from the project root:
  python -m evaluation.sentiment_aspects.evaluate_mixed \
      --data evaluation/sentiment_aspects/data/Restaurants_Train_v2.xml --split heldout

  --shap_cache adds a check on the mixed sentences whose SHAP values are cached:
  how many the earlier aspect-only rule caught vs the full explain_sentiment().
"""
import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from sentiment_module.sentiment_model import (
    CONTRAST_AFTER,
    CONTRAST_BEFORE,
    _build_explanation,
    _get_nlp,
    _mixed_signals,
    _opinion_units,
)

EVAL_DIR = Path(__file__).resolve().parent
DEV_MIXED = 100  # the aspect evaluation develops on the first 100 mixed sentences


def load_sentences(path):
    rows = []
    for s in ET.parse(path).getroot().iter("sentence"):
        polarities = {t.get("polarity") for t in s.iter("aspectTerm")}
        if not polarities:
            continue
        mixed = {"positive", "negative"} <= polarities or "conflict" in polarities
        rows.append({"text": s.find("text").text, "gold": mixed, "polarities": sorted(polarities)})
    return rows


def split_rows(rows, split):
    if split == "all":
        return rows
    seen, boundary = 0, len(rows)
    for i, r in enumerate(rows):
        # the aspect evaluation counts sentences with both positive and negative aspects
        if {"positive", "negative"} <= set(r["polarities"]):
            seen += 1
            if seen == DEV_MIXED:
                boundary = i + 1
                break
    return rows[:boundary] if split == "dev" else rows[boundary:]


def scores(gold, pred):
    tp = sum(g and p for g, p in zip(gold, pred))
    fp = sum(p and not g for g, p in zip(gold, pred))
    fn = sum(g and not p for g, p in zip(gold, pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = sum(g == p for g, p in zip(gold, pred)) / len(gold)
    return {"precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "accuracy": round(accuracy, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="SemEval-2014 XML file")
    ap.add_argument("--split", choices=["dev", "heldout", "all"], default="all")
    ap.add_argument("--out", default=None)
    ap.add_argument("--shap_cache", default=None, help="optional: shap_cache.json")
    args = ap.parse_args()

    nlp = _get_nlp()
    rows = split_rows(load_sentences(args.data), args.split)
    contrast = CONTRAST_AFTER | CONTRAST_BEFORE

    methods = ["base_model", "contrast_word", "opinion_words", "ours"]
    preds = {m: [] for m in methods}
    details = []
    for n, row in enumerate(rows, 1):
        doc = nlp(row["text"])
        units = _opinion_units(doc)
        signs = {u["sign"] for u in units}
        _, clause_mixed, units_mixed = _mixed_signals(doc, units)
        p = {
            "base_model": False,
            "contrast_word": any(t.lower_ in contrast for t in doc),
            "opinion_words": len(signs) > 1,
            "ours": clause_mixed or units_mixed,
        }
        for m in methods:
            preds[m].append(p[m])
        details.append({**row, **p, "opinions": [(u["phrase"], u["polarity"]) for u in units]})
        if n % 250 == 0:
            print(f"processed {n}/{len(rows)} sentences")

    gold = [r["gold"] for r in rows]
    print(f"\n{args.split}: {len(rows)} sentences, {sum(gold)} mixed ({sum(gold) / len(gold):.1%})")
    print(f"{'detector':<16}{'precision':>10}{'recall':>8}{'F1':>8}{'accuracy':>10}")
    results = {"sentences": len(rows), "mixed": sum(gold), "detectors": {}}
    for m in methods:
        r = scores(gold, preds[m])
        results["detectors"][m] = r
        print(f"{m:<16}{r['precision']:>10.3f}{r['recall']:>8.3f}{r['f1']:>8.3f}{r['accuracy']:>10.3f}")

    if args.shap_cache:
        cache = json.load(open(args.shap_cache, encoding="utf-8"))
        cached = [r for r in rows if r["gold"] and r["text"] in cache]
        old = new = 0
        for r in cached:
            doc = nlp(r["text"])
            e = _build_explanation(r["text"], doc, cache[r["text"]], 0.0)
            shap_side = {"positive" if a["score"] > 0.03 else "negative"
                         for a in e["aspects"] if abs(a["score"]) > 0.03}
            old += len(shap_side) > 1
            new += e["is_mixed"]
        if cached:
            results["shap_check"] = {"mixed_sentences": len(cached),
                                     "aspect_rule_only": old, "full_explain_sentiment": new}
            print(f"\nMixed sentences with cached SHAP: {len(cached)}")
            print(f"  caught by the aspect-only rule (before):   {old} ({old / len(cached):.1%})")
            print(f"  caught by full explain_sentiment (after):  {new} ({new / len(cached):.1%})")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"results": results, "details": details}, f, indent=2)
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
