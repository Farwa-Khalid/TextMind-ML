from transformers import pipeline

import shap
import spacy

from collections import Counter
from pathlib import Path

classifier = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

def detect_sentiment(text):

    result = classifier(text)[0]

    return {
        "module": "sentiment",

        "predictions": [
            {
                "label": result["label"],
                "score": round(result["score"], 4)
            }
        ]
    }


_nlp = None
_explainer = None

# Words that look like aspects but carry no useful meaning
STOP_ASPECTS = {"thing", "lot", "bit", "way", "kind", "sort"}
MODIFIER_DEPS = {"advmod", "neg", "amod"}
# A conjunct with one of these children is its own clause, not a shared opinion
CLAUSE_DEPS = {"nsubj", "nsubjpass", "dobj", "obj", "expl"}


# ---------- loaders (run once, reused afterwards) ----------

def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


def _get_explainer():
    """SHAP needs scores for ALL classes, so build a second pipeline that
    reuses your already-loaded model (no extra memory)."""
    global _explainer
    if _explainer is None:
        shap_pipe = pipeline(
            "sentiment-analysis",
            model=classifier.model,
            tokenizer=classifier.tokenizer,
            top_k=None,
        )
        _explainer = shap.Explainer(shap_pipe)
    return _explainer


# ---------- Step 1: SHAP values aligned to spaCy words ----------

def _word_attributions(text, doc):
    """Return one SHAP score per spaCy token (toward POSITIVE class).
    Positive = pushes toward POSITIVE, negative = pushes toward NEGATIVE."""
    sv = _get_explainer()([text], max_evals=200, batch_size=32)
    pos_idx = list(sv.output_names).index("POSITIVE")
    values = sv.values[0][:, pos_idx]
    segments = sv.data[0]

    # char position -> spaCy token index
    char2tok = {}
    for tok in doc:
        for c in range(tok.idx, tok.idx + len(tok)):
            char2tok[c] = tok.i

    scores = [0.0] * len(doc)
    lowered = text.lower()
    cursor = 0
    for seg, val in zip(segments, values):
        piece = seg.strip().lower()
        if not piece:
            continue
        start = lowered.find(piece, cursor)
        if start == -1:
            continue
        end = start + len(piece)
        cursor = end
        hit = sorted({char2tok[c] for c in range(start, end) if c in char2tok})
        for i in hit:  # split value if a SHAP piece spans several spaCy tokens
            scores[i] += float(val) / len(hit)

    return scores, float(sv.base_values[0][pos_idx])


# ---------- Step 2 & 3: aspects and their opinion words ----------

def _with_modifiers(tok):
    """'slow' -> ['slow', 'terribly']"""
    return [tok] + [c for c in tok.children if c.dep_ in MODIFIER_DEPS]


def _with_conjuncts(tok):
    """'disappointing but helpful' -> [disappointing, helpful].

    Follows words joined by and/but/or, but stops at a conjunct that has its
    own subject or object, because that is a separate clause about something
    else ('I loved the food but hated the service'). Also stops at a different
    kind of word (adjective -> noun), which is usually a parsing mistake
    ('staff is unappreciative but its the best pie')."""
    found = [tok]
    for child in tok.children:
        if (
            child.dep_ == "conj"
            and (child.pos_ == tok.pos_ or child.pos_ in {"ADJ", "ADV"} and tok.pos_ in {"ADJ", "ADV"})
            and not any(c.dep_ in CLAUSE_DEPS for c in child.children)
        ):
            found += _with_conjuncts(child)
    return found


def _expand(tok):
    """An opinion word, the words joined to it, and their modifiers."""
    found = []
    for t in _with_conjuncts(tok):
        found += _with_modifiers(t)
    return found


def _opinion_tokens(noun):
    found = []

    # "great food", "very slow service", "great and cheap food"
    for child in noun.children:
        if child.dep_ == "amod":
            found += _expand(child)

    # "service was terribly slow", "food and service were great",
    # "the seminar was disappointing but helpful"
    subj = noun
    while subj.dep_ == "conj" and subj.head.pos_ in {"NOUN", "PROPN"}:
        subj = subj.head
    if subj.dep_ in {"nsubj", "nsubjpass"}:
        head = subj.head
        if head.pos_ in {"ADJ", "VERB"}:
            found += _with_modifiers(head)
        for child in head.children:
            if child.dep_ in {"acomp", "attr", "oprd", "neg", "advmod"}:
                found += _expand(child)
    # "we enjoyed the food", "disappointed by the poor service"
    if noun.dep_ in {"dobj", "obj"} and noun.head.pos_ in {"ADJ", "VERB"}:
        found += _with_modifiers(noun.head)

    # "efficient with their service", "happy with the food"
    if noun.dep_ == "pobj" and noun.head.dep_ == "prep":
        gov = noun.head.head
        if gov.pos_ in {"ADJ", "VERB"}:
            found += _with_modifiers(gov)
    return found


def _polarity(score, thr):
    if score > thr:
        return "positive"
    if score < -thr:
        return "negative"
    return "neutral"


# ---------- Opinion words: mixed-sentiment detection ----------
#
# The model gives one label per text, and in context it can absorb one side of
# a mixed opinion ("disappointing but helpful" -> POSITIVE, with "disappointing"
# getting almost no SHAP weight). So each opinion word is also scored ON ITS
# OWN by the same model. If those scores disagree, the text is mixed.

LEXICON_DIR = Path(__file__).resolve().parent / "lexicons"
OPINION_POS = {"ADJ", "VERB", "ADV", "NOUN"}
# Lexicon words that are usually not opinions in reviews ("I'd like", "sure")
NOT_OPINION = {"like", "please", "sure", "ok", "okay", "right", "pretty", "well", "free"}
NEGATORS = {"not", "n't", "never", "no", "hardly", "nothing", "without"}
# In "A but B" the part after the word usually carries more weight;
# in "although A, B" the other part does.
CONTRAST_AFTER = {"but", "however", "yet"}
CONTRAST_BEFORE = {"although", "though", "while", "whereas"}

_lexicon = None
_unit_cache = {}


def _get_lexicon():
    """Hu & Liu opinion lexicon + VADER lexicon + a few extra review words.
    Only decides WHETHER a word is an opinion word, not its polarity."""
    global _lexicon
    if _lexicon is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        words = set(SentimentIntensityAnalyzer().lexicon)
        for name in ("hu_liu_positive.txt", "hu_liu_negative.txt", "extra_opinion_words.txt"):
            with open(LEXICON_DIR / name, encoding="utf-8", errors="ignore") as f:
                words |= {
                    line.strip().lower()
                    for line in f
                    if line.strip() and not line.startswith(";")
                }
        _lexicon = words - NOT_OPINION
    return _lexicon


def _negation(tok):
    """The token negating an opinion word, or None.
    'not helpful', 'wasn't helpful', 'never fresh', 'no complaints'."""
    for c in tok.children:
        if c.dep_ == "neg" or (c.dep_ == "det" and c.lower_ == "no"):
            return c
    # "was not helpful": the 'not' hangs on 'was', not on 'helpful'
    if tok.dep_ in {"acomp", "attr", "xcomp", "oprd"}:
        for c in tok.head.children:
            if c.dep_ == "neg":
                return c
    # "wasn't clean or friendly": 'friendly' shares the negation,
    # but in "not slow but helpful" 'helpful' does not
    if tok.dep_ == "conj":
        joiners = {c.lower_ for c in tok.head.children if c.dep_ == "cc"}
        if not joiners & (CONTRAST_AFTER | {"although", "though"}):
            return _negation(tok.head)
    return None


def _score_phrases(phrases):
    """Polarity of each phrase on its own, with the same model. Cached."""
    todo = [p for p in dict.fromkeys(phrases) if p not in _unit_cache]
    if todo:
        for phrase, result in zip(todo, classifier(todo)):
            sign = 1 if result["label"] == "POSITIVE" else -1
            _unit_cache[phrase] = (result["label"].lower(), round(result["score"], 4), sign)
    return [_unit_cache[p] for p in phrases]


def _opinion_units(doc):
    """Every opinion word in the text, with its own polarity."""
    lexicon = _get_lexicon()
    found = []
    for tok in doc:
        if tok.pos_ not in OPINION_POS:
            continue
        if tok.lower_ not in lexicon and tok.lemma_.lower() not in lexicon:
            continue
        if tok.lower_ in NEGATORS:
            continue
        # intensifiers like 'pretty bad', 'really good' belong to the next word
        if tok.dep_ == "advmod" and tok.head.pos_ in {"ADJ", "ADV"}:
            continue
        # polite 'would like'
        if tok.lemma_.lower() == "like" and any(c.lower_ in {"would", "'d"} for c in tok.children):
            continue
        negator = _negation(tok)
        neg_word = None if negator is None else ("not" if negator.lower_ == "n't" else negator.lower_)
        found.append({
            "index": tok.i,
            "neg_index": None if negator is None else negator.i,
            "word": tok.text,
            "phrase": f"{neg_word} {tok.lower_}" if neg_word else tok.lower_,
        })

    for unit, (label, confidence, sign) in zip(found, _score_phrases([u["phrase"] for u in found])):
        unit.update({"polarity": label, "confidence": confidence, "sign": sign})
    return found


def _contrast(doc):
    """Split the text at its first contrast word.

    'A but B'         -> conceded part A, weighted part B
    'although A, B'   -> conceded part A, weighted part B
    Returns None if there is no usable contrast word."""
    for tok in doc:
        word = tok.lower_
        if word in CONTRAST_AFTER and 0 < tok.i < len(doc) - 1:
            conceded = set(range(tok.i))
        elif word in CONTRAST_BEFORE and tok.dep_ == "mark":
            conceded = {t.i for t in tok.head.subtree} - {tok.i}
        else:
            continue
        weighted = {t.i for t in doc if t.i not in conceded and t.i != tok.i}
        # rebuild each part with its original spacing: "helpful." not "helpful ."
        parts = [
            "".join(doc[i].text_with_ws for i in sorted(idx)).strip(" ,;")
            for idx in (conceded, weighted)
        ]
        if all(p.strip(" ,.;!?") for p in parts):
            return {"word": word, "conceded": conceded, "weighted": weighted,
                    "texts": parts, "after": word in CONTRAST_AFTER}
    return None


def _mixed_signals(doc, units):
    """The parts of the mixed decision that do not need SHAP.

    Opinion words scored on their own are good evidence but too noisy to decide
    'mixed' alone (on SemEval development data they raised many false alarms),
    so a contrast word must confirm them."""
    contrast = _contrast(doc)
    clause_mixed = units_mixed = False
    if contrast:
        (la, ca, _), (lb, cb, _) = _score_phrases(contrast["texts"])
        contrast["clauses"] = [
            {"text": contrast["texts"][0], "polarity": la, "confidence": ca},
            {"text": contrast["texts"][1], "polarity": lb, "confidence": cb},
        ]
        clause_mixed = la != lb
        units_mixed = len({u["sign"] for u in units}) > 1
    return contrast, clause_mixed, units_mixed


def quick_mixed(text, label=None):
    """Fast mixed-sentiment check for the main result card (no SHAP).

    This is the 'ours' detector evaluated in evaluation/sentiment_aspects/evaluate_mixed.py.
    explain_sentiment() can find a few more mixed sentences because it also uses
    SHAP aspect polarity, so the two can disagree on rare cases."""
    doc = _get_nlp()(text)
    units = _opinion_units(doc)
    contrast, clause_mixed, units_mixed = _mixed_signals(doc, units)
    is_mixed = clause_mixed or units_mixed
    if label is None:
        label = detect_sentiment(text)["predictions"][0]["label"]
    return {
        "is_mixed": is_mixed,
        "sentence_label": "MIXED" if is_mixed else label,
        "positive": [u["phrase"] for u in units if u["sign"] > 0] if is_mixed else [],
        "negative": [u["phrase"] for u in units if u["sign"] < 0] if is_mixed else [],
        "contrast": None if not contrast else {
            "word": contrast["word"], "clauses": contrast["clauses"]},
    }


# ---------- Step 4 & 5: main function ----------

def explain_sentiment(text, neutral_threshold=0.03):
    doc = _get_nlp()(text)
    scores, base_value = _word_attributions(text, doc)
    return _build_explanation(text, doc, scores, base_value, neutral_threshold)


def _quote(units):
    return ", ".join(f"'{u['phrase']}'" for u in units)


def _build_explanation(text, doc, scores, base_value, neutral_threshold=0.03):
    """Everything after SHAP. Split out so the evaluation can reuse cached SHAP values."""
    prediction = detect_sentiment(text)["predictions"][0]
    overall = prediction["label"]

    # collect candidate aspects
    candidates, usage = [], Counter()
    for tok in doc:
        if (tok.pos_ not in {"NOUN", "PROPN"}
                or tok.dep_ == "compound"
                or tok.lemma_.lower() in STOP_ASPECTS):
            continue
        compounds = [c for c in tok.lefts if c.dep_ == "compound"]
        opinion = {t.i: t for t in _opinion_tokens(tok)}
        if not opinion:          # no opinion about this noun -> not an aspect
            continue
        name = " ".join([c.text for c in compounds] + [tok.text]).lower()
        own = [c.i for c in compounds] + [tok.i]
        candidates.append((name, own, opinion))
        usage.update(opinion.keys())

    # opinion words, each scored on its own
    units = _opinion_units(doc)
    unit_at = {u["index"]: u for u in units}
    for u in units:
        u["aspect"] = None
        # a negated phrase counts the SHAP of its negating word too
        neg = scores[u["neg_index"]] if u["neg_index"] is not None else 0.0
        u["shap"] = round(scores[u["index"]] + neg, 4)

    # aggregate; an opinion word shared by 2 aspects is split between them
    merged, used_idx = {}, set()
    for name, own, opinion in candidates:
        score = sum(scores[i] for i in own)
        score += sum(scores[i] / usage[i] for i in opinion)
        used_idx.update(own)
        used_idx.update(opinion.keys())
        entry = merged.setdefault(name, {"score": 0.0, "evidence": [], "units": []})
        entry["score"] += score
        entry["evidence"] += [opinion[i].text for i in sorted(opinion)]
        for i in sorted(set(opinion) | set(own)):
            if i in unit_at and unit_at[i] not in entry["units"]:
                entry["units"].append(unit_at[i])
                unit_at[i]["aspect"] = unit_at[i]["aspect"] or name

    contrast, clause_mixed, units_mixed = _mixed_signals(doc, units)

    aspects = []
    for name, e in merged.items():
        signs = {u["sign"] for u in e["units"]}
        # SHAP decides an aspect's polarity (it scored better on SemEval);
        # opinion words that disagree with each other make the aspect mixed
        polarity = (
            "mixed" if len(signs) > 1 and contrast
            else _polarity(e["score"], neutral_threshold)
        )
        aspects.append({
            "aspect": name,
            "score": round(e["score"], 4),
            "polarity": polarity,
            "evidence": e["evidence"],
            "opinions": [{"word": u["phrase"], "polarity": u["polarity"]} for u in e["units"]],
        })

    # how much of the model's total evidence the aspects account for
    total = sum(abs(s) for s in scores)
    coverage = (sum(abs(scores[i]) for i in used_idx) / total) if total else 0.0

    # mixed: the two sides of a contrast disagree, or (with a contrast word)
    # opinion words disagree, or aspects disagree
    pos_units = [u for u in units if u["polarity"] == "positive"]
    neg_units = [u for u in units if u["polarity"] == "negative"]
    pos = [a for a in aspects if a["polarity"] == "positive"]
    neg = [a for a in aspects if a["polarity"] == "negative"]
    is_mixed = (
        clause_mixed
        or units_mixed
        or (bool(pos) and bool(neg))
        or any(a["polarity"] == "mixed" for a in aspects)
    )

    summary = _summary(overall, is_mixed, contrast, units, pos_units, neg_units, aspects, pos, neg)

    return {
        "module": "sentiment",
        "method": "SHAP + dependency-based aspect aggregation + opinion-word polarity",
        "overall_label": overall,
        "confidence": prediction["score"],
        "sentence_label": "MIXED" if is_mixed else overall,
        "is_mixed": is_mixed,
        "aspects": aspects,
        "opinions": [
            {k: u[k] for k in ("word", "phrase", "polarity", "confidence", "aspect", "shap")}
            for u in units
        ],
        "contrast": None if not contrast else {
            "word": contrast["word"],
            "clauses": contrast["clauses"],
        },
        "aspect_coverage": round(coverage, 3),
        "base_value_positive": round(base_value, 4),
        "summary": summary,
    }


def _summary(overall, is_mixed, contrast, units, pos_units, neg_units, aspects, pos, neg):
    label = overall.lower()

    if is_mixed:
        if pos_units and neg_units:
            parts = f"Positive: {_quote(pos_units)}. Negative: {_quote(neg_units)}."
        elif contrast and contrast["clauses"][0]["polarity"] != contrast["clauses"][1]["polarity"]:
            first, second = contrast["clauses"]
            parts = (
                f"'{first['text']}' reads {first['polarity']}, "
                f"'{second['text']}' reads {second['polarity']}."
            )
        else:
            parts = (
                f"Positive: {', '.join(a['aspect'] for a in pos) or 'none'}. "
                f"Negative: {', '.join(a['aspect'] for a in neg) or 'none'}."
            )

        if contrast and contrast["clauses"][1]["polarity"] == label:
            where = (
                f"the part after '{contrast['word']}'" if contrast["after"]
                else f"the main clause (not the '{contrast['word']}' part)"
            )
            reason = (
                f"The overall label leans {overall} because {where} "
                f"usually carries more weight, and it is {label}."
            )
        else:
            same_side = [u for u in units if u["polarity"] == label]
            if same_side:
                top = max(same_side, key=lambda u: abs(u["shap"]))
                reason = (
                    f"The overall label leans {overall}; of the {label} words, "
                    f"'{top['phrase']}' influenced the model most (SHAP {top['shap']:+.2f})."
                )
            else:
                reason = f"The overall label leans {overall}."
        return f"Mixed sentiment. {parts} {reason}"

    if units:
        sides = {u["polarity"] for u in units}
        if sides == {label}:
            return f"Overall {overall}. All opinion words agree: {_quote(units)}."
        if len(sides) == 1:
            return (
                f"Overall {overall}, although the opinion words on their own read "
                f"{next(iter(sides))} ({_quote(units)}). The model judged the sentence "
                f"as a whole, for example its context or sarcasm."
            )
        listed = ", ".join(f"'{u['phrase']}' ({u['polarity']})" for u in units)
        return f"Overall {overall}. Opinion words: {listed}."

    if aspects:
        listed = ", ".join(f"'{a['aspect']}' ({a['polarity']})" for a in aspects)
        if all(a["polarity"] == label for a in aspects):
            return f"Overall {overall}. All aspects agree: {listed}."
        return f"Overall {overall}. Aspects: {listed}."

    return f"Overall {overall}. No opinion words were found."
