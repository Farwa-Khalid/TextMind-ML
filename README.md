# TextMind ML

Emotion, sentiment, toxicity, and neuroticism analysis for real-world text, including slang, emojis, mixed opinions, and sarcasm.

TextMind ML builds on pretrained transformer models in two ways:

* **Emotion, sentiment, and toxicity** use the pretrained models as released, **without retraining**. Our contribution is the layer around each one: adding context before the model, explaining the result after it, or adding a second signal beside it.
* **Neuroticism** uses a fine-tuned embedding model and a classifier trained for this project.

> **Note:** This is an academic project for educational and research use. It is not a medical or clinical diagnostic system.

---

## What We Added

| Module | Pretrained model | Gap | Our contribution |
| --- | --- | --- | --- |
| **Emotion** | `SamLowe/roberta-base-go_emotions` | Slang and emojis change meaning with context | A context layer that works out the likely meaning and adds it to the text before classification |
| **Sentiment** | `distilbert-base-uncased-finetuned-sst-2-english` | One label per text hides mixed opinions | Aspect-level explanations that combine SHAP values with grammar analysis, and mixed-sentiment detection |
| **Toxicity** | Detoxify (`original`) | Toxicity scores say nothing about sarcasm | A second irony model whose result is returned with the toxicity scores |
| **Neuroticism** | MPNet sentence embeddings | A general embedding model does not predict neuroticism | A fine-tuned embedder with a trained Logistic Regression classifier |

---

## 1. Emotion Module

**Base model:** RoBERTa trained on GoEmotions, which scores 28 labels. The module returns the top 3 with confidence scores.

### Our contribution: context enrichment

The word "cooked" can mean *exhausted* or *in trouble*, and 😭 can mean *sadness* or *laughter*. Our layer uses the surrounding words to decide, then passes that meaning to the model.

```text
Text ──► Detect slang and emojis ──► Choose meaning from context ──► Add context phrases ──► GoEmotions model
```

| Step | What it does | File |
| --- | --- | --- |
| Slang detection | Matches 259 slang terms, longest phrase first | `shared_utils/slang_mapper.py` |
| Emoji detection | Finds all emojis, with custom Gen Z meanings for 39 | `shared_utils/emoji_mapper.py` |
| Context rules | Scores each possible meaning by its matching keywords; 55 slang terms and 20 emojis have rules | `shared_utils/context_processor.py` |
| Enrichment | Adds the chosen meanings, plus cues for academic stress and repeated emojis | `shared_utils/compact_enrichment.py` |

If no meaning has supporting evidence, or two are tied, the term is marked **ambiguous** and nothing is added for it. The system does not guess.

**The same emoji, read differently:**

| Input | Context added |
| --- | --- |
| `I miss my family 😭💔` | sadness, heartbreak or sadness |
| `LMAO bro that meme is hilarious 😭💀` | amusement or laughter, informal form of address, extreme laughter, laughter |
| `Bro, that exam cooked me 💀😭` | informal form of address, overwhelmed or in trouble, feeling overwhelmed, academic stress |

### Evaluation

`evaluation/emotion/evaluate_emotion.py` compares four versions of the input:

| Version | Input to the model |
| --- | --- |
| E1 | Original text |
| E2 | Text with detailed explanations |
| E3 | Text with compact context phrases (**used in the module**) |
| E4 | E3 with a further check that selected meanings are preserved |

The labelled dataset has 200 examples (100 validation, 100 test). The saved results come from an earlier run on 20 examples, before the dataset and rules were expanded:

| Micro-F1 | E1 | E2 | E3 |
| --- | --- | --- | --- |
| Validation (10) | 0.593 | 0.519 | 0.519 |
| Test (10) | 0.667 | 0.667 | 0.667 |

In that small run, enrichment did not improve on the original text. A run on the full dataset is needed before drawing a conclusion.

---

## 2. Sentiment Module

**Base model:** DistilBERT fine-tuned on SST-2, which labels a whole text as positive or negative.

### Our contribution: aspect-level explanations

For *"Service was slow, but the people were friendly."*, the base model returns only **positive**. Our method separates the two opinions:

| Aspect | Linked opinion word | Polarity |
| --- | --- | --- |
| Service | slow | Negative |
| people | friendly | Positive |

How `explain_sentiment()` works:

1. **SHAP** measures how strongly each word pushes the model towards positive or negative.
2. **spaCy** finds the nouns and links each one to its opinion words using grammar, including modifiers, negation, and words joined by "and" or "but".
3. **Aggregation** adds up the SHAP values for each aspect. An opinion word shared by several aspects is split between them.
4. **Mixed-sentiment detection** decides whether the text holds opposite opinions (see below).
5. **Summary** gives the sentence label (`POSITIVE`, `NEGATIVE` or `MIXED`), each aspect's polarity, the opinion words on each side, and why the model's single label leans the way it does.

### Mixed sentiment

A single opinion target can hold two opposite opinions. For *"The seminar was disappointing but helpful."* the base model returns **positive (99%)**, and SHAP gives "disappointing" almost no weight, because in context the model has already absorbed it into a positive reading. So the mixed opinion cannot be read off the model or off SHAP alone.

Our layer checks the sentence in three ways, using the same pretrained model:

| Check | What it looks at |
| --- | --- |
| Contrast clauses | Splits the text at "but", "however", "yet", "although", "though", "while" or "whereas", and classifies each side on its own |
| Opinion words | Finds opinion words, including negations like "not helpful", and classifies each one on its own. Only counted when a contrast word is present |
| Aspects | Two aspects whose SHAP evidence points opposite ways, as before |

The text is **mixed** if any check finds opposite sides. Opinion words are identified with the Hu & Liu opinion lexicon[^huliu] and the VADER lexicon[^vader], plus 9 common review words missing from both. These lists only decide *whether* a word is an opinion word. Its polarity always comes from the model.

**Example output** for *"The seminar was disappointing but helpful."*:

| Field | Value |
| --- | --- |
| `sentence_label` | `MIXED` |
| `overall_label` | `POSITIVE` (model, 99%) |
| `aspects` | seminar: **mixed** (disappointing: negative, helpful: positive) |
| `summary` | Mixed sentiment. Positive: 'helpful'. Negative: 'disappointing'. The overall label leans POSITIVE because the part after 'but' usually carries more weight, and it is positive. |

This also works without a noun (*"It was disappointing but helpful."*) and without punctuation.

**Fast check on every analysis.** The first two checks need no SHAP, so `/api/analyze/sentiment` runs them on every request (about 0.1–0.2 s) and adds `is_mixed`, `sentence_label`, `positive`, `negative` and `contrast` to its response. The app's main result card can then show MIXED without waiting for an explanation. This fast check is the detector reported as "Ours" in the mixed-detection table below. The full explanation can find a few more mixed sentences, because it also uses the aspect check.

[^huliu]: Minqing Hu and Bing Liu. "Mining and Summarizing Customer Reviews." KDD-2004. Stored unchanged in `sentiment_module/lexicons/`.
[^vader]: C.J. Hutto and Eric Gilbert. "VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text." ICWSM-2014. Loaded from the `vaderSentiment` package.

### Evaluation

**Aspect polarity.** We tested on SemEval-2014 Task 4 sentences containing **both** positive and negative aspects, the hardest case for a single-label model. Values are accuracy:

| Method | Restaurants, development (269 aspects) | Restaurants, held-out (49 aspects) | Laptops (120 aspects) |
| --- | --- | --- | --- |
| Sentence label only | 0.532 | 0.531 | 0.558 |
| SHAP on the aspect word | 0.673 | 0.653 | 0.500 |
| SHAP in a ±3 word window | 0.770 | 0.735 | 0.608 |
| **Ours: linked opinion words** | **0.822** | 0.714 | 0.575 |
| **Ours: linked, with window fallback** | 0.818 | **0.755** | 0.608 |
| Opinion words classified on their own | 0.781 | 0.735 | **0.625** |

* On restaurant reviews, the fallback version beats the sentence label by 29 points in development and 22 points on held-out data. Both gains are significant (95% bootstrap intervals exclude zero).
* Its lead over the simple window is significant on the development set only. The held-out set is small.
* On laptop reviews, no gain is significant, so the method does not yet transfer well to a new domain.
* Classifying opinion words on their own scored lower on the development set, so aspect polarity still comes from SHAP. Opinion words are used to detect and explain mixed sentiment.

`explain_sentiment()` uses the linked version and skips nouns with no linked opinion word. The fallback exists only in the evaluation script.

**Mixed-sentiment detection.** A SemEval sentence counts as mixed when its aspects include both positive and negative, or an aspect marked *conflict* (SemEval's label for one aspect with both opinions). The design was chosen on the development split only.

| Detector | Restaurants, development (1,724 sentences, 167 mixed) | Restaurants, held-out (297 sentences, 31 mixed) | Laptops (1,488 sentences, 92 mixed) |
| --- | --- | --- | --- |
| Base model alone | never mixed | never mixed | never mixed |
| Contrast word present | P 0.360, R 0.707, F1 0.477 | P 0.355, R 0.710, F1 0.473 | P 0.239, R 0.587, F1 0.340 |
| Opinion words disagree (alone) | P 0.255, R 0.443, F1 0.324 | P 0.244, R 0.355, F1 0.289 | P 0.104, R 0.293, F1 0.154 |
| **Ours** | **P 0.472**, R 0.557, **F1 0.511** | **P 0.471**, R 0.516, **F1 0.492** | **P 0.339**, R 0.402, **F1 0.368** |

P = precision, R = recall. The "Ours" row is the full check except the SHAP aspect rule, which is too slow to run on every sentence.

* The base model gives one label, so it can never report mixed sentiment.
* Our F1 is **not significantly different** from the simple contrast-word rule on any split. Our precision is significantly higher on all three splits (95% bootstrap intervals exclude zero), so it raises fewer false alarms. Unlike the contrast-word rule, it also says which words are positive and which are negative.
* Opinion words on their own raise many false alarms. Words like "cheap" change meaning with context, so they are only counted when a contrast word confirms them.
* On the mixed sentences that have SHAP values, the full `explain_sentiment()` finds **79%** (development, 79 of 100), **76%** (held-out, 13 of 17) and **67%** (laptops, 33 of 49), up from 70%, 59% and 49% with the earlier aspect-only rule. The held-out sample is very small.

---

## 3. Toxicity Module

**Base model:** Detoxify `original`, which scores six categories: toxicity, severe toxicity, obscene, threat, insult, and identity attack.

### Our contribution: a sarcasm signal

A sarcastic remark can be hurtful without using toxic words. We run a second pretrained model, `cardiffnlp/twitter-roberta-base-irony`, on the same text and return both results together.

| Output field | Meaning |
| --- | --- |
| `predictions` | All six toxicity scores, highest first |
| `is_sarcastic` | `True` when irony is predicted with a score above 0.5 |
| `sarcasm_score` | Irony confidence, or `0` when the text is not flagged |

The sarcasm result is a separate signal and does not change the toxicity scores. This combination has not been formally evaluated yet.

---

## 4. Neuroticism Module

**Base model:** MPNet, which turns a text into a 768-number embedding that represents its meaning.

### Our contribution: a trained classifier

```text
Text ──► Fine-tuned MPNet embedder ──► Logistic Regression classifier ──► Prediction with probabilities
```

| Output field | Meaning |
| --- | --- |
| `prediction` | `Neurotic` or `Non-Neurotic` |
| `confidence` | Probability of the predicted class, in percent |
| `neurotic_probability`, `non_neurotic_probability` | Probability of each class, in percent |

The result describes language patterns in one piece of text. It is not a personality assessment or a diagnosis. Evaluation results for this module are not included in this repository.

The embedder is too large for the repository, so it must be [downloaded separately](#download-the-neuroticism-embedder).

---

## Word-Level Explanations

`explainability.py` works with the emotion, sentiment, and toxicity models. It uses `transformers-interpret` to show which words pushed the base model **toward** or **away from** its predicted label, strongest first.

---

## Project Structure

```text
TextMind-ML/
├── emotion_module/
│   └── emotion_model.py          # detect_emotions()
├── sentiment_module/
│   ├── sentiment_model.py        # detect_sentiment(), quick_mixed(), explain_sentiment()
│   └── lexicons/                 # Opinion word lists (Hu & Liu, extra review words)
├── toxicity_module/
│   └── toxicity_model.py         # detect_toxicity()
├── neuroticism_module/
│   ├── neuroticism_model.py      # predict_neuroticism()
│   ├── neurotic_model.pkl        # Trained classifier
│   └── mpnet_embedder/           # NOT in the repository: see Installation
├── shared_utils/
│   ├── slang_mapper.py
│   ├── emoji_mapper.py
│   ├── context_processor.py      # Context rules engine
│   ├── enrichment.py             # E2: detailed
│   ├── compact_enrichment.py     # E3: compact
│   ├── e4_enrichment.py          # E4
│   ├── preprocessing.py
│   └── mappings/                 # Slang, emoji, and context rule JSON files
├── evaluation/
│   ├── emotion/
│   │   ├── evaluate_emotion.py   # Emotion evaluation (E1 to E4)
│   │   ├── data/                 # evaluation_dataset.jsonl, 200 labelled examples
│   │   └── results/              # Saved CSV results
│   └── sentiment_aspects/
│       ├── evaluate_aspects.py   # SemEval aspect evaluation
│       ├── evaluate_mixed.py     # SemEval mixed-sentiment evaluation
│       ├── analyze_results.py    # Confidence intervals and error analysis
│       ├── data/                 # SemEval-2014 XML files
│       └── results/              # Saved eval_*.json and mixed_*.json results
├── tests/
│   ├── modules/                  # Emotion, sentiment, toxicity, neuroticism
│   └── shared_utils/             # Preprocessing, slang, emoji, context, enrichment
├── explainability.py             # Word-level explanations
├── ml_api.py                     # JSON API
├── requirements.txt
└── README.md
```

---

## Installation

### Set up the project

```bash
git clone https://github.com/Farwa-Khalid/TextMind-ML.git
cd TextMind-ML
python -m venv venv
```

Activate the environment:

```bash
venv\Scripts\activate           # Windows
source venv/bin/activate        # macOS or Linux
```

Install the dependencies:

```bash
pip install -r requirements.txt
pip install pandas transformers-interpret
python -m spacy download en_core_web_sm
```

The emotion, sentiment, and toxicity models download on first use, so the first run needs an internet connection.

### Download the neuroticism embedder

The neuroticism module and `ml_api.py` need this file. The other three modules work without it.

1. Download **[mpnet_embedder.zip](https://github.com/Farwa-Khalid/TextMind-ML/releases/download/embedder-v1/mpnet_embedder.zip)** from the [`embedder-v1` release](https://github.com/Farwa-Khalid/TextMind-ML/releases/tag/embedder-v1) and save it in the project root.
2. Extract it from the project root:

   ```bash
   python -m zipfile -e mpnet_embedder.zip neuroticism_module
   ```

3. Check that the files are in this location, then delete the zip:

   ```text
   neuroticism_module/
   └── mpnet_embedder/
       ├── config.json
       ├── modules.json
       ├── model.safetensors         # Model weights, about 438 MB
       └── ...
   ```

---

## Usage

Run from the project root and pass in the raw text:

```python
from emotion_module.emotion_model import detect_emotions
from sentiment_module.sentiment_model import detect_sentiment, quick_mixed, explain_sentiment
from toxicity_module.toxicity_model import detect_toxicity
from neuroticism_module.neuroticism_model import predict_neuroticism   # needs the embedder
from explainability import explain

detect_emotions("Bro, that exam cooked me 💀😭")
detect_sentiment("Service was slow, but the people were friendly.")
quick_mixed("Service was slow, but the people were friendly.")         # fast mixed check
explain_sentiment("Service was slow, but the people were friendly.")   # full explanation
detect_toxicity("Wow, what a genius idea.")
predict_neuroticism("I keep worrying about everything that could go wrong.")

explain("emotion", "I am worried about tomorrow.")   # or "sentiment", "toxicity"
```

### API endpoints

Start the API after downloading the embedder. It runs at `http://127.0.0.1:5000`:

```bash
python ml_api.py
```

Each endpoint accepts a `POST` request with `{"text": "..."}`:

| Endpoint | Returns |
| --- | --- |
| `/api/analyze` | Neuroticism prediction |
| `/api/analyze/emotion` | Top 3 emotions and the context used |
| `/api/analyze/sentiment` | Positive or negative label with score, plus the fast mixed-sentiment check |
| `/api/analyze/toxicity` | Toxicity scores and sarcasm signal |
| `/api/explain/sentiment` | Aspect-level sentiment explanation |
| `/api/explain/emotion`, `/api/explain/toxicity` | Word-level explanation |

`/api/health` (`GET`) returns the service status.

### Reproduce the evaluations

Run these from the project root:

```bash
# Emotion: overwrites the saved CSV files in evaluation/emotion/results/
python -m evaluation.emotion.evaluate_emotion

# Sentiment: confidence intervals from saved results
python -m evaluation.sentiment_aspects.analyze_results evaluation/sentiment_aspects/results/eval_heldout.json

# Sentiment: mixed-sentiment detection (fast, no SHAP)
python -m evaluation.sentiment_aspects.evaluate_mixed --data evaluation/sentiment_aspects/data/Restaurants_Train_v2.xml --split heldout

# Sentiment: full run on mixed-opinion sentences (SHAP is slow)
python -m evaluation.sentiment_aspects.evaluate_aspects --data evaluation/sentiment_aspects/data/Restaurants_Train_v2.xml --mixed_only --limit 100 --out my_results.json
```

### Run the tests

Tests are standalone scripts. Run them from the project root, writing the path with dots and without `.py`:

```bash
# Slang, emoji, and context processing
python -m tests.shared_utils.test_mapping_validation
python -m tests.shared_utils.test_compact_enrichment
python -m tests.shared_utils.test_context_processor

# Sentiment: mixed-sentiment detection
python -m tests.modules.test_sentiment_mixed

# Neuroticism (needs the embedder)
python -m tests.modules.test_neuroticism
```

`test_context_processor` asks you to type a sentence.

---

## Limitations

* Context rules are written by hand, so new slang needs new rules.
* Sentiment has no neutral class at the text level.
* Mixed-sentiment detection relies on contrast words. Two opposite opinions with no "but", "although" or similar are only found when they belong to different aspects.
* Opinion words are classified out of context, so words like "cheap" or "small" can get the wrong polarity.
* Aspect detection depends on spaCy's grammar parsing and can miss unusual sentences.
* All modules are designed for English text.
* Pretrained models can carry bias from their training data. A person should review toxicity results before acting on them.
* The neuroticism module sees one text at a time, which is not enough to judge a person.

---

## Author

Developed as part of a Final Year Project for the Bachelor of Science in Computer Science degree.

## License

This project is currently intended for academic and educational use.
