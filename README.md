# TextMind ML

The machine learning modules behind TextMind. TextMind ML analyzes user-provided text for **emotion**, **sentiment**, and **toxicity** using pretrained NLP models, served through a simple Flask web app.

> **Note:** This project is intended for educational and research purposes. It is not a medical or clinical diagnostic system.

---

## Modules

| Module | What it does | Model | Output |
| --- | --- | --- | --- |
| **Emotion Analysis** | Identifies the emotions expressed in text | `SamLowe/roberta-base-go_emotions` | Most relevant emotions with confidence scores |
| **Sentiment Analysis** | Determines the overall tone of the text | `distilbert-base-uncased-finetuned-sst-2-english` | Positive or negative |
| **Toxicity Detection** | Checks text for potentially toxic language | Detoxify | Toxicity scores |

Each module lives in its own folder with its own test file, so it can be used and tested independently. Text preprocessing, emoji mapping, and slang mapping are kept in `shared_utils/`.

---

## How It Works

```text
                User Text
                    │
                    ▼
              Preprocessing
        (cleaning, emoji, slang)
                    │
      ┌─────────────┼─────────────┐
      ▼             ▼             ▼
   Emotion      Sentiment      Toxicity
   Module        Module         Module
      │             │             │
      └─────────────┼─────────────┘
                    ▼
                 Results
```

---

## Project Structure

```text
TextMind-ML/
│
├── app.py                    # Flask application
├── README.md
├── requirements.txt
├── .gitignore
│
├── emotion_module/
│   ├── emotion_model.py
│   └── emotion_test.py
│
├── sentiment_module/
│   ├── sentiment_model.py
│   └── sentiment_test.py
│
├── toxicity_module/
│   ├── toxicity_model.py
│   └── toxicity_test.py
│
├── shared_utils/
│   ├── emoji_mapper.py       # Emoji mapping
│   ├── preprocessing.py      # Shared text preprocessing
│   └── slang_mapper.py       # Slang mapping
│
└── templates/
    └── index.html            # Web interface
```

---

## Technologies Used

| Area | Tools |
| --- | --- |
| Language | Python |
| Backend | Flask |
| Machine Learning & NLP | PyTorch, Hugging Face Transformers, Detoxify |
| Frontend | HTML, CSS, JavaScript, Jinja templates |

---

## Installation

### 1. Clone the repository

```bash
git clone <YOUR-GITHUB-REPOSITORY-URL>
cd TextMind-ML
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

On Windows:

```powershell
venv\Scripts\activate
```

On macOS or Linux:

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
python app.py
```

Then open the local Flask address shown in the terminal.

> The pretrained models are downloaded the first time they are used, so the first run needs an internet connection and may take longer.

---

## Running Tests

Run each module's test from the project root:

```bash
python -m emotion_module.emotion_test
python -m sentiment_module.sentiment_test
python -m toxicity_module.toxicity_test
```

---

## Limitations

* The models may misread sarcasm, humour, or text that depends on missing context.
* Sentiment is limited to positive or negative; there is no neutral class.
* Confidence scores show how certain a model is, not whether its prediction is correct.
* Pretrained models can carry biases from their training data, so toxicity results should be reviewed by a person before being acted on.

---

## Development Status

### Completed

* [x] Flask application
* [x] Emotion analysis module
* [x] Sentiment analysis module
* [x] Toxicity detection module
* [x] Shared text preprocessing

### Future Work

* [ ] Add comprehensive evaluation metrics
* [ ] Complete API-based architecture
* [ ] Improve UI/UX

---

## Disclaimer

This is an academic project. Its predictions are automated estimates and should not be interpreted as medical, psychological, or clinical assessments.

---

## Author

Developed as part of a Final Year Project for the Bachelor of Science in Computer Science degree.

---

## License

This project is currently intended for academic and educational use.
