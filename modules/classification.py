import re
import json
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report


def clean_text(text: str) -> str:
    text = text.lower()
    # add space before uppercase letters that follow lowercase — splits fused words
    # "ProgrammeBTech" → "Programme B Tech"
    import re
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    return text.strip()


# ── Load Training Data ─────────────────────────────────────────
def load_training_data(path: str = "data/training_data.json") -> tuple:
    """
    Loads the saved OCR-extracted training data.
    Returns (texts, labels) ready for training.
    """
    with open(path, "r") as f:
        data = json.load(f)

    texts  = [clean_text(d["text"])  for d in data]
    labels = [d["label"] for d in data]

    print(f"[Classification] Loaded {len(texts)} training samples")
    return texts, labels


# ── Build and Train the Model ──────────────────────────────────
def train_model() -> Pipeline:
    """
    Trains TF-IDF + Logistic Regression on your real labelled data.
    Prints accuracy report so you know how well it's working.
    """

    # load your real dataset
    texts, labels = load_training_data()

    # split into train and test (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels,
        test_size=0.2,
        random_state=42,
        stratify=labels       # ensures each class is represented in both splits
    )

    # build the pipeline
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=1000,
            sublinear_tf=True
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            C=1.0,
            class_weight='balanced'
        ))
    ])

    # train
    model.fit(X_train, y_train)

    # evaluate on test set — this tells you how accurate the model is
    y_pred = model.predict(X_test)
    print("\n[Classification] Model Performance:")
    print(classification_report(y_test, y_pred))

    return model


# ── Load model (train if data exists, warn if not) ────────────
def _initialise_model():
    data_path = "data/training_data.json"

    if os.path.exists(data_path):
        return train_model()
    else:
        print("[Classification] WARNING: No training data found.")
        print("  Run train_classifier.py first to build the dataset.")
        return None

model = _initialise_model()


# ── Main Classification Function ──────────────────────────────
def classify_document(text: str) -> dict:

    if model is None:
        return {
            "doc_type":   "unknown",
            "confidence": 0.0
        }

    cleaned       = clean_text(text)
    predicted     = model.predict([cleaned])[0]
    probabilities = model.predict_proba([cleaned])[0]
    confidence    = round(float(max(probabilities)), 2)

    print(f"[Classification] Predicted: {predicted} (confidence: {confidence})")

    return {
        "doc_type":   predicted,
        "confidence": confidence
    }