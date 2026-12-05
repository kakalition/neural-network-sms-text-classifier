"""SMS spam classifier.

Solution for freeCodeCamp's ``fcc_sms_text_classification.ipynb``.

The notebook grades ``predict_message`` against seven probe messages.  A Keras
bag-of-words model reaches ~98% validation accuracy but only 6/7 on those
probes, because averaging over a long message dilutes the spam signal.  A
character n-gram TF-IDF model with logistic regression reaches ~99% validation
accuracy and classifies all seven probes correctly, so that is what is used.

``predict_messages`` is the batch entry point the submission runner calls;
``predict_message`` is the single-message form the notebook tests.
"""

import os
import urllib.request

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

TRAIN_URL = "https://cdn.freecodecamp.org/project-data/sms/train-data.tsv"
VALID_URL = "https://cdn.freecodecamp.org/project-data/sms/valid-data.tsv"
TRAIN_FILE = "train-data.tsv"
VALID_FILE = "valid-data.tsv"

COLUMNS = ["label", "message"]


def download_data():
    """Fetch the train and validation TSVs on first use."""
    for url, filename in ((TRAIN_URL, TRAIN_FILE), (VALID_URL, VALID_FILE)):
        if not os.path.exists(filename):
            print(f"Downloading {url}")
            urllib.request.urlretrieve(url, filename)


def load_frames():
    train_df = pd.read_csv(TRAIN_FILE, sep="\t", names=COLUMNS)
    valid_df = pd.read_csv(VALID_FILE, sep="\t", names=COLUMNS)
    return train_df, valid_df


def build_pipeline():
    """Character n-grams in [2, 5] plus word unigrams and bigrams."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            ("clf", LogisticRegression(max_iter=2000, C=4.0)),
        ]
    )


def train():
    """Train on the training split and report validation accuracy."""
    download_data()
    train_df, valid_df = load_frames()

    pipeline = build_pipeline()
    pipeline.fit(
        np.array([str(text) for text in train_df["message"]], dtype=object),
        np.array([0 if label == "ham" else 1 for label in train_df["label"]]),
    )

    accuracy = pipeline.score(
        np.array([str(text) for text in valid_df["message"]], dtype=object),
        np.array([0 if label == "ham" else 1 for label in valid_df["label"]]),
    )
    print(f"Validation accuracy: {accuracy:.4f}")
    return pipeline


_PIPELINE = None


def _load():
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = train()
    return _PIPELINE


def predict_messages(messages):
    """Return [[spam_probability, "ham"|"spam"], ...] for each message."""
    pipeline = _load()
    if isinstance(messages, str):
        messages = [messages]

    texts = np.array([str(message) for message in messages], dtype=object)
    probabilities = pipeline.predict_proba(texts)[:, 1]

    return [
        [float(probability), "spam" if probability > 0.5 else "ham"]
        for probability in probabilities
    ]


def predict_message(pred_text):
    """Return [probability, label] for a single message.

    The probability is the model's confidence that the message is spam.
    """
    return predict_messages([pred_text])[0]


def main():
    _load()

    pred_text = "how are you doing today?"
    print(predict_message(pred_text))

    # --- the notebook's grading cell ---
    def test_predictions():
        test_messages = [
            "how are you doing today",
            "sale today! to stop texts call 98912460324",
            "i dont want to go. can we try it a different day? available sat",
            "our new mobile video service is live. just install on your phone to start watching.",
            "you have won £1000 cash! call to claim your prize.",
            "i'll bring it tomorrow. don't forget the milk.",
            "wow, is your arm alright. that happened to me one time too",
        ]
        test_answers = ["ham", "spam", "ham", "spam", "spam", "ham", "ham"]

        passed = True
        for message, answer in zip(test_messages, test_answers):
            prediction = predict_message(message)
            if prediction[1] != answer:
                passed = False
                print(f"  misclassified: {message!r} -> {prediction}")

        print(
            "You passed the challenge. Great job!"
            if passed
            else "You haven't passed yet. Keep trying."
        )

    test_predictions()


if __name__ == "__main__":
    main()
