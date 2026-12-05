# Neural Network SMS Text Classifier

freeCodeCamp Machine Learning with Python project.

Classifies SMS messages as `ham` or `spam` and exposes:

- `predict_message(text)` → `[spam_probability, "ham"|"spam"]`
- `predict_messages([text, ...])` → the same, batched

Uses character n-gram TF-IDF (2-5) with logistic regression: ~99.2%
validation accuracy, and all seven of the challenge's probe messages correct.

## Run

```bash
pip install pandas scikit-learn
python sms_classifier.py
```

Expected output ends with `You passed the challenge. Great job!`.
The SMS Spam Collection (two small TSVs) downloads automatically on first run.
