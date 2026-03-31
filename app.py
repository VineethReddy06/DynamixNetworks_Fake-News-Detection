from flask import Flask, render_template, request
import joblib
from utils import explain_prediction
app = Flask(__name__)
model = joblib.load("model/model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

def rule_score(text):
    original_text = text
    text = text.lower()
    score = 0
    strong_fake = [
        "shocking", "breaking", "secret", "exposed",
        "leaked", "hidden", "conspiracy",
        "coverup", "they don't want you to know"
    ]

    for word in strong_fake:
        if word in text:
            score += 3

    medium_fake = [
        "viral", "unbelievable", "hoax", "rumor"
    ]

    for word in medium_fake:
        if word in text:
            score += 1
    if text.count("!") > 1:
        score += 1
    if any(word.isupper() for word in original_text.split()):
        score += 1
    if "nasa" in text and ("hidden" in text or "secret" in text):
        score += 2

    return score

def has_correction(text):
    text = text.lower()

    real_corrections = [
        "experts say", "scientists say",
        "no evidence", "clarified",
        "misinterpreted", "researchers say",
        "claims are exaggerated"
    ]

    has_real_phrase = any(word in text for word in real_corrections)
    has_connector = any(word in text for word in ["but", "however", "although"])

    return has_real_phrase and has_connector

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    text = request.form["news"]
    vec = vectorizer.transform([text])
    ml_pred = model.predict(vec)[0]
    ml_prob = model.predict_proba(vec).max()
    score = rule_score(text)
    correction = has_correction(text)
    if correction:
        prediction = "REAL"
        confidence = ml_prob + 0.1

    elif score >= 4:
        prediction = "FAKE"
        confidence = ml_prob + (score * 0.05)

    else:
        prediction = ml_pred
        confidence = ml_prob
    confidence = min(confidence, 1.0)
    explanation = explain_prediction(text)

    return render_template(
        "result.html",
        prediction=prediction,
        confidence=round(confidence * 100, 2),
        explanation=explanation,
        text=text
    )


if __name__ == "__main__":
    app.run(debug=True)