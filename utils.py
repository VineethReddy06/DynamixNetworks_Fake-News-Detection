import re
def label_news(text):
    text = str(text).lower()

    fake_keywords = [
        "shocking", "breaking", "you won't believe",
        "secret", "exposed", "hoax", "rumor",
        "fake", "viral", "click here", "unbelievable"
    ]

    score = 0
    for word in fake_keywords:
        if word in text:
            score += 3
    if text.count("!") > 0:
        score += 2
    if any(word.isupper() for word in text.split()):
        score += 1
    if len(text.split()) < 100:
        score += 2
    suspicious_phrases = [
        "share this", "they don't want you to know",
        "hidden truth"
    ]
    for phrase in suspicious_phrases:
        if phrase in text:
            score += 2

    return "FAKE" if score >= 3 else "REAL"

def explain_prediction(text):
    text = str(text).lower()
    reasons = []

    if "!" in text:
        reasons.append("Excessive punctuation detected")

    if len(text.split()) < 100:
        reasons.append("Content is unusually short")

    if any(word in text for word in [
        "shocking", "secret", "exposed", "viral"
    ]):
        reasons.append("Clickbait or sensational keywords found")

    if "share this" in text or "hidden truth" in text:
        reasons.append("Suspicious viral-style phrasing detected")

    if not reasons:
        reasons.append("No strong fake indicators detected")

    return reasons