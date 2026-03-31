import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

from utils import label_news

os.makedirs("model", exist_ok=True)
os.makedirs("static", exist_ok=True)

df = pd.read_csv("data/fake.csv")

df = df[['title', 'text']]
df = df.dropna()

df['content'] = df['title'] + " " + df['text']

df['label'] = df['content'].apply(label_news)
fake_df = df[df['label'] == 'FAKE']
real_df = df[df['label'] == 'REAL']

real_sample = real_df.sample(len(fake_df), random_state=42)

df = pd.concat([fake_df, real_sample])

df['label'].value_counts().plot(kind='bar')
plt.title("Fake vs Real Distribution")
plt.xlabel("Label")
plt.ylabel("Count")
plt.savefig("static/label_distribution.png")
plt.clf()

X_train, X_test, y_train, y_test = train_test_split(
    df['content'], df['label'], test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(class_weight='balanced')
model.fit(X_train_vec, y_train)
y_pred = model.predict(X_test_vec)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Accuracy: {accuracy * 100:.2f}%")
print("\n📊 Classification Report:\n")
print(classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
for i in range(len(cm)):
    for j in range(len(cm)):
        plt.text(j, i, cm[i][j], ha='center', va='center')
plt.savefig("static/confusion_matrix.png")
plt.clf()
joblib.dump(model, "model/model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")

print("\n✅ Model + Visualizations saved!")