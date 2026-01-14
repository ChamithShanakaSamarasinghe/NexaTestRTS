import joblib
import nltk
import re
import numpy as np

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from db import insert_result

# Make sure NLTK resources exist
nltk.download("stopwords")
nltk.download("wordnet")

# Load trained model + vectorizer
model = joblib.load("models/classifier.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z ]", "", text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(tokens)

print("\nRequirement Task Classification System")
print("Type 'exit' to stop\n")

while True:
    user_input = input("Enter a requirement: ")

    if user_input.lower() == "exit":
        break

    clean = preprocess(user_input)
    vector = vectorizer.transform([clean])

    prediction = model.predict(vector)[0]
    confidence = np.max(model.predict_proba(vector))

    # Save to SQLite
    insert_result(user_input, prediction, confidence)

    print("\nPredicted Category:", prediction)
    print("Confidence:", round(confidence, 2))
    print("Saved to database\n")
