import pandas as pd
import nltk
import re
import joblib
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK data
nltk.download("stopwords")
nltk.download("wordnet")

# Base project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "requirements.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Load dataset
data = pd.read_csv(DATA_PATH)

# Ensure correct column names
data.columns = ["Text", "Label"]

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z ]", "", text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(tokens)

# Preprocess
data["clean_text"] = data["Text"].apply(preprocess)

# Features & labels
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data["clean_text"])
y = data["Label"]

# Train model
model = SVC(probability=True)
model.fit(X, y)

# Create models directory
os.makedirs(MODEL_DIR, exist_ok=True)

# Save model and vectorizer
joblib.dump(model, os.path.join(MODEL_DIR, "classifier.pkl"))
joblib.dump(vectorizer, os.path.join(MODEL_DIR, "vectorizer.pkl"))

print("\nModel and Vectorizer saved to:", MODEL_DIR)
