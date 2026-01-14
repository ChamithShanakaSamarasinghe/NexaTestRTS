# Requirement Task Classification System

This project implements an AI-based system that automatically classifies unstructured software requirements into logical categories such as Functional, Security, Performance, Usability, and others using Natural Language Processing (NLP) and Machine Learning.

The system is designed to support requirement engineering by reducing manual effort and improving consistency in requirement categorization.

---

## 🚀 Features

- NLP preprocessing (cleaning, tokenization, lemmatization, stopword removal)
- TF-IDF based text vectorization
- SVM-based machine learning classifier
- Real-time requirement classification
- Confidence score for each prediction
- SQLite database to store classified results
- Fully modular and extensible pipeline

---

## 🧠 Technologies Used

- Python 3
- NLTK
- Scikit-learn
- Pandas
- SQLite
- Joblib

---

## 📂 Project Structure

Requirement Text Classification/
│
├── data/
│ └── requirements.csv # Training dataset
│
├── models/
│ ├── classifier.pkl # Trained ML model
│ └── vectorizer.pkl # TF-IDF vectorizer
│
├── db/
│ └── requirements.db # SQLite database
│
├── src/
│ ├── train.py # Model training script
│ ├── predict.py # Live prediction system
│ └── db.py # Database utility functions
│
├── output/
│ └── sample_predictions.json # Sample model outputs
│
├── venv/
└── requirements.txt


---

## ⚙️ Setup Instructions

### 1. Create and activate virtual environment

```bash
python -m venv venv
venv\Scripts\activate

2. Install dependencies
pip install -r requirements.txt

3. Train the model
python src/train.py


This will create the models/ folder containing the trained model and vectorizer.

▶ Run the Classification System
python src/predict.py


Enter any software requirement:

The system must encrypt all user passwords


The system will output:

Predicted category

Confidence score
and automatically save it to the SQLite database.

🗄 Database

The system stores only the business-relevant AI output in SQLite:

Field	Description
requirement_text	Original requirement
predicted_category	ML predicted class
confidence	Model confidence
created_at	Timestamp

This allows traceability, reporting, and future model evaluation.

🎯 Purpose

This system demonstrates how NLP and Machine Learning can be used to automate requirement analysis and improve productivity in software engineering environments.

It is suitable for:

Product teams

QA teams

Requirement engineers

AI-assisted software development workflows

👨‍💻 Author

Chamith Shanaka Samarasinghe
AI/ML & Data Science Intern
JW Infotech