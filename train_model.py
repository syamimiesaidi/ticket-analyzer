import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from joblib import dump
import os

# Get the folder where this script lives
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Build full path to the CSV file
csv_path = os.path.join(BASE_DIR, "sample_tickets.csv")

# Load CSV
try:
    df = pd.read_csv(csv_path)
except FileNotFoundError:
    print(f"ERROR: Could not find {csv_path}")
    exit()

X = df["content"]
y = df["category"]

# Train a simple ML model
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", LogisticRegression())
])

model.fit(X, y)

# Save the trained model in the same folder
model_path = os.path.join(BASE_DIR, "model.joblib")
dump(model, model_path)

print(f"Model trained and saved as {model_path}")
