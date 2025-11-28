from joblib import load
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "model.joblib")

try:
    model = load(model_path)
except FileNotFoundError:
    print(f"ERROR: Could not find {model_path}")
    exit()

while True:
    text = input("Enter ticket content: ")
    pred = model.predict([text])[0]
    print("Predicted category:", pred)
    print("---")
