from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
from joblib import load
import os

# Load the trained model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "model.joblib")
model = load(model_path)

app = FastAPI(title="Ticket Analyzer Browser Version")

# Home page with simple HTML form
@app.get("/", response_class=HTMLResponse)
def home():
    html_content = """
    <html>
        <head>
            <title>Ticket Analyzer</title>
        </head>
        <body>
            <h2>Ticket Analyzer</h2>
            <form action="/predict" method="post">
                <label>Enter ticket content:</label><br>
                <input type="text" name="content" size="50"><br><br>
                <input type="submit" value="Predict Category">
            </form>
        </body>
    </html>
    """
    return html_content

# Predict endpoint (receives form data)
@app.post("/predict", response_class=HTMLResponse)
def predict(content: str = Form(...)):
    prediction = model.predict([content])[0]
    return f"""
    <html>
        <head>
            <title>Prediction Result</title>
        </head>
        <body>
            <h2>Prediction Result</h2>
            <p><b>Ticket:</b> {content}</p>
            <p><b>Predicted Category:</b> {prediction}</p>
            <br>
            <a href="/">Analyze another ticket</a>
        </body>
    </html>
    """
