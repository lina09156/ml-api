import math
import os
from pathlib import Path
import joblib
from flask import Flask, jsonify, request
from flask_cors import CORS

app = Flask(__name__)
CORS(app)
app.json.ensure_ascii = False

model_path = Path(__file__).with_name("iris_model.pkl")
model = joblib.load(model_path)

names = ["setosa", "versicolor", "virginica"]

@app.get("/")
def home():
    return jsonify({"status": "ok", "usage": "POST /predict"})

@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    features = data.get("features") if isinstance(data, dict) else None

    if (
        not isinstance(features, list)
        or len(features) != 4
        or any(
            type(value) not in (int, float) or abs(value) > 1e38
            or not math.isfinite(value)
            for value in features
        )
    ):
        return jsonify({"error": "Поле features должно содержать 4 числа"}), 400

    prediction = int(model.predict([features])[0])
    return jsonify({"class": prediction, "name": names[prediction]})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))