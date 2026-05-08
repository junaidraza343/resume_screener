from flask import Flask, render_template, request, jsonify
import joblib
import re
import os
import numpy as np
import PyPDF2

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"

# ========== Load CSV Models ==========
knn_csv = joblib.load("models/knn_csv_model.pkl")
dt_csv = joblib.load("models/dt_csv_model.pkl")
nb_csv = joblib.load("models/nb_csv_model.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")
le = joblib.load("models/label_encoder.pkl")

# ========== Load Image Models ==========
knn_img = joblib.load("models/knn_img_model.pkl")
dt_img = joblib.load("models/dt_img_model.pkl")
nb_img = joblib.load("models/nb_img_model.pkl")
img_scaler = joblib.load("models/image_scaler.pkl")

# ========== Load Stats ==========
stats = joblib.load("models/model_stats.pkl")

csv_models = {"KNN": knn_csv, "Decision Tree": dt_csv, "Naive Bayes": nb_csv}
img_models = {"KNN": knn_img, "Decision Tree": dt_img, "Naive Bayes": nb_img}


def clean_resume(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'RT|cc', '', text)
    text = re.sub(r'#\S+', '', text)
    text = re.sub(r'@\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def extract_pdf_text(filepath):
    text = ""
    with open(filepath, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text += page.extract_text() or ""
    return text


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", stats=stats)


@app.route("/predict", methods=["POST"])
def predict():
    text = ""
    algorithm = request.form.get("algorithm", "KNN")

    # Check if file uploaded
    if "resume" in request.files:
        file = request.files["resume"]
        if file.filename:
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(filepath)
            if file.filename.endswith(".pdf"):
                text = extract_pdf_text(filepath)
            else:
                text = open(filepath, "r", errors="ignore").read()
            os.remove(filepath)

    if not text:
        text = request.form.get("text", "")

    if not text.strip():
        return jsonify({"error": "Please upload a resume or paste text"}), 400

    if algorithm not in csv_models:
        return jsonify({"error": "Invalid algorithm"}), 400

    cleaned = clean_resume(text)
    vectorized = tfidf.transform([cleaned])

    model = csv_models[algorithm]
    prediction = model.predict(vectorized)[0]
    category = le.inverse_transform([prediction])[0]

    # Get predictions from ALL algorithms for comparison
    all_predictions = {}
    for algo_name, algo_model in csv_models.items():
        pred = algo_model.predict(vectorized)[0]
        cat = le.inverse_transform([pred])[0]
        all_predictions[algo_name] = cat

    result = {
        "category": category,
        "algorithm": algorithm,
        "word_count": len(text.split()),
        "all_predictions": all_predictions,
    }

    return jsonify(result)


@app.route("/predict-image", methods=["POST"])
def predict_image():
    data = request.get_json()
    pixels = data.get("pixels", [])
    algorithm = data.get("algorithm", "KNN")

    if len(pixels) != 64:
        return jsonify({"error": "Invalid image data"}), 400

    if algorithm not in img_models:
        return jsonify({"error": "Invalid algorithm"}), 400

    pixels_array = np.array(pixels).reshape(1, -1)
    pixels_scaled = img_scaler.transform(pixels_array)

    # Get predictions from ALL algorithms
    all_predictions = {}
    for algo_name, algo_model in img_models.items():
        pred = algo_model.predict(pixels_scaled)[0]
        all_predictions[algo_name] = int(pred)

    prediction = img_models[algorithm].predict(pixels_scaled)[0]

    result = {
        "prediction": int(prediction),
        "algorithm": algorithm,
        "all_predictions": all_predictions,
    }

    return jsonify(result)


if __name__ == "__main__":
    os.makedirs("uploads", exist_ok=True)
    app.run(debug=True, port=5001)
