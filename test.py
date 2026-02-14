# ==========================================================
# HEMATOVISION - 8 CLASS BLOOD CELL APP
# With Proper OOD Rejection
# ==========================================================

import os
import time
import numpy as np
import cv2
import base64
from flask import Flask, request, render_template, redirect
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

app = Flask(__name__)

MODEL_PATH = "Blood_Cell_Classifier.h5"
model = load_model(MODEL_PATH)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp"}

CLASS_LABELS = [
    "basophil",
    "eosinophil",
    "erythroblast",
    "ig",
    "lymphocyte",
    "monocyte",
    "neutrophil",
    "platelet"
]

CONFIDENCE_THRESHOLD = 60
ENTROPY_THRESHOLD = 1.6

# ==========================================================

def allowed_file(filename):
    return "." in filename and \
           filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def calculate_entropy(preds):
    epsilon = 1e-10
    return -np.sum(preds * np.log(preds + epsilon))


def predict_image(image_path):

    img = cv2.imread(image_path)

    if img is None:
        return "ERROR", None

    img = cv2.resize(img, (224, 224))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = preprocess_input(img.astype("float32"))
    img = np.expand_dims(img, axis=0)

    preds = model.predict(img, verbose=0)[0]

    class_index = np.argmax(preds)
    confidence = float(preds[class_index]) * 100
    entropy = calculate_entropy(preds)

    print("Predictions:", preds)
    print("Confidence:", confidence)
    print("Entropy:", entropy)

    # OOD CHECK
    if confidence < CONFIDENCE_THRESHOLD:
        return "NOT IN DATASET", None

    return CLASS_LABELS[class_index], confidence

# ==========================================================

@app.route("/", methods=["GET", "POST"])
def upload_file():

    if request.method == "POST":

        if "files" not in request.files:
            return redirect(request.url)

        files = request.files.getlist("files")
        results = []

        for file in files:

            if file.filename == "" or not allowed_file(file.filename):
                continue

            filename = f"{int(time.time()*1000)}_{file.filename}"
            file_path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(file_path)

            label, confidence = predict_image(file_path)

            img = cv2.imread(file_path)
            _, buffer = cv2.imencode(".png", img)
            img_str = base64.b64encode(buffer).decode("utf-8")

            results.append({
                "image": img_str,
                "label": label,
                "confidence": f"{confidence:.2f}%" if confidence else None
            })

        return render_template("result.html", results=results)

    return render_template("home.html")


if __name__ == "__main__":
    app.run(debug=True)
