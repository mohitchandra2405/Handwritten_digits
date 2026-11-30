import logging
from pathlib import Path

import joblib
import numpy as np
import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

from model import DigitCNN

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
CNN_MODEL_PATH = ARTIFACTS_DIR / "digit_cnn.pth"
SVM_MODEL_PATH = ARTIFACTS_DIR / "digit_svm.joblib"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024

# Initialize CNN
cnn_model = DigitCNN().to(DEVICE)
cnn_ready = False

if CNN_MODEL_PATH.is_file():
    try:
        weights = torch.load(CNN_MODEL_PATH, map_location=DEVICE, weights_only=True)
        cnn_model.load_state_dict(weights)
        cnn_model.eval()
        cnn_ready = True
        logger.info(f"Loaded CNN model weights from {CNN_MODEL_PATH}")
    except Exception as e:
        logger.error(f"Failed to load CNN weights: {e}")
else:
    logger.warning(f"CNN model weights not found at {CNN_MODEL_PATH}. Run train.py first.")

# Initialize Hybrid SVM
svm_model = None
svm_ready = False

if SVM_MODEL_PATH.is_file():
    try:
        svm_model = joblib.load(SVM_MODEL_PATH)
        svm_ready = True
        logger.info(f"Loaded Hybrid SVM model from {SVM_MODEL_PATH}")
    except Exception as e:
        logger.error(f"Failed to load SVM model: {e}")
else:
    logger.warning(
        f"Hybrid SVM model not found at {SVM_MODEL_PATH}. Hybrid mode will fallback to CNN."
    )


def prepare_drawing(image: Image.Image) -> torch.Tensor:
    """Convert a black-background, white-stroke drawing into a MNIST-style tensor."""
    grayscale = image.convert("L")
    pixels = np.asarray(grayscale)
    rows, columns = np.where(pixels > 20)

    if len(columns) == 0:
        raise ValueError("Draw a digit before predicting.")

    left = int(columns.min())
    right = int(columns.max()) + 1
    top = int(rows.min())
    bottom = int(rows.max()) + 1
    digit = grayscale.crop((left, top, right, bottom))

    width, height = digit.size
    scale = 20.0 / max(width, height)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    digit = digit.resize(
        (resized_width, resized_height),
        Image.Resampling.LANCZOS,
    )

    canvas = Image.new("L", (28, 28), color=0)
    offset_x = (28 - resized_width) // 2
    offset_y = (28 - resized_height) // 2
    canvas.paste(digit, (offset_x, offset_y))

    tensor_pixels = np.array(canvas, dtype=np.float32, copy=True) / 255.0
    return torch.from_numpy(tensor_pixels).unsqueeze(0).unsqueeze(0)


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/predict")
def predict():
    if not cnn_ready:
        return jsonify(
            error="No trained CNN found. Run train.py first to create artifacts/digit_cnn.pth."
        ), 503

    # Check requested model ("cnn" or "hybrid", default "hybrid")
    requested_model = request.form.get("model", "hybrid").strip().lower()
    if requested_model not in ("cnn", "hybrid"):
        requested_model = "hybrid"

    used_model = requested_model
    if used_model == "hybrid" and not svm_ready:
        logger.warning("Hybrid SVM not ready/available; falling back to CNN.")
        used_model = "cnn"

    uploaded_image = request.files.get("image")
    if uploaded_image is None:
        return jsonify(error="The drawing image was not received."), 400

    try:
        with Image.open(uploaded_image.stream) as image:
            input_tensor = prepare_drawing(image)
    except (UnidentifiedImageError, OSError):
        return jsonify(error="Could not read the drawing image."), 400
    except ValueError as error:
        return jsonify(error=str(error)), 400

    input_tensor = input_tensor.to(DEVICE)

    if used_model == "hybrid":
        # Feature extraction via CNN -> classification via SVM
        with torch.inference_mode():
            features = cnn_model.extract_features(input_tensor).cpu().numpy()

        probs_raw = svm_model.predict_proba(features)[0]

        # Order probabilities by svm_model.classes_ so index i = digit i
        probability_values = [0.0] * 10
        for class_idx, class_label in enumerate(svm_model.classes_):
            label_int = int(class_label)
            if 0 <= label_int < 10:
                probability_values[label_int] = float(probs_raw[class_idx])

        digit = int(np.argmax(probability_values))
        confidence = float(probability_values[digit])
    else:
        # Standard CNN inference
        with torch.inference_mode():
            scores = cnn_model(input_tensor)
            probabilities = torch.softmax(scores, dim=1)[0]
            digit = int(probabilities.argmax().item())

        probability_values = [float(value) for value in probabilities.cpu().tolist()]
        confidence = float(probability_values[digit])

    return jsonify(
        digit=digit,
        confidence=confidence,
        probabilities=probability_values,
        model=used_model,
    )


if __name__ == "__main__":
    print(f"Server starting on {DEVICE}...")
    print(f"CNN ready: {cnn_ready}")
    print(f"Hybrid SVM ready: {svm_ready}")
    print("Open http://127.0.0.1:5000 on this computer.")
    app.run(host="0.0.0.0", port=5000, debug=False)
