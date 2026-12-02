import logging
from pathlib import Path

import joblib
import numpy as np
import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

from model import DigitCNN, DigitSequenceRecognizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
CNN_MODEL_PATH = ARTIFACTS_DIR / "digit_cnn.pth"
SVM_MODEL_PATH = ARTIFACTS_DIR / "digit_svm.joblib"
SEQUENCE_MODEL_PATH = ARTIFACTS_DIR / "digit_sequence.pth"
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

# Initialize the variable-length sequence reader.
sequence_model = DigitSequenceRecognizer().to(DEVICE)
sequence_ready = False

if SEQUENCE_MODEL_PATH.is_file():
    try:
        weights = torch.load(SEQUENCE_MODEL_PATH, map_location=DEVICE, weights_only=True)
        sequence_model.load_state_dict(weights)
        sequence_model.eval()
        sequence_ready = True
        logger.info(f"Loaded sequence model weights from {SEQUENCE_MODEL_PATH}")
    except Exception as e:
        logger.error(f"Failed to load sequence model weights: {e}")
else:
    logger.warning(
        f"Sequence model weights not found at {SEQUENCE_MODEL_PATH}. "
        "Run train_sequence.py to enable continuous number recognition."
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


def prepare_sequence(image: Image.Image) -> torch.Tensor:
    """Resize a complete handwritten number while preserving its aspect ratio."""
    grayscale = image.convert("L")
    pixels = np.asarray(grayscale)
    rows, columns = np.where(pixels > 20)

    if len(columns) == 0:
        raise ValueError("Write at least one digit before predicting.")

    left = int(columns.min())
    right = int(columns.max()) + 1
    top = int(rows.min())
    bottom = int(rows.max()) + 1
    number = grayscale.crop((left, top, right, bottom))

    target_height = 32
    width, height = number.size
    resized_width = max(4, round(width * target_height / max(1, height)))
    number = number.resize((resized_width, target_height), Image.Resampling.LANCZOS)

    padded_width = ((resized_width + 3) // 4) * 4
    canvas = Image.new("L", (padded_width, target_height), color=0)
    canvas.paste(number, (0, 0))
    tensor_pixels = np.array(canvas, dtype=np.float32, copy=True) / 255.0
    return torch.from_numpy(tensor_pixels).unsqueeze(0).unsqueeze(0)


def decode_sequence(logits: torch.Tensor, input_length: int) -> list[dict]:
    """Greedily decode CTC output and estimate confidence for each emitted digit."""
    frame_probabilities = torch.softmax(logits[0, :input_length], dim=-1)
    frame_classes = frame_probabilities.argmax(dim=-1).tolist()
    blank_index = DigitSequenceRecognizer.BLANK_INDEX
    results = []
    active_class = None
    active_frames = []

    def append_active_digit():
        if active_class is None or not active_frames:
            return
        mean_probabilities = frame_probabilities[active_frames].mean(dim=0).cpu().tolist()
        results.append(
            {
                "digit": int(active_class),
                "confidence": float(mean_probabilities[active_class]),
                "probabilities": [float(value) for value in mean_probabilities[:10]],
            }
        )

    previous_class = blank_index
    for frame_index, class_index in enumerate(frame_classes):
        if class_index == blank_index:
            append_active_digit()
            active_class = None
            active_frames = []
            previous_class = blank_index
            continue

        if class_index != previous_class:
            append_active_digit()
            active_class = int(class_index)
            active_frames = [frame_index]
        else:
            active_frames.append(frame_index)
        previous_class = int(class_index)

    append_active_digit()
    return results


def split_digit_images(image: Image.Image) -> list[Image.Image]:
    """Split a left-to-right handwritten number at clear vertical gaps."""
    grayscale = image.convert("L")
    ink = np.asarray(grayscale) > 20
    rows, columns = np.where(ink)

    if len(columns) == 0:
        raise ValueError("Draw at least one digit before predicting.")

    left = int(columns.min())
    right = int(columns.max()) + 1
    top = int(rows.min())
    bottom = int(rows.max()) + 1
    column_has_ink = ink[top:bottom, left:right].any(axis=0)
    active_columns = np.flatnonzero(column_has_ink)

    # A short blank run can occur inside a single handwritten digit. Require
    # several empty columns so only deliberate spaces divide adjacent digits.
    minimum_gap = max(5, round(grayscale.width * 0.015))
    gap_positions = np.flatnonzero(np.diff(active_columns) > minimum_gap)
    column_groups = np.split(active_columns, gap_positions + 1)

    minimum_height = max(12, round((bottom - top) * 0.18))
    minimum_area = max(20, round(int(ink.sum()) * 0.002))
    digit_images = []

    def split_at_valleys(segment_mask: np.ndarray, segment_left: int) -> list[tuple[int, int]]:
        """Find a deep vertical ink valley when adjacent digits touch."""
        segment_rows, segment_columns = np.where(segment_mask)
        segment_height = int(segment_rows.max()) - int(segment_rows.min()) + 1
        segment_width = int(segment_columns.max()) - int(segment_columns.min()) + 1
        minimum_child_width = max(10, round(segment_height * 0.16))

        if segment_width < 2 * minimum_child_width:
            return [(segment_left, segment_left + segment_mask.shape[1])]

        projection = segment_mask.sum(axis=0).astype(np.float32)
        smoothing_width = max(3, round(segment_height * 0.025))
        smoothed = np.convolve(
            projection,
            np.ones(smoothing_width, dtype=np.float32) / smoothing_width,
            mode="same",
        )
        first_cut = minimum_child_width
        last_cut = len(smoothed) - minimum_child_width
        if first_cut >= last_cut:
            return [(segment_left, segment_left + segment_mask.shape[1])]

        cut = first_cut + int(np.argmin(smoothed[first_cut:last_cut]))
        valley = float(smoothed[cut])
        left_peak = float(smoothed[:cut].max())
        right_peak = float(smoothed[cut:].max())
        reference_peak = min(left_peak, right_peak)

        # A single 0 or 8 can have a shallow center valley; split only when
        # both sides rise sharply around the candidate boundary.
        if reference_peak <= 0 or valley / reference_peak > 0.18:
            return [(segment_left, segment_left + segment_mask.shape[1])]

        cut_x = segment_left + cut
        left_mask = segment_mask[:, :cut]
        right_mask = segment_mask[:, cut:]
        return (
            split_at_valleys(left_mask, segment_left)
            + split_at_valleys(right_mask, cut_x)
        )

    for group in column_groups:
        segment_left = left + int(group[0])
        segment_right = left + int(group[-1]) + 1
        segment = ink[top:bottom, segment_left:segment_right]
        segment_rows, segment_columns = np.where(segment)

        if segment.sum() < minimum_area or len(segment_rows) < minimum_height:
            continue

        for digit_left, digit_right in split_at_valleys(segment, segment_left):
            digit_mask = ink[top:bottom, digit_left:digit_right]
            digit_rows, digit_columns = np.where(digit_mask)
            if not len(digit_columns):
                continue

            digit_top = top + int(digit_rows.min())
            digit_bottom = top + int(digit_rows.max()) + 1
            digit_images.append(
                grayscale.crop((digit_left, digit_top, digit_right, digit_bottom))
            )

    if not digit_images:
        raise ValueError("Draw at least one clear digit before predicting.")

    return digit_images


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/predict")
def predict():
    requested_model = request.form.get("model", "sequence").strip().lower()
    if requested_model not in ("sequence", "cnn", "hybrid"):
        requested_model = "sequence"

    if requested_model == "sequence" and not sequence_ready:
        return jsonify(
            error="The sequence reader is not trained yet. Run train_sequence.py first."
        ), 503
    if requested_model in ("cnn", "hybrid") and not cnn_ready:
        return jsonify(
            error="No trained CNN found. Run train.py first to create artifacts/digit_cnn.pth."
        ), 503

    used_model = requested_model
    if used_model == "hybrid" and not svm_ready:
        logger.warning("Hybrid SVM not ready/available; falling back to CNN.")
        used_model = "cnn"

    uploaded_image = request.files.get("image")
    if uploaded_image is None:
        return jsonify(error="The drawing image was not received."), 400

    try:
        with Image.open(uploaded_image.stream) as image:
            if used_model == "sequence":
                sequence_tensor = prepare_sequence(image)
            else:
                digit_images = split_digit_images(image)
                input_batch = torch.cat(
                    [prepare_drawing(digit_image) for digit_image in digit_images],
                    dim=0,
                )
    except (UnidentifiedImageError, OSError):
        return jsonify(error="Could not read the drawing image."), 400
    except ValueError as error:
        return jsonify(error=str(error)), 400

    if used_model == "sequence":
        sequence_tensor = sequence_tensor.to(DEVICE)
        input_length = sequence_tensor.shape[-1] // 4
        with torch.inference_mode():
            logits = sequence_model(
                sequence_tensor,
                torch.tensor([input_length], dtype=torch.long),
            )
        digit_results = decode_sequence(logits, input_length)
        if not digit_results:
            return jsonify(
                error="No digits were detected. Try writing larger, clearer digits."
            ), 422

        return jsonify(
            prediction="".join(str(result["digit"]) for result in digit_results),
            digits=digit_results,
            model=used_model,
        )

    input_batch = input_batch.to(DEVICE)

    if used_model == "hybrid":
        # Feature extraction via CNN -> classification via SVM, once per digit.
        with torch.inference_mode():
            features = cnn_model.extract_features(input_batch).cpu().numpy()

        probs_by_digit = svm_model.predict_proba(features)

        # Order probabilities by svm_model.classes_ so index i = digit i.
        probability_rows = []
        for raw_probabilities in probs_by_digit:
            probability_values = [0.0] * 10
            for class_idx, class_label in enumerate(svm_model.classes_):
                label_int = int(class_label)
                if 0 <= label_int < 10:
                    probability_values[label_int] = float(raw_probabilities[class_idx])
            probability_rows.append(probability_values)
    else:
        # Standard CNN inference, batched across every segmented digit.
        with torch.inference_mode():
            scores = cnn_model(input_batch)
            probabilities = torch.softmax(scores, dim=1).cpu().tolist()

        probability_rows = [
            [float(value) for value in row]
            for row in probabilities
        ]

    digit_results = []
    for probability_values in probability_rows:
        digit = int(np.argmax(probability_values))
        digit_results.append(
            {
                "digit": digit,
                "confidence": float(probability_values[digit]),
                "probabilities": probability_values,
            }
        )

    response = {
        "prediction": "".join(str(result["digit"]) for result in digit_results),
        "digits": digit_results,
        "model": used_model,
    }

    # Keep the original single-digit response fields for existing API clients.
    if len(digit_results) == 1:
        response.update(digit_results[0])

    return jsonify(response)


if __name__ == "__main__":
    print(f"Server starting on {DEVICE}...")
    print(f"CNN ready: {cnn_ready}")
    print(f"Hybrid SVM ready: {svm_ready}")
    print(f"Sequence reader ready: {sequence_ready}")
    print("Open http://127.0.0.1:5000 on this computer.")
    app.run(host="0.0.0.0", port=5000, debug=False)
