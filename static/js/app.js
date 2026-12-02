const canvas = document.getElementById("drawing-canvas");
const context = canvas.getContext("2d");
const clearButton = document.getElementById("clear-button");
const predictButton = document.getElementById("predict-button");
const statusMessage = document.getElementById("status-message");
const predictedNumber = document.getElementById("predicted-number");
const predictionCopy = document.getElementById("prediction-copy");
const confidenceList = document.getElementById("confidence-list");
const toggleSequence = document.getElementById("toggle-sequence");
const toggleHybrid = document.getElementById("toggle-hybrid");
const toggleCnn = document.getElementById("toggle-cnn");

let drawing = false;
let hasInk = false;
let selectedModel = "sequence";

function updateToggle(model) {
    selectedModel = model;
    [toggleSequence, toggleHybrid, toggleCnn].forEach((button) => {
        const isSelected = button.dataset.model === model;
        button.classList.toggle("active", isSelected);
        button.setAttribute("aria-checked", String(isSelected));
    });
}

if (toggleSequence && toggleHybrid && toggleCnn) {
    toggleSequence.addEventListener("click", () => updateToggle("sequence"));
    toggleHybrid.addEventListener("click", () => updateToggle("hybrid"));
    toggleCnn.addEventListener("click", () => updateToggle("cnn"));
}

function paintBackground() {
    context.fillStyle = "#090c12";
    context.fillRect(0, 0, canvas.width, canvas.height);
}

function getCanvasPoint(event) {
    const bounds = canvas.getBoundingClientRect();
    return {
        x: (event.clientX - bounds.left) * (canvas.width / bounds.width),
        y: (event.clientY - bounds.top) * (canvas.height / bounds.height),
    };
}

function startDrawing(event) {
    event.preventDefault();
    drawing = true;
    hasInk = true;
    canvas.setPointerCapture(event.pointerId);

    const point = getCanvasPoint(event);
    context.beginPath();
    context.arc(point.x, point.y, 10, 0, Math.PI * 2);
    context.fillStyle = "#ffffff";
    context.fill();
}

function continueDrawing(event) {
    if (!drawing) {
        return;
    }

    event.preventDefault();
    const point = getCanvasPoint(event);
    context.lineWidth = 20;
    context.lineCap = "round";
    context.lineJoin = "round";
    context.strokeStyle = "#ffffff";
    context.lineTo(point.x, point.y);
    context.stroke();
    context.beginPath();
    context.moveTo(point.x, point.y);
}

function stopDrawing(event) {
    drawing = false;
    if (canvas.hasPointerCapture(event.pointerId)) {
        canvas.releasePointerCapture(event.pointerId);
    }
    context.beginPath();
}

function resetResult() {
    predictedNumber.textContent = "?";
    predictionCopy.textContent = "Your prediction will appear here.";
    confidenceList.replaceChildren();
}

function clearCanvas() {
    paintBackground();
    hasInk = false;
    resetResult();
    statusMessage.textContent = "Canvas cleared. Write a number.";
}

function makeBlob() {
    return new Promise((resolve, reject) => {
        canvas.toBlob((blob) => {
            if (blob) {
                resolve(blob);
            } else {
                reject(new Error("Could not prepare the drawing image."));
            }
        }, "image/png");
    });
}

function showProbabilities(digitResults) {
    confidenceList.replaceChildren();

    digitResults.forEach((result, index) => {
        const group = document.createElement("section");
        group.className = "digit-confidence";

        const heading = document.createElement("h3");
        heading.className = "digit-confidence-heading";
        heading.textContent =
            "Position " + (index + 1) + " · predicted " + result.digit +
            " (" + (result.confidence * 100).toFixed(1) + "%)";
        group.appendChild(heading);

        const rankedProbabilities = result.probabilities
            .map((probability, digit) => ({ digit, probability }))
            .sort((first, second) => second.probability - first.probability)
            .slice(0, 3);

        rankedProbabilities.forEach(({ digit, probability }) => {
            const row = document.createElement("div");
            row.className = "probability-row";

            if (digit === result.digit) {
                row.classList.add("is-top");
            }

            const digitLabel = document.createElement("span");
            digitLabel.className = "probability-digit";
            digitLabel.textContent = String(digit);

            const track = document.createElement("div");
            track.className = "probability-track";
            track.setAttribute("aria-label", "Digit " + digit + " probability");

            const fill = document.createElement("div");
            fill.className = "probability-fill";
            fill.style.width = (probability * 100).toFixed(1) + "%";
            track.appendChild(fill);

            const value = document.createElement("span");
            value.className = "probability-value";
            value.textContent = (probability * 100).toFixed(1) + "%";

            row.append(digitLabel, track, value);
            group.appendChild(row);
        });

        confidenceList.appendChild(group);
    });
}

async function predictNumber() {
    if (!hasInk) {
        statusMessage.textContent = "Write at least one digit first.";
        return;
    }

    predictButton.disabled = true;
    statusMessage.textContent = "Recognizing your drawing…";

    try {
        const imageBlob = await makeBlob();
        const formData = new FormData();
        formData.append("image", imageBlob, "drawing.png");
        formData.append("model", selectedModel);

        const response = await fetch("/predict", {
            method: "POST",
            body: formData,
        });
        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error || "Prediction failed.");
        }

        predictedNumber.textContent = result.prediction;
        const modelLabel = result.model === "sequence"
            ? "Sequence Reader"
            : result.model === "hybrid"
                ? "CNN+SVM"
                : "CNN";
        const digitCount = result.digits.length;
        const digitLabel = digitCount === 1 ? "digit" : "digits";
        predictionCopy.textContent =
            digitCount + " " + digitLabel + " recognized with " + modelLabel + ".";
        showProbabilities(result.digits);
        statusMessage.textContent =
            "Recognized " + digitCount + " " + digitLabel + " (" + modelLabel + "). Write again or clear the canvas.";
    } catch (error) {
        statusMessage.textContent = error.message || "Could not reach the prediction server.";
    } finally {
        predictButton.disabled = false;
    }
}

paintBackground();
canvas.addEventListener("pointerdown", startDrawing);
canvas.addEventListener("pointermove", continueDrawing);
canvas.addEventListener("pointerup", stopDrawing);
canvas.addEventListener("pointercancel", stopDrawing);
clearButton.addEventListener("click", clearCanvas);
predictButton.addEventListener("click", predictNumber);
