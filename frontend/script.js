const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const predictionEl = document.getElementById("prediction");
const confidenceEl = document.getElementById("confidence");
const probabilitiesEl = document.getElementById("probabilities");
const processedImage = document.getElementById("processedImage");

const clearBtn = document.getElementById("clearBtn");
const predictBtn = document.getElementById("predictBtn");

const digitsBtn = document.getElementById("digitsBtn");
const lettersBtn = document.getElementById("lettersBtn");

const livePrediction = document.getElementById("livePrediction");
const statusEl = document.getElementById("status");

let drawing = false;
let hasDrawing = false;
let mode = "digits";

let predictionTimer = null;
let requestController = null;
let requestId = 0;

let availableModels = [];

const DEBOUNCE_DELAY = 250;

// -----------------------------
// Initialise canvas
// -----------------------------

function initialiseCanvas() {
  ctx.fillStyle = "black";

  ctx.fillRect(0, 0, canvas.width, canvas.height);

  ctx.strokeStyle = "white";
  ctx.fillStyle = "white";

  ctx.lineWidth = 18;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
}

// -----------------------------
// Get pointer coordinates
// -----------------------------

function getPosition(event) {
  const rect = canvas.getBoundingClientRect();

  return {
    x: ((event.clientX - rect.left) * canvas.width) / rect.width,

    y: ((event.clientY - rect.top) * canvas.height) / rect.height,
  };
}

// -----------------------------
// Drawing events
// -----------------------------

canvas.addEventListener("pointerdown", (event) => {
  if (drawing) return;

  event.preventDefault();

  canvas.setPointerCapture(event.pointerId);

  drawing = true;
  hasDrawing = true;

  const position = getPosition(event);

  ctx.beginPath();

  ctx.arc(position.x, position.y, ctx.lineWidth / 2, 0, Math.PI * 2);

  ctx.fill();

  ctx.beginPath();

  ctx.moveTo(position.x, position.y);

  schedulePrediction();
});

canvas.addEventListener("pointermove", (event) => {
  if (!drawing) return;

  const position = getPosition(event);

  ctx.lineTo(position.x, position.y);

  ctx.stroke();

  schedulePrediction();
});

function stopDrawing() {
  if (!drawing) return;

  drawing = false;

  ctx.closePath();

  if (livePrediction.checked) {
    clearTimeout(predictionTimer);

    predict();
  }
}

canvas.addEventListener("pointerup", stopDrawing);

canvas.addEventListener("pointercancel", stopDrawing);

canvas.addEventListener("lostpointercapture", stopDrawing);

// -----------------------------
// Debounce live predictions
// -----------------------------

function schedulePrediction() {
  clearTimeout(predictionTimer);

  // Invalidate predictions for older drawings
  requestId++;

  if (requestController) {
    requestController.abort();
  }

  if (!livePrediction.checked) return;

  predictionTimer = setTimeout(predict, DEBOUNCE_DELAY);
}

// -----------------------------
// Reset prediction UI
// -----------------------------

function resetPrediction() {
  predictionEl.textContent = "—";

  confidenceEl.textContent = "Waiting for input";

  probabilitiesEl.replaceChildren();

  processedImage.hidden = true;
  processedImage.removeAttribute("src");
}

// -----------------------------
// Clear canvas
// -----------------------------

function clearCanvas() {
  clearTimeout(predictionTimer);

  requestId++;

  if (requestController) {
    requestController.abort();
  }

  initialiseCanvas();

  hasDrawing = false;
  drawing = false;

  resetPrediction();

  statusEl.textContent = `Draw a ${
    mode === "digits" ? "digit" : "letter"
  } to begin.`;
}

clearBtn.addEventListener("click", clearCanvas);

// -----------------------------
// Switch recognition mode
// -----------------------------

function changeMode(newMode) {
  mode = newMode;

  digitsBtn.classList.toggle("active", mode === "digits");

  lettersBtn.classList.toggle("active", mode === "letters");

  clearCanvas();
}

digitsBtn.addEventListener("click", () => changeMode("digits"));

lettersBtn.addEventListener("click", () => changeMode("letters"));

// -----------------------------
// Display model probabilities
// -----------------------------

function renderProbabilities(probabilities) {
  probabilitiesEl.replaceChildren();

  probabilities.slice(0, 5).forEach((item) => {
    const row = document.createElement("div");
    row.className = "probability-row";

    const label = document.createElement("span");
    label.textContent = item.character;

    const track = document.createElement("div");
    track.className = "bar-track";

    const fill = document.createElement("div");
    fill.className = "bar-fill";

    fill.style.width = `${Math.min(100, Math.max(0, item.probability))}%`;

    track.appendChild(fill);

    const percentage = document.createElement("span");

    percentage.className = "percentage";

    percentage.textContent = `${item.probability.toFixed(2)}%`;

    row.append(label, track, percentage);

    probabilitiesEl.appendChild(row);
  });
}

// -----------------------------
// Send image to FastAPI
// -----------------------------

async function predict() {
  clearTimeout(predictionTimer);

  if (!hasDrawing) return;

  if (!availableModels.includes(mode)) {
    statusEl.textContent = `${mode} model is not available. Train it first.`;

    return;
  }

  if (requestController) {
    requestController.abort();
  }

  const currentId = ++requestId;

  requestController = new AbortController();

  const image = canvas.toDataURL("image/png");

  statusEl.textContent = "Predicting...";

  try {
    const response = await fetch("/api/predict", {
      method: "POST",

      headers: {
        "Content-Type": "application/json",
      },

      body: JSON.stringify({
        image: image,
        mode: mode,
      }),

      signal: requestController.signal,
    });

    const data = await response.json();

    if (currentId !== requestId) return;

    if (!response.ok) {
      throw new Error(
        typeof data.detail === "string" ? data.detail : "Prediction failed",
      );
    }

    predictionEl.textContent = data.prediction;

    confidenceEl.textContent = `${data.confidence.toFixed(2)}% confidence`;

    renderProbabilities(data.probabilities);

    processedImage.src = data.processed_image;
    processedImage.hidden = false;

    statusEl.textContent =
      data.confidence < 60
        ? "Low confidence. Try drawing more clearly."
        : "Prediction complete.";
  } catch (error) {
    if (error.name === "AbortError") return;

    if (currentId !== requestId) return;

    statusEl.textContent = error.message;

    resetPrediction();
  }
}

predictBtn.addEventListener("click", predict);

livePrediction.addEventListener("change", () => {
  clearTimeout(predictionTimer);

  if (livePrediction.checked && hasDrawing) {
    predict();
  } else {
    requestId++;

    if (requestController) {
      requestController.abort();
    }

    statusEl.textContent = "Live prediction disabled.";
  }
});

// -----------------------------
// Check backend availability
// -----------------------------

async function checkHealth() {
  try {
    const response = await fetch("/api/health");

    if (!response.ok) {
      throw new Error("Backend unavailable");
    }

    const data = await response.json();

    availableModels = data.available_models;

    digitsBtn.disabled = !availableModels.includes("digits");

    lettersBtn.disabled = !availableModels.includes("letters");

    if (availableModels.length === 0) {
      statusEl.textContent = "No trained models found.";

      return;
    }

    if (!availableModels.includes(mode)) {
      changeMode(availableModels[0]);
    }

    statusEl.textContent = "Model ready. Start drawing.";
  } catch (error) {
    statusEl.textContent = "Unable to connect to backend.";
  }
}

initialiseCanvas();
checkHealth();
