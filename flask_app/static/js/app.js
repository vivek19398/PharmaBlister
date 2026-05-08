const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const modelSelect = document.getElementById("modelSelect");
const startCameraButton = document.getElementById("startCamera");
const captureButton = document.getElementById("captureFrame");
const imageUpload = document.getElementById("imageUpload");
const cameraStatus = document.getElementById("cameraStatus");
const requestStatus = document.getElementById("requestStatus");
const predictionText = document.getElementById("predictionText");
const probabilityText = document.getElementById("probabilityText");
const probabilityBar = document.getElementById("probabilityBar");
const detailsText = document.getElementById("detailsText");

const context = canvas.getContext("2d");
let stream = null;

function setStatus(message) {
  requestStatus.textContent = message;
}

function setResult(result) {
  const probability = result.prob_defective;
  const percent = Math.round(probability * 1000) / 10;

  predictionText.classList.remove("defective", "non-defective");
  predictionText.classList.remove("unknown");
  if (result.prediction === "unknown") {
    predictionText.classList.add("unknown");
  } else {
    predictionText.classList.add(result.prediction === "defective" ? "defective" : "non-defective");
  }
  predictionText.textContent = result.prediction.replace("_", " ").toUpperCase();
  probabilityText.textContent = `${percent.toFixed(1)}%`;
  probabilityBar.style.width = `${Math.max(0, Math.min(100, percent))}%`;
  if (result.prediction === "unknown") {
    detailsText.textContent = `${result.model} | low confidence ${result.confidence.toFixed(2)} below unknown threshold ${result.unknown_confidence_threshold.toFixed(2)}`;
  } else {
    detailsText.textContent = `${result.model} | confidence ${result.confidence.toFixed(2)} | threshold ${result.threshold.toFixed(2)}`;
  }
}

function setError(message) {
  predictionText.classList.remove("defective", "non-defective", "unknown");
  predictionText.textContent = "Prediction failed";
  probabilityText.textContent = "-";
  probabilityBar.style.width = "0%";
  detailsText.textContent = message;
}

async function startCamera() {
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("This page cannot access the webcam in this browser. Open http://localhost:5000 directly in Chrome or Safari.");
    }

    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
      },
      audio: false,
    });
    video.srcObject = stream;
    captureButton.disabled = false;
    cameraStatus.textContent = "Camera on";
    setStatus("Ready");
  } catch (error) {
    cameraStatus.textContent = "Camera blocked";
    if (error.name === "NotAllowedError" || error.name === "PermissionDeniedError") {
      setError("Camera permission was denied. Open http://localhost:5000 directly in Chrome or Safari, not inside an embedded preview. Also check the browser address-bar camera icon and macOS System Settings > Privacy & Security > Camera.");
    } else {
      setError(`Camera error: ${error.message}`);
    }
  }
}

function drawCurrentFrame() {
  const width = video.videoWidth || 640;
  const height = video.videoHeight || 480;
  canvas.width = width;
  canvas.height = height;
  context.drawImage(video, 0, 0, width, height);
  return canvas.toDataURL("image/jpeg", 0.92);
}

async function predictFrame() {
  if (!stream) {
    setError("Start the camera before detecting.");
    return;
  }

  const selectedModel = modelSelect.value;
  const image = drawCurrentFrame();

  captureButton.disabled = true;
  setStatus("Predicting...");

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: selectedModel, image }),
    });

    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "Prediction request failed.");
    }

    setResult(result);
    setStatus("Done");
  } catch (error) {
    setError(error.message);
    setStatus("Error");
  } finally {
    captureButton.disabled = false;
  }
}

async function predictImageData(image) {
  const selectedModel = modelSelect.value;

  setStatus("Predicting...");
  captureButton.disabled = true;

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: selectedModel, image }),
    });

    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "Prediction request failed.");
    }

    setResult(result);
    setStatus("Done");
  } catch (error) {
    setError(error.message);
    setStatus("Error");
  } finally {
    captureButton.disabled = stream ? false : true;
  }
}

function drawUploadedImage(file) {
  const reader = new FileReader();
  reader.onload = () => {
    const image = new Image();
    image.onload = () => {
      canvas.width = image.width;
      canvas.height = image.height;
      context.drawImage(image, 0, 0);
      predictImageData(canvas.toDataURL("image/jpeg", 0.92));
    };
    image.src = reader.result;
  };
  reader.readAsDataURL(file);
}

startCameraButton.addEventListener("click", startCamera);
captureButton.addEventListener("click", predictFrame);
imageUpload.addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (file) {
    drawUploadedImage(file);
  }
});
