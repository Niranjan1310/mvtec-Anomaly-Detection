const form = document.getElementById("inspect-form");
const imageInput = document.getElementById("image-input");
const dropZone = document.getElementById("drop-zone");
const fileLabel = document.getElementById("file-label");
const categorySelect = document.getElementById("category-select");
const modelSelect = document.getElementById("model-select");
const submitBtn = document.getElementById("submit-btn");
const statusMsg = document.getElementById("status-msg");

const verdictBadge = document.getElementById("verdict-badge");
const scoreValue = document.getElementById("score-value");
const thresholdValue = document.getElementById("threshold-value");
const modelMeta = document.getElementById("model-meta");

const inputPreview = document.getElementById("input-preview");
const inputPlaceholder = document.getElementById("input-placeholder");
const overlayPreview = document.getElementById("overlay-preview");
const overlayPlaceholder = document.getElementById("overlay-placeholder");

let selectedFile = null;
let previewObjectUrl = null;

function setStatus(message, isError = false) {
  statusMsg.textContent = message;
  statusMsg.classList.toggle("error", isError);
}

function showInputFile(file) {
  selectedFile = file;
  fileLabel.textContent = file.name;

  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
  }
  previewObjectUrl = URL.createObjectURL(file);
  inputPreview.src = previewObjectUrl;
  inputPreview.hidden = false;
  inputPlaceholder.hidden = true;

  overlayPreview.hidden = true;
  overlayPlaceholder.hidden = false;
  verdictBadge.textContent = "Ready";
  verdictBadge.className = "badge badge-neutral";
  scoreValue.textContent = "--";
  thresholdValue.textContent = "--";
  modelMeta.textContent = "--";
  setStatus("");
}

async function loadOptions() {
  try {
    const res = await fetch("/api/options");
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const data = await res.json();

    categorySelect.innerHTML = "";
    for (const cat of data.categories) {
      const opt = document.createElement("option");
      opt.value = cat;
      opt.textContent = cat;
      categorySelect.appendChild(opt);
    }
    categorySelect.value = data.default_category;

    modelSelect.innerHTML = "";
    for (const m of data.models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.label;
      modelSelect.appendChild(opt);
    }
    modelSelect.value = data.default_model;
  } catch (err) {
    setStatus(`Failed to load options from server: ${err.message}`, true);
  }
}

async function runInspection(event) {
  event.preventDefault();
  if (!selectedFile) {
    setStatus("Please select or drop an image first.", true);
    return;
  }

  const formData = new FormData();
  formData.append("file", selectedFile);
  formData.append("category", categorySelect.value);
  formData.append("model", modelSelect.value);

  submitBtn.disabled = true;
  setStatus("Running inspection...");

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });
    const payload = await res.json();
    if (!res.ok) {
      throw new Error(payload.detail || `Request failed (${res.status})`);
    }

    const isDefective = payload.verdict.toLowerCase() === "defective";
    verdictBadge.textContent = payload.verdict.toUpperCase();
    verdictBadge.className = `badge ${isDefective ? "badge-defective" : "badge-normal"}`;
    scoreValue.textContent = payload.score.toFixed(6);
    thresholdValue.textContent = payload.threshold.toFixed(6);
    modelMeta.textContent = `${payload.model_label} / ${payload.category}`;

    overlayPreview.src = payload.overlay_image;
    overlayPreview.hidden = false;
    overlayPlaceholder.hidden = true;
    setStatus("Inspection complete.");
  } catch (err) {
    setStatus(`Error: ${err.message}`, true);
  } finally {
    submitBtn.disabled = false;
  }
}

imageInput.addEventListener("change", () => {
  if (imageInput.files && imageInput.files[0]) {
    showInputFile(imageInput.files[0]);
  }
});

dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("drag-active");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("drag-active");
});

dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("drag-active");
  const file = event.dataTransfer && event.dataTransfer.files[0];
  if (file) {
    showInputFile(file);
  }
});

form.addEventListener("submit", runInspection);
document.addEventListener("DOMContentLoaded", loadOptions);
