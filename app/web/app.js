(() => {
  const healthDot = document.getElementById("healthDot");
  const healthText = document.getElementById("healthText");
  const tabImage = document.getElementById("tabImage");
  const tabVideo = document.getElementById("tabVideo");
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const dropzoneTitle = document.getElementById("dropzoneTitle");
  const dropzoneHint = document.getElementById("dropzoneHint");
  const fileName = document.getElementById("fileName");
  const confSlider = document.getElementById("confSlider");
  const confValue = document.getElementById("confValue");
  const strideGroup = document.getElementById("strideGroup");
  const strideSelect = document.getElementById("strideSelect");
  const runBtn = document.getElementById("runBtn");
  const clearBtn = document.getElementById("clearBtn");
  const errorBox = document.getElementById("errorBox");
  const placeholder = document.getElementById("placeholder");
  const overlayCanvas = document.getElementById("overlayCanvas");
  const resultVideo = document.getElementById("resultVideo");
  const loadingOverlay = document.getElementById("loadingOverlay");
  const loadingText = document.getElementById("loadingText");
  const viewToggles = document.getElementById("viewToggles");
  const showServerImg = document.getElementById("showServerImg");
  const downloadLink = document.getElementById("downloadLink");
  const metricCount = document.getElementById("metricCount");
  const metricLatency = document.getElementById("metricLatency");
  const metricModel = document.getElementById("metricModel");
  const jsonCount = document.getElementById("jsonCount");
  const jsonOutput = document.getElementById("jsonOutput");

  let mode = "image";
  let selectedFile = null;
  let lastImageResult = null;
  let originalImageEl = null;
  let serverAnnotatedEl = null;
  let lastVideoResult = null;

  async function checkHealth() {
    try {
      const resp = await fetch("/health");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      if (data.ready) {
        healthDot.className = "dot ready";
        healthText.textContent = `${data.model} v${data.version} · Ready`;
        metricModel.textContent = `${data.model} (${data.version})`;
      } else {
        healthDot.className = "dot error";
        healthText.textContent = "Model not loaded";
      }
    } catch (err) {
      healthDot.className = "dot error";
      healthText.textContent = "API unreachable";
    }
  }

  function showError(msg) {
    errorBox.textContent = msg;
    errorBox.classList.remove("hidden");
  }

  function clearError() {
    errorBox.textContent = "";
    errorBox.classList.add("hidden");
  }

  function setMode(nextMode) {
    mode = nextMode;
    tabImage.classList.toggle("active", mode === "image");
    tabVideo.classList.toggle("active", mode === "video");
    strideGroup.classList.toggle("hidden", mode !== "video");
    fileInput.accept = mode === "image" ? "image/*" : "video/*";
    dropzoneTitle.textContent =
      mode === "image"
        ? "Drop a marine image here, or click to browse"
        : "Drop a video clip (≤ 20s) here, or click to browse";
    dropzoneHint.textContent =
      mode === "image"
        ? "JPG, PNG, BMP, WEBP · Max 20 MB"
        : "MP4, AVI, MOV, MKV, WEBM · Max 20s / 100 MB";
    clearOutput();
    selectedFile = null;
    fileName.textContent = "";
    runBtn.disabled = true;
    clearError();
  }

  function clearOutput() {
    placeholder.classList.remove("hidden");
    overlayCanvas.classList.add("hidden");
    resultVideo.classList.add("hidden");
    resultVideo.removeAttribute("src");
    viewToggles.classList.add("hidden");
    metricCount.textContent = "—";
    metricLatency.textContent = "—";
    jsonCount.textContent = "0";
    jsonOutput.textContent = "[]";
    lastImageResult = null;
    lastVideoResult = null;
  }

  function setFile(file) {
    if (!file) return;
    selectedFile = file;
    fileName.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
    runBtn.disabled = false;
    clearError();
  }

  function drawClientBoxes() {
    if (!lastImageResult || !originalImageEl) return;
    const threshold = parseFloat(confSlider.value);
    const ctx = overlayCanvas.getContext("2d");

    if (showServerImg.checked && serverAnnotatedEl) {
      overlayCanvas.width = serverAnnotatedEl.naturalWidth;
      overlayCanvas.height = serverAnnotatedEl.naturalHeight;
      ctx.drawImage(serverAnnotatedEl, 0, 0);
      const boxes = lastImageResult.boxes;
      metricCount.textContent = `${boxes.length} (server @ ${lastImageResult.conf_threshold})`;
      jsonCount.textContent = boxes.length;
      jsonOutput.textContent = JSON.stringify(boxes, null, 2);
      return;
    }

    overlayCanvas.width = originalImageEl.naturalWidth;
    overlayCanvas.height = originalImageEl.naturalHeight;
    ctx.drawImage(originalImageEl, 0, 0);

    const filtered = lastImageResult.boxes.filter((b) => b.score >= threshold);
    ctx.lineWidth = Math.max(2, Math.round(overlayCanvas.width / 320));
    ctx.font = "bold 13px Inter, sans-serif";

    for (const box of filtered) {
      const w = box.x2 - box.x1;
      const h = box.y2 - box.y1;
      ctx.strokeStyle = "#18c29c";
      ctx.strokeRect(box.x1, box.y1, w, h);

      const label = `obstacle ${(box.score * 100).toFixed(0)}%`;
      const tw = ctx.measureText(label).width;
      const ty = Math.max(18, box.y1 - 4);
      ctx.fillStyle = "#18c29c";
      ctx.fillRect(box.x1, ty - 14, tw + 8, 17);
      ctx.fillStyle = "#06141a";
      ctx.fillText(label, box.x1 + 4, ty - 1);
    }

    metricCount.textContent = filtered.length;
    jsonCount.textContent = filtered.length;
    jsonOutput.textContent = JSON.stringify(filtered, null, 2);
  }

  async function runDetection() {
    if (!selectedFile) return;
    clearError();
    loadingOverlay.classList.remove("hidden");
    loadingText.textContent =
      mode === "image"
        ? "Running ONNX inference on CPU..."
        : "Processing video frames on CPU (may take a few seconds)...";
    runBtn.disabled = true;

    const formData = new FormData();
    formData.append("file", selectedFile);
    // Request a low floor for images so dragging the confidence slider filters smoothly in real time
    const requestConf = mode === "image" ? "0.05" : confSlider.value;
    formData.append("conf", requestConf);
    if (mode === "video") {
      formData.append("frame_stride", strideSelect.value);
    }

    const endpoint = mode === "image" ? "/detect" : "/detect/video";
    try {
      const resp = await fetch(endpoint, { method: "POST", body: formData });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(data.detail || `Request failed with HTTP ${resp.status}`);
      }

      placeholder.classList.add("hidden");
      if (mode === "image") {
        lastImageResult = data;
        metricLatency.textContent = `${data.inference_ms.toFixed(1)} ms`;
        metricModel.textContent = `${data.model} (${data.version})`;

        // Load original uploaded image + server annotated PNG
        const origUrl = URL.createObjectURL(selectedFile);
        const origImg = new Image();
        const serverImg = new Image();
        const serverUrl = `data:${data.annotated_image_mime};base64,${data.annotated_image_base64}`;

        await Promise.all([
          new Promise((res, rej) => {
            origImg.onload = res;
            origImg.onerror = rej;
            origImg.src = origUrl;
          }),
          new Promise((res, rej) => {
            serverImg.onload = res;
            serverImg.onerror = rej;
            serverImg.src = serverUrl;
          }),
        ]);

        originalImageEl = origImg;
        serverAnnotatedEl = serverImg;
        showServerImg.checked = false;
        overlayCanvas.classList.remove("hidden");
        resultVideo.classList.add("hidden");
        viewToggles.classList.remove("hidden");
        downloadLink.href = serverUrl;
        downloadLink.download = `annotated_${selectedFile.name.replace(/\.[^.]+$/, "")}.png`;
        drawClientBoxes();
      } else {
        lastVideoResult = data;
        const vidUrl = `data:${data.annotated_video_mime};base64,${data.annotated_video_base64}`;
        resultVideo.src = vidUrl;
        resultVideo.classList.remove("hidden");
        overlayCanvas.classList.add("hidden");
        viewToggles.classList.remove("hidden");
        downloadLink.href = vidUrl;
        downloadLink.download = `annotated_${selectedFile.name.replace(/\.[^.]+$/, "")}.mp4`;

        const totalBoxes = data.frames.reduce((acc, f) => acc + f.num_detections, 0);
        metricCount.textContent = `${totalBoxes} across ${data.frames_processed} frames`;
        metricLatency.textContent = `${data.avg_ms_per_frame.toFixed(1)} ms/frame`;
        metricModel.textContent = `${data.model} (${data.version})`;
        jsonCount.textContent = `${data.frames_processed} frames`;
        jsonOutput.textContent = JSON.stringify(data.frames.slice(0, 20), null, 2);
      }
    } catch (err) {
      showError(err.message || "Unexpected error while calling detection API.");
    } finally {
      loadingOverlay.classList.add("hidden");
      runBtn.disabled = !selectedFile;
    }
  }

  // Event bindings
  tabImage.addEventListener("click", () => setMode("image"));
  tabVideo.addEventListener("click", () => setMode("video"));

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setFile(e.dataTransfer.files[0]);
    }
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      setFile(fileInput.files[0]);
    }
  });

  confSlider.addEventListener("input", () => {
    confValue.textContent = parseFloat(confSlider.value).toFixed(2);
    if (mode === "image" && lastImageResult) {
      drawClientBoxes();
    }
  });

  showServerImg.addEventListener("change", () => {
    if (mode === "image" && lastImageResult) {
      drawClientBoxes();
    }
  });

  runBtn.addEventListener("click", runDetection);
  clearBtn.addEventListener("click", () => {
    selectedFile = null;
    fileInput.value = "";
    fileName.textContent = "";
    runBtn.disabled = true;
    clearOutput();
    clearError();
  });

  document.querySelectorAll(".sample-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const targetMode = btn.dataset.type;
      const sampleUrl = btn.dataset.sample;
      setMode(targetMode);
      try {
        const resp = await fetch(sampleUrl);
        if (!resp.ok) throw new Error(`Sample not available (${sampleUrl})`);
        const blob = await resp.blob();
        const name = sampleUrl.split("/").pop();
        const file = new File([blob], name, { type: blob.type || (targetMode === "image" ? "image/jpeg" : "video/mp4") });
        setFile(file);
        await runDetection();
      } catch (err) {
        showError(`Could not load sample: ${err.message}`);
      }
    });
  });

  checkHealth();
})();
