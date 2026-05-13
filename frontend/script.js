// Enhanced front-end interactions while keeping your existing API contract
// Endpoint and basic fetch logic remain compatible with your current backend.

const uploadForm = document.getElementById("uploadForm");
const audioInput = document.getElementById("audioFile");
const dropzone = document.getElementById("dropzone");
const fileInfo = document.getElementById("fileInfo");
const fileNameEl = document.getElementById("fileName");
const clearBtn = document.getElementById("clearFile");
const analyzeBtn = document.getElementById("analyzeBtn");
const resultEl = document.getElementById("result");
const demoBtn = document.getElementById("demoBtn");

let currentFile = null;

function setResult(text, type = null){
  resultEl.textContent = text;
  resultEl.classList.remove("muted","good","bad");
  if(type === "good") resultEl.classList.add("good");
  else if(type === "bad") resultEl.classList.add("bad");
  else resultEl.classList.add("muted");
}

function setLoading(isLoading){
  analyzeBtn.disabled = isLoading || !currentFile;
  const spinner = analyzeBtn.querySelector(".spinner");
  const label = analyzeBtn.querySelector(".btn__label");
  if(isLoading){
    spinner.style.display = "inline-block";
    label.textContent = "Analyzing…";
  }else{
    spinner.style.display = "none";
    label.textContent = "Analyze";
  }
}

function setFile(file){
  if(!file){ 
    currentFile = null;
    fileInfo.hidden = true;
    fileNameEl.textContent = "";
    analyzeBtn.disabled = true;
    audioInput.value = "";
    setResult("Waiting for input…");
    return;
  }
  currentFile = file;
  fileInfo.hidden = false;
  fileNameEl.textContent = file.name;
  analyzeBtn.disabled = false;
  setResult("Ready to analyze");
}

// Drag & drop handlers
["dragenter","dragover"].forEach(evt => {
  dropzone.addEventListener(evt, e => {
    e.preventDefault(); e.stopPropagation();
    dropzone.classList.add("dragover");
  });
});
["dragleave","drop"].forEach(evt => {
  dropzone.addEventListener(evt, e => {
    e.preventDefault(); e.stopPropagation();
    dropzone.classList.remove("dragover");
  });
});
dropzone.addEventListener("click", () => audioInput.click());
dropzone.addEventListener("drop", e => {
  const file = e.dataTransfer.files?.[0];
  if(file) setFile(file);
});

audioInput.addEventListener("change", () => {
  const file = audioInput.files?.[0];
  if(file) setFile(file);
});

clearBtn.addEventListener("click", () => setFile(null));

uploadForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  if(!currentFile) return;

  const formData = new FormData();
  formData.append("file", currentFile);

  setLoading(true);
  setResult("Analyzing…");

  try {
    // const response = await fetch("http://127.0.0.1:8000/predict-emotion/", {
    const response = await fetch("http://127.0.0.1:8000/predict/", {
      method: "POST",
      body: formData,
    });

    const data = await response.json();
    if (response.ok) {
      // setResult(`🎯 Predicted Emotion: ${data.emotion}`, "good");
      setResult(`🎯 Predicted Emotion: ${data.topk[0].label} (${(data.topk[0].prob * 100).toFixed(2)}%)`, "good");
    } else {
      setResult(`❌ Error: ${data.error || "Server error"}`, "bad");
    }
  } catch (error) {
    setResult(`❌ Error: ${error.message}`, "bad");
  } finally {
    setLoading(false);
  }
});

// Small demo using a short generated beep to let users experience the flow
demoBtn.addEventListener("click", async () => {
  // Create a tiny WAV blob (440Hz sine ~0.6s) in-browser for demo purposes
  const sampleRate = 44100;
  const duration = 0.6;
  const length = sampleRate * duration;
  const audioBuffer = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    audioBuffer[i] = Math.sin(2 * Math.PI * 440 * (i / sampleRate)) * Math.exp(-3 * i / length);
  }

  // Convert to WAV
  function floatTo16BitPCM(output, offset, input) {
    for (let i = 0; i < input.length; i++, offset += 2) {
      let s = Math.max(-1, Math.min(1, input[i]));
      s = s < 0 ? s * 0x8000 : s * 0x7FFF;
      output.setInt16(offset, s, true);
    }
  }
  function writeString(view, offset, string) {
    for (let i = 0; i < string.length; i++) {
      view.setUint8(offset + i, string.charCodeAt(i));
    }
  }
  const buffer = new ArrayBuffer(44 + audioBuffer.length * 2);
  const view = new DataView(buffer);

  writeString(view, 0, "RIFF");
  view.setUint32(4, 36 + audioBuffer.length * 2, true);
  writeString(view, 8, "WAVE");
  writeString(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(view, 36, "data");
  view.setUint32(40, audioBuffer.length * 2, true);
  floatTo16BitPCM(view, 44, audioBuffer);

  const blob = new Blob([view], { type: "audio/wav" });
  setFile(new File([blob], "demo.wav", { type: "audio/wav" }));
});
