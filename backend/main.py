import io
import os
import math
import pickle
from typing import List, Tuple, Dict

import numpy as np
import librosa
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import tensorflow as tf

# ------------------ Config (match training EXACTLY) ------------------
N_MELS = 128
HOP_LENGTH = 256
N_FFT = 1024
TARGET_SECONDS = 3.0
SAMPLE_RATE = 22050
TARGET_FRAMES = math.ceil(TARGET_SECONDS * SAMPLE_RATE / HOP_LENGTH)

# Paths: set via env or defaults
MODEL_PATH = os.getenv("MODEL_PATH", "cnn_lstm.h5")
ENCODER_PATH = os.getenv("ENCODER_PATH", "label_encoder_cnn_lstm.pkl")

# ------------------ App ------------------
app = FastAPI(title="Emotion Recognition API (CNN+LSTM)",
              version="1.0.0",
              description="Predict emotions from audio using a CNN+LSTM trained on log-mel spectrograms.")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------ Load model & encoder ------------------
if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"Model not found at {MODEL_PATH}")
if not os.path.exists(ENCODER_PATH):
    raise RuntimeError(f"LabelEncoder not found at {ENCODER_PATH}")

model = tf.keras.models.load_model(MODEL_PATH)
with open(ENCODER_PATH, "rb") as f:
    le = pickle.load(f)

LE_CLASSES: List[str] = list(le.classes_)

# ------------------ Audio -> log-mel (same as training) ------------------
def wav_to_logmel_from_bytes(data: bytes) -> np.ndarray:
    # librosa.load supports file-like objects only for soundfile; ensure BytesIO
    y, sr = librosa.load(io.BytesIO(data), sr=SAMPLE_RATE, mono=True)

    target_len = int(TARGET_SECONDS * SAMPLE_RATE)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        start = (len(y) - target_len) // 2
        y = y[start:start + target_len]

    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    S_db = librosa.util.fix_length(S_db, size=TARGET_FRAMES, axis=1)
    return S_db.astype(np.float32)  # (n_mels, T)

def prepare_tensor(S_db: np.ndarray) -> np.ndarray:
    # model expects (1, mels, frames, 1)
    return S_db[np.newaxis, ..., np.newaxis]

# ------------------ Schemas ------------------
class TopKItem(BaseModel):
    label: str
    prob: float

class PredictResponse(BaseModel):
    topk: List[TopKItem]

class PredictLongResponse(BaseModel):
    majority_label: str
    window_votes: Dict[str, int]
    topk_overall: List[TopKItem]

# ------------------ Helpers ------------------
def softmax_to_topk(probs: np.ndarray, k: int = 3) -> List[TopKItem]:
    order = np.argsort(probs)[::-1][:k]
    return [TopKItem(label=LE_CLASSES[i], prob=float(probs[i])) for i in order]

# ------------------ Routes ------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_path": MODEL_PATH,
        "num_classes": len(LE_CLASSES)
    }

@app.get("/labels")
def labels():
    return {"labels": LE_CLASSES}

@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...), top_k: int = 3):
    try:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Empty file.")
        S_db = wav_to_logmel_from_bytes(data)
        x = prepare_tensor(S_db)
        probs = model.predict(x, verbose=0)[0]
        topk = softmax_to_topk(probs, k=top_k)
        return PredictResponse(topk=topk)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

@app.post("/predict-long", response_model=PredictLongResponse)
async def predict_long(file: UploadFile = File(...),
                       window_s: float = 3.0,
                       hop_s: float = 1.5,
                       top_k: int = 3):
    try:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Empty file.")

        # Load raw audio (full length)
        y, sr = librosa.load(io.BytesIO(data), sr=SAMPLE_RATE, mono=True)
        win = int(window_s * sr)
        hop = int(hop_s * sr)

        if win <= 0 or hop <= 0:
            raise HTTPException(status_code=400, detail="Invalid window/hop.")

        preds_idx: List[int] = []
        agg_probs = None
        for start in range(0, max(len(y) - win, 0) + 1, hop):
            chunk = y[start:start + win]
            S = librosa.feature.melspectrogram(
                y=chunk, sr=sr, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH
            )
            S_db = librosa.power_to_db(S, ref=np.max)
            S_db = librosa.util.fix_length(S_db, size=TARGET_FRAMES, axis=1)
            x = prepare_tensor(S_db)
            p = model.predict(x, verbose=0)[0]
            preds_idx.append(int(np.argmax(p)))
            agg_probs = p if agg_probs is None else (agg_probs + p)

        if not preds_idx:
            # Fallback: treat as short file
            S_db = wav_to_logmel_from_bytes(data)
            x = prepare_tensor(S_db)
            agg_probs = model.predict(x, verbose=0)[0]
            preds_idx = [int(np.argmax(agg_probs))]

        # Majority vote
        counts: Dict[str, int] = {}
        for i in preds_idx:
            lbl = LE_CLASSES[i]
            counts[lbl] = counts.get(lbl, 0) + 1
        majority = max(counts, key=counts.get)

        topk = softmax_to_topk(agg_probs / max(len(preds_idx), 1), k=top_k)
        return PredictLongResponse(majority_label=majority,
                                   window_votes=counts,
                                   topk_overall=topk)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")
