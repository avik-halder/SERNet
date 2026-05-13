# SERNet - Speech Emotion Recognition System

SERNet is a speech emotion recognition system that uses a CNN-LSTM deep learning model to classify emotions from audio files. The system extracts log-Mel spectrogram features from speech signals and predicts emotional states through a FastAPI backend and a browser-based frontend interface.

---

## Features

- Speech emotion recognition from audio files
- CNN-LSTM deep learning model
- Log-Mel spectrogram-based feature extraction
- Real-time audio emotion prediction
- Audio upload support
- Top-k prediction probabilities
- FastAPI backend
- HTML, CSS, and JavaScript frontend
- Browser-accessible user interface
- RAVDESS dataset-based training

---

## Emotion Classes

The model predicts six speech emotion classes:

- Neutral
- Calm
- Happy
- Sad
- Angry
- Fearful

---

## Tech Stack

### Backend

- Python
- FastAPI
- TensorFlow / Keras
- Librosa
- NumPy
- SoundFile
- Pydantic
- Uvicorn

### Frontend

- HTML
- CSS
- JavaScript
- Fetch API
- Drag-and-drop audio upload interface

### Machine Learning

- CNN-LSTM
- Log-Mel Spectrogram
- MFCC
- Chroma Features
- SMOTE-based balancing
- Label Encoder

---

## Dataset

The model is based on the RAVDESS speech emotion dataset.

Dataset details:

- Audio format: `.wav`
- Total recordings: 1,012
- Actors: 24
- Emotion classes: 6
- Classes: Neutral, Calm, Happy, Sad, Angry, Fearful

---

## Model Performance

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| MLP + SMOTE | 82% | 0.81 | 0.80 | 0.80 |
| CNN | 86% | 0.85 | 0.84 | 0.84 |
| CNN + LSTM | 90% | 0.91 | 0.90 | 0.90 |

The CNN-LSTM model achieved the best performance with **90% accuracy** and **0.90 macro F1-score**.

---

## Project Structure

```bash
SERNet/
│
├── backend/
│   ├── main.py
│   ├── cnn_lstm.h5
│   ├── label_encoder_cnn_lstm.pkl
│   ├── req.txt
│   └── ...
│
├── frontend/
│   ├── index.html
│   ├── script.js
│   ├── style.css
│   └── ...
│
└── README.md
```

---

## Backend Setup

```bash
cd backend
python -m venv env310
env310\Scripts\activate
pip install -r req.txt
```

Recommended `req.txt`:

```txt
fastapi[standard]
pydantic>=2
numpy
librosa
soundfile
tensorflow==2.15.0
scikit-learn
```

---

## Run Backend

```bash
python -m fastapi dev main.py
```

Backend will run at:

```bash
http://127.0.0.1:8000
```

API documentation:

```bash
http://127.0.0.1:8000/docs
```

---

## Frontend Setup

Open the frontend folder and run `index.html` in a browser.

You can also use VS Code Live Server.

```bash
cd frontend
```

Then open:

```bash
index.html
```

---

## API Endpoints

### Health Check

```bash
GET /health
```

### Get Labels

```bash
GET /labels
```

### Predict Emotion

```bash
POST /predict
```

Request type:

```bash
multipart/form-data
```

Field name:

```bash
file
```

### Predict Long Audio

```bash
POST /predict-long
```

---

## Example API Response

```json
{
  "topk": [
    {
      "label": "happy",
      "prob": 0.87
    },
    {
      "label": "calm",
      "prob": 0.08
    },
    {
      "label": "neutral",
      "prob": 0.05
    }
  ]
}
```

---

## Frontend API Configuration

Make sure the frontend `script.js` calls the correct backend endpoint:

```javascript
fetch("http://127.0.0.1:8000/predict", {
  method: "POST",
  body: formData,
});
```

---

## Research Purpose

This project aims to provide a lightweight and deployable speech emotion recognition framework for real-time applications such as:

- Human-computer interaction
- Assistive technologies
- Conversational agents
- Healthcare monitoring
- Emotion-aware systems

---

## Future Work

- Cross-corpus validation
- Real-world noisy speech testing
- Domain adaptation
- Mobile or edge deployment
- Transformer-based SER models
- Improved low-arousal emotion classification

---

## License

This project is licensed under the MIT License.