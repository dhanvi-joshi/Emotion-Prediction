# Moodscope: Emotion Prediction from Text

A deep learning web app that reads a sentence and scores it across six emotions: **sadness, joy, love, anger, fear and surprise**. A stacked Bidirectional GRU built with TensorFlow/Keras does the predicting, FastAPI serves it, and a custom interactive frontend sits on top.

**Live demo:** https://emotion-prediction-k17o.onrender.com/

> The app runs on Render's free tier, so it sleeps when idle. The first request after a quiet period can take up to a minute while the server wakes up.

## Screenshots

| Home | Result1 | Result2 |
| --- | --- | --- |
| ![Home screen](Screenshots/home.png) | ![Prediction result](Screenshots/Result1.png) | ![Prediction result](Screenshots/Result2.png) |

## Features

- Predicts one of six emotions with a confidence score and a probability for every class
- Animated orb UI that changes the whole page's colour to match the detected emotion
- Probability bars that animate and re-sort with each result
- One-click example sentences, recent-result history and keyboard shortcut (Ctrl/Cmd + Enter)
- Live server status indicator and friendly error messages, including a cold-start hint
- REST API with interactive docs at `/docs`

## Model

| Item | Details |
| --- | --- |
| Dataset | [`dair-ai/emotion`](https://huggingface.co/datasets/dair-ai/emotion) on Hugging Face: 16,000 train, 2,000 validation, 2,000 test tweets |
| Classes | 6 (sadness, joy, love, anger, fear, surprise) |
| Preprocessing | Lowercasing, punctuation removal, Keras `Tokenizer` (10,000-word vocabulary with an OOV token), post-padding to 50 tokens |
| Architecture | Embedding (300-d, learned from scratch) → BiGRU (128, return sequences) → Dropout 0.5 → BiGRU (64) → Dropout 0.5 → Dense softmax |
| Training | Adam, sparse categorical cross-entropy, balanced class weights, early stopping on validation loss (patience 3) |

### Results

I trained four architectures and kept the best.

| Model | Test accuracy |
| --- | --- |
| Simple RNN | 10.5% |
| GRU | 34.1% |
| LSTM | 80.5% |
| **Bidirectional GRU (deployed)** | **92.6%** |

### Known limitations

- The training data is mostly first-person tweets ("i feel…"), so sarcasm, questions and long passages are less reliable.
- Labels in this dataset come from hashtags and are sometimes noisy, which caps accuracy for any model.
- The rare classes (`surprise`, `love`) are weaker than `joy` and `sadness`.
- Very short exclamations (for example "wow what a surprise") and sentences without a clear emotion word can be misclassified.
- The reported accuracy used the test set for early stopping, so it is a slightly optimistic estimate.

## API

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/` | Serves the web UI |
| GET | `/health` | Server status and whether the model has loaded |
| POST | `/predict` | Classifies a piece of text (1 to 2000 characters) |

Example request:

```bash
curl -X POST https://emotion-prediction-k17o.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I feel so alone and hopeless today"}'
```

Example response (values are illustrative):

```json
{
  "text": "I feel so alone and hopeless today",
  "predicted_emotion": "sadness",
  "confidence": 0.91,
  "all_probabilities": {
    "sadness": 0.91,
    "joy": 0.04,
    "love": 0.02,
    "anger": 0.01,
    "fear": 0.01,
    "surprise": 0.01
  }
}
```

## Tech stack

- **Modelling:** Python, TensorFlow/Keras, NumPy, pandas, scikit-learn, Hugging Face `datasets`
- **Backend:** FastAPI, Uvicorn, Pydantic
- **Frontend:** HTML, CSS and vanilla JavaScript (no frameworks)
- **Deployment:** Render

## Project structure

```
.
├── main.py                  # FastAPI app: model loading, preprocessing, endpoints
├── Emotion_Dataset.ipynb    # Data exploration, model comparison and training
├── Artifacts/
│   ├── BiGRU_Model.keras    # Trained model
│   └── tokenizer.pkl        # Fitted Keras tokenizer
├── static/
│   └── index.html           # Frontend (HTML, CSS and JS in one file)
├── Screenshots/             # Images used in this README
├── requirements.txt
└── .python-version          # Python version used by Render
```

## Run locally

```bash
git clone https://github.com/dhanvi-joshi/Emotion-Prediction.git
cd Emotion-Prediction
python -m venv venv
venv\Scripts\activate        # on Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Then open http://127.0.0.1:8000 for the app or http://127.0.0.1:8000/docs for the API docs.

## Deployment on Render

1. Create a **Web Service** from this repository.
2. Build command: `pip install -r requirements.txt`
3. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. Set the environment variable `PYTHON_VERSION` to the version in `.python-version`.

## Ideas for improvement

- Use a padding mask (`mask_zero=True`) and pretrained embeddings such as GloVe
- Tune class weights to avoid over-predicting rare classes
- Fine-tune a small transformer (for example DistilBERT) for higher accuracy
- Show a "not sure" state when confidence is low
