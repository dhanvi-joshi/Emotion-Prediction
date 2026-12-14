import asyncio
from fastapi import FastAPI, HTTPException
import re
from pydantic import BaseModel, Field
from keras.models import load_model
import pickle
import numpy as np
from contextlib import asynccontextmanager
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer


app = FastAPI()
@app.get('/')
def greet():
    return {"Hello bro!.."}


"""
Task 1
we are going to make some constants:
a. Model path
b. tokenizer path
c. max sequence length
d. Emotion labels
e. emotion emojis
"""

# a. Model path
model_path ="Artifacts/BiGRU_Model.keras"

# b. tokenizer path
tokenizer_path = "Artifacts/tokenizer.pkl"

#c. max sequence length
max_sequence_length = 50

#d. Emotion labels
emotion_labels = ["sadness", "joy", "love", "anger", "fear", "surprise"]

#e. emotion emojis
emotion_emojis = {
    "sadness": "😢",
    "joy": "😊",
    "love": "❤️",
    "anger": "😠",
    "fear": "😨",
    "surprise": "😲"
}

"""
Task 2 preprocess the upcoming text
clean raw text so it matches the format used while training.
a. convert the text to lowercase
b. remove apostrophes
c. remove special characters and punctuations
d. remove extra spaces
"""

def preprocess_text(text: str)-> str:
    text = text.lower()
    text = re.sub(r"'","",text)
    text = re.sub(r"[^a-z0-9\s]"," ",text)
    text = re.sub(r"\s+"," ",text).strip()
    return text


"""
Task 3: Request and Response schema
a. text input -> input schema the text sent by user
b. prediction response 
c. health response (is model working ? or server health check )
"""
#a. text input schema
class TextInput(BaseModel): # to validate we use pydantic 
    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The sentence to analyze",
        json_schema_extra={"eg":"I feel so happy and excited!"}
    )

#b. prediction response schema
class PredictionResponse(BaseModel):
    text: str
    predicted_emotion: str
    confidence: float
    all_probabilities: dict[str, float]

#c. Health response schema
class HealthResponse(BaseModel):
    status: str
    model_loaded: bool

"""
task 4: Model Loading and Lifespan management 
load the model and tokenizer when the server starts and unload them when the server stops
"""
dl_model ={}
def _load_artifacts():
    with open(tokenizer_path, "rb") as file:
        dl_model['tokenizer'] = pickle.load(file)
    dl_model['BiGRU'] = load_model(model_path, compile=False)
    print("Model and tokenizer loaded successfully!")

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Starting background model load...")
    asyncio.create_task(asyncio.to_thread(_load_artifacts))
    yield
    dl_model.clear()    

"""
Task 5: Mount the static files to the FastAPI app (Claude)
a. enable CORS(Cross-Origin Resource Sharing) to allow requests from different origins
"""

app = FastAPI(lifespan=lifespan) # lifespan is a context manager that will be called when the server starts and stops
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow requests from any origin
    allow_credentials=True,
    allow_methods=["*"],  # Allow all HTTP methods
    allow_headers=["*"],  # Allow all headers
)

app.mount('/static',StaticFiles(directory='static'),name='static')

"""
task 6: API Endpoints
a. server UI at homepage('/')
b. health check endpoint('/health')
c. prediction endpoint('/predict')
"""

#a. server UI at homepage('/')
@app.get('/',include_in_schema=False)
def serve_ui():
    return FileResponse('static/index.html')

#b. health check endpoint('/health')
@app.get('/health',response_model=HealthResponse)
def health_check():
    return HealthResponse(status="healthy",model_loaded = bool(dl_model))

#c. prediction endpoint('/predict') r
@app.post('/predict',response_model=PredictionResponse)
def predict_emotion(text_input:TextInput):

    """
        #clean the input text
        #convert words into numeric using tokenizer
        #pad the sequence to max length
        #run prediction using BiGRU model
        #return the predicted emotion and confidence score and probabilities for all emotions
        """
    
    BiGRU_model =dl_model.get('BiGRU')
    tokenizer_model=dl_model.get('tokenizer')

    if BiGRU_model is None or tokenizer_model is None:
        raise HTTPException(status_code=503,detail="Model or tokenizer not loaded yet. Please try again later.")

    cleaned_text=preprocess_text(text_input.text)

    #2 and 3
    tokenized_text =tokenizer_model.texts_to_sequences([cleaned_text])
    padded_sequence=pad_sequences(
        tokenized_text,
        maxlen=max_sequence_length,
        padding='post',
        truncating='post'
        )

    probabilities = BiGRU_model.predict(padded_sequence)[0] #0th index will be the output of the model for the input text, as this will list multiple outputs for multiple inputs, but we have only one input text so we take the 0th index
    
    top_emotion_index=int(np.argmax(probabilities))
    all_probabilities= {
        label: float(prob) for prob, label in zip(probabilities, emotion_labels)
    }

    return PredictionResponse(
        text=text_input.text,
        predicted_emotion=emotion_labels[top_emotion_index],
        confidence=float(probabilities[top_emotion_index]),
        all_probabilities=all_probabilities
    )
