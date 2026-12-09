import os
import re
import pickle
import sys
import nltk
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

import os
import nltk

# Tell NLTK to look in the local backend folder
nltk.data.path.append(os.path.join(os.path.dirname(__file__), "nltk_data"))

# --- 1. Download NLTK data on startup ---
try:
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('stopwords')
    nltk.download('wordnet')
    nltk.download('omw-1.4')

# --- 2. Define the TextCleaner ---
class TextCleaner:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words("english"))

    def __call__(self, text):
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return " ".join(
            self.lemmatizer.lemmatize(tok)
            for tok in text.split()
            if tok not in self.stop_words and len(tok) > 1
        )

# --- 3. FIX THE PICKLE ERROR ---
# This tells Python "Hey, if the model asks for TextCleaner, it's right here!"
sys.modules['__main__'].TextCleaner = TextCleaner

# --- 4. Load the model ---
app = FastAPI(title="SMS Spam Classifier API")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "sms_rf_pipeline.pkl")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}.")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# --- 5. Define endpoints ---
class MessageRequest(BaseModel):
    text: str

@app.get("/")
def read_root():
    return {"status": "healthy", "message": "SMS Spam Classifier API is running"}

@app.post("/predict")
def predict_spam(request: MessageRequest):
    try:
        prediction = model.predict([request.text])[0]
        prob = model.predict_proba([request.text])[0][1]
        
        return {
            "prediction": int(prediction),
            "label": "spam" if prediction == 1 else "ham",
            "confidence": float(prob)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))