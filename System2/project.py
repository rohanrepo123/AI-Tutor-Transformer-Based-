from fastapi import FastAPI
from pydantic import BaseModel
import joblib
from sentence_transformers import SentenceTransformer
import logging
logging.basicConfig(level=logging.INFO)

# Import your modules
from modifi import lower1, remove_html, remove_link, punct, stpword
from modifi2 import spellcorrect_input, lemma1
from modifi3 import regex_topic_detector,regex_topic_detector_only,predict_topic
from modifi4 import Prediction_senti   

# ✅ Load models only once at startup
print("Loading models...")
model1 = SentenceTransformer("notebooks/sbert_model_all-MiniLM-L6-v2")
clf = joblib.load("Teaching_style_model_g.pkl")
svm = joblib.load("Teaching_style_model_svm.pkl")

dictt = {0: "Explanation", 1: "Knowledge", 2: "Socratic"}

app = FastAPI(title="NLP Tutoring Model API")

# ✅ Request Model
class TextInput(BaseModel):
    text: str

# Teaching Mode Prediction Endpoint

@app.post("/predict_style")
def predict_style(data: TextInput):
    text = data.text
    logging.info(f"Received text: {text}")

    if not isinstance(text, str) or not text.strip():
        return {"error": "Text must be a non-empty string"}

    try:
        style = Prediction_senti(text)
        return {"style": style}
    except Exception as e:
        return {"error": f"Prediction failed: {str(e)}"}

# ============================================================
# ✅ Topic Prediction Endpoint
# ============================================================
@app.post("/predict_topic")
def predict_topic_api(data: TextInput):
    text = data.text
    topic = regex_topic_detector(text)
    return {"topic": topic}

@app.post("/predict_topic_only")
def predict_topic_api_only(data: TextInput):
    text = data.text
    topic_only = regex_topic_detector_only(text)
    return {"topic_only": topic_only}


# ============================================================
# ✅ Health Check
# ============================================================
@app.get("/")
def root():
    return {"status": "server running", "models_loaded": True}

