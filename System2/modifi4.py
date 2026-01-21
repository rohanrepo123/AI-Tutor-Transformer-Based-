from sentence_transformers import SentenceTransformer
import joblib
from modifi3 import regex_topic_detector
from modifi import lower1, remove_html, remove_link, punct, stpword
from modifi2 import spellcorrect_input, lemma1
from modifi3 import regex_topic_detector

model1 = SentenceTransformer("notebooks/sbert_model_all-MiniLM-L6-v2")
dictt = {0: "Explanation", 1: "Knowledge", 2: "Socratic"}

# def Prediction_senti(text):
#     text = lemma1(spellcorrect_input(stpword(punct(remove_link(remove_html(lower1(text)))))))
#     clf = joblib.load("Teaching_style_model_g.pkl")
#     svm = joblib.load("Teaching_style_model_svm.pkl")
#     x = model1.encode([text])
#     pred = svm.predict(x)[0]
#     return dictt[pred]
def Prediction_senti(text):
    if not isinstance(text, str):
        raise ValueError("Input must be a string")

    if not text or text.strip() == "":
        return "Invalid Input"

    text = lemma1(spellcorrect_input(stpword(
           punct(remove_link(remove_html(lower1(text)))))))
    clf = joblib.load("Teaching_style_model_g.pkl")
    svm = joblib.load("Teaching_style_model_svm.pkl")
    x = model1.encode([text])
    pred = svm.predict(x)[0]
    return dictt[pred]


print(Prediction_senti("I'm Tired"))