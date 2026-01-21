import numpy as np
from nltk.tokenize import word_tokenize
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords
nltk.download('punkt')
nltk.download('punkt_tab')

stop_words = stopwords.words('english')

# import nltk
# nltk.download('stopwords')
# from nltk.corpus import stopwords
# from nltk.tokenize import word_tokenize

# from modifi import   
import modifi2
# import modifi
def get_sentence_vector(sentence, model, vector_size=100):
    words = [w for w in word_tokenize(sentence.lower()) if w in model.wv]
    if len(words) == 0:
        return np.zeros(vector_size)
    return np.mean([model.wv[w] for w in words],axis=0)

import re
from gensim.models import Word2Vec
import joblib

w2v_model = Word2Vec.load("word2vec_model.bin")
clf = joblib.load("w2v_logreg.pkl")
le = joblib.load("label_encoder.pkl")

topic_keywords = {
    "Algebra": [r"algebra", r"equations?", r"linear", r"quadratic"],
    "Trigonometry": [r"trig", r"sine", r"cosine", r"tan", r"trigonometric"],
    "Calculus": [r"calculus", r"derivative", r"integral", r"differentiation", r"limits"],
    "Number System": [r"number system", r"integer", r"rational", r"decimal", r"binary"],
    "Data Interpretation": [r"data interpretation", r"graphs?", r"charts?", r"tables?"],
    "Mensuration": [r"mensuration", r"area", r"perimeter", r"volume", r"geometry"],
    "Puzzles": [r"puzzles?", r"puzzles",r"puzzle"],
    "Averages": [r"average", r"mean", r"median", r"mode"],
    "Logical Reasoning": [r"logical reasoning", r"deduction", r"analytical", r"pattern", r"sequence"],
    "Percentages": [r"percent", r"percentage", r"%"],
    "Permutation-Combination": [r"permutation", r"combination", r"arrangement", r"selection"],
    "Probability": [r"probability", r"chance", r"likelihood", r"odds"],
    "Profit-Loss": [r"profit", r"loss", r"gain", r"selling price", r"cost price", r"discount"],
    "Quadratic Equations": [r"quadratic equation", r"roots", r"discriminant", r"factorization"],
    "Ratio-Proportion": [r"ratio", r"proportion", r"part", r"comparison"],
    "Simple Interest": [r"simple interest", r"principal", r"rate", r"time", r"interest"],
    "Speed-Distance-Time": [r"speed", r"distance", r"time", r"velocity", r"travel"],
    "Statistics": [r"statistics", r"data", r"distribution", r"variance", r"standard deviation"]
}
# def predict_topic(sentence):
#     vec = get_sentence_vector(sentence, w2v_model, 100).reshape(1, -1)
#     pred = clf.predict(vec)
#     return le.inverse_transform(pred)[0]

def regex_topic_detector(text):
    text = text.lower()
    text = modifi2.spellcorrect_m(text)
    prediction = predict_topic(text)
    tpk = ""
    for topic, patterns in topic_keywords.items():
        for pattern in patterns:
            if re.search(pattern, text):
                tpk+= topic
    if len(tpk)>1:
        if tpk.strip() == prediction:
            return prediction
        elif tpk.strip() != prediction:
            return tpk
    
    return prediction

import re

# def regex_topic_detector_only(text):
#     text = text.lower()

#     # Split into words for whole-word matching
#     words = text.split()

#     for topic, patterns in topic_keywords.items():
#         for p in patterns:
#             p = p.lower()

#             # ✅ 1. Full word match (best)
#             if p in words:
#                 return topic

#             # ✅ 2. Whole phrase match using regex
#             if re.search(rf"\b{re.escape(p)}\b", text):
#                 return topic

#     return "Nothing"

import string
def regex_topic_detector_only(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = modifi2.spellcorrect_m(text)

    # print(text.split())
    for topic, patterns in topic_keywords.items():
        for p in patterns:
            # print(p)
            if p in text.split():
                return topic

    return "Nothing"

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import LabelEncoder
import pickle
MAX_WORDS = 5000
MAX_LEN = 20

def predict_topic(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    # print(text.split())
    text = modifi2.spellcorrect_m(text)
    for topic, patterns in topic_keywords.items():
        for p in patterns:
            # print(p)
            if p in text.split():
                return topic
    model = load_model("lstm_text_classifier1.h5")
    with open('tokenizer1.pkl', 'rb') as f:
        tokenizer = pickle.load(f)
    with open('label_encoder1.pkl', 'rb') as f:
        label_encoder = pickle.load(f)

    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding='post', truncating='post')
    pred = model.predict(padded)
    pred_label = label_encoder.inverse_transform([np.argmax(pred)])
    
    return pred_label[0]

print(regex_topic_detector_only("I want to learn sine"))
# print(regex_topic_detector_only("I want to learn ltansw "))
print(predict_topic("I want to learn logical reasoning"))
