from typing import Text
def lower1(text):
  text = text.lower()
  return text
# print(lower1("Hey ehaHH"))
# df = df['text'].apply(lower1)
# df.tail()
# df['text_n'] = df['text'].apply(lower1)


import re
def remove_html(text):
  pattern = re.compile(r'<("[^"]*"|\'[^\']*\'|[^\'">])*>')
  return re.sub(pattern," ",text)

def remove_link(text):
  return re.sub(re.compile(r'https?:\/\/[^\s/$.?#].[^\s]*')," ",text)

# df['text_n'] = df['text_n'].apply(remove_html)
# df['text_n'] = df['text_n'].apply(remove_link)
# df

import string
punc = string.punctuation
lst  = ["``","“","”","’",'.']
for i in lst:
  punc+=i

def punct(text):
  return "".join([i for i in text if i not in punc])

# df['text_n'] = df['text_n'].apply(punct)
# df

import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

stop_words = stopwords.words('english')

def stpword(text):
  text = str(text)
  filtered = [i for i in text.split() if i not in stop_words]
  return filtered
# df['text_n'] = df['text_n'].apply(stpword)
# !pip install symspellpy

from symspellpy import SymSpell, Verbosity

sym_spell = SymSpell(max_dictionary_edit_distance=2)
sym_spell.load_dictionary("content/frequency_dictionary_en_82_765.txt", 0, 1)
suggestions = sym_spell.lookup("studdy", Verbosity.TOP, max_edit_distance=2)

for s in suggestions:
      print(s.term)

def spellcorrect(text):
  txt = ""
  for i in text:
    suggestion= sym_spell.lookup(i, Verbosity.TOP, max_edit_distance=2)
    txt += suggestion[0].term + " "
  return txt

# spellcorrect("Meximum is goed for everbody")
# df['text_n'] = df['text_n'].apply(spellcorrect)
# df

import spacy
# !python -m spacy download en_core_web_sm

nlp = spacy.load("en_core_web_sm")

doc = nlp("Hey it is not mengo eating")
print([(token.text, token.lemma_, token.pos_, token.dep_, token.shape_, token.is_alpha, token.is_stop) for token in doc])


# print(spellcorrect('Hii it ged day'))