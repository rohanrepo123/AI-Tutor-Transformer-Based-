import spacy
# !python -m spacy download en_core_web_sm
from symspellpy import SymSpell, Verbosity
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords
sym_spell = SymSpell(max_dictionary_edit_distance=2)
sym_spell.load_dictionary("content/frequency_dictionary_en_82_765.txt", 0, 1)
suggestions = sym_spell.lookup("studdy", Verbosity.TOP, max_edit_distance=2)

nlp = spacy.load("en_core_web_sm")

doc = nlp("Hey it is not mengo eating")
print([(token.text, token.lemma_, token.pos_, token.dep_, token.shape_, token.is_alpha, token.is_stop) for token in doc])


def lemma(text):
  doc = nlp(text)
  return [token.lemma_ for token in doc]

# # doc = lemma("Hey it's is not mango eating danced")
# df['text_n'] = df['text_n'].apply(lemma)
# # print([(token.text, token.lemma_, token.pos_, token.dep_, token.shape_, token.is_alpha, token.is_stop) for token in doc])
def lemma1(text):
  text_str = " ".join(text)
  doc = nlp(text_str)
  return [token.lemma_ for token in doc]
doc =['hey', 'it', 'be', 'be', 'not', 'mango', 'eat', 'dance']
lemma1(doc)
# doc

def spellcorrect_input(text):
  txt = []
  for i in text:
    suggestion= sym_spell.lookup(i, Verbosity.TOP, max_edit_distance=2)
    txt.append(suggestion[0].term)
  return txt

from symspellpy.symspellpy import SymSpell, Verbosity

def spellcorrect_m(text):
    txt = []
    for word in text.split():
        suggestion = sym_spell.lookup(word, Verbosity.TOP, max_edit_distance=2)
        if suggestion:
            txt.append(suggestion[0].term)   # take best suggestion
        else:
            txt.append(word)  # keep original if no suggestion
    return " ".join(txt)

print(spellcorrect_m("This tppe of stedy is caculas"))