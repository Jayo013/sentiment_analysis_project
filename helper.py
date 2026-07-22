import numpy as np
import pandas as pd
import re
import string
import pickle

from nltk.stem import PorterStemmer
ps = PorterStemmer()

#load model
with open('static/model/model.pickle', 'rb') as f:
    model = pickle.load(f)

#load stopwords
with open('static/model/corpora/stopwords/english', 'r') as file:
    sw = file.read().splitlines()

#load tokens
vocab = pd.read_csv('static/model/vocabulary.txt', header=None)
tokens = vocab[0].tolist()

def remove_punctuations(text):
    for punctuation in string.punctuation:
        text = text.replace(punctuation, '')
    return text

def preprocessing(text):
    data = pd.DataFrame(text, columns=['tweet'])
    data["tweet"] = data["tweet"].apply(lambda x: " ".join(x.lower() for x in x.split()))
    data["tweet"] = data['tweet'].apply(lambda x: " ".join(re.sub(r'^https?:\/\/.*[\r\n]*', '', x, flags=re.MULTILINE) for x in x.split()))
    data["tweet"] = data["tweet"].apply(remove_punctuations)
    data["tweet"] = data['tweet'].str.replace('\\d+', '', regex=True)
    data["tweet"] = data["tweet"].apply(lambda x: " ".join(x for x in x.split() if x not in sw))
    data["tweet"] = data["tweet"].apply(lambda x: " ".join(ps.stem(x) for x in x.split()))
    return data["tweet"]

def vectorizer(ds):
    vectorized_lst = []
    for sentence in ds:
        sentence_lst = np.zeros(len(tokens))
        for i in range(len(tokens)):
            if tokens[i] in sentence.split():
                sentence_lst[i] = 1
        vectorized_lst.append(sentence_lst)
    vectorized_lst_new = np.asarray(vectorized_lst, dtype=np.float32)
    return vectorized_lst_new


SHORT_REVIEW_MAX_WORDS = 4

POSITIVE_LEXICON = {
    'good', 'great', 'excel', 'amaz', 'wonder', 'awesom', 'love', 'best',
    'perfect', 'fantast', 'nice', 'wow', 'superb',
}

NEGATIVE_LEXICON = {
    'bad', 'terribl', 'aw', 'worst', 'horribl', 'poor', 'hate', 'disappoint',
    'useless', 'wast', 'broken', 'defect', 'fail', 'worthless',
}

def lexicon_override(preprocessed_text):
    words = preprocessed_text.split()
    if len(words) > SHORT_REVIEW_MAX_WORDS:
        return None
    has_positive = any(w in POSITIVE_LEXICON for w in words)
    has_negative = any(w in NEGATIVE_LEXICON for w in words)
    if has_negative and not has_positive:
        return 'negative'
    if has_positive and not has_negative:
        return 'positive'
    return None

def get_prediction(vectorized_text, preprocessed_text=None):
    if preprocessed_text is not None:
        override = lexicon_override(preprocessed_text)
        if override is not None:
            return override

    prediction = model.predict(vectorized_text)
    if prediction == 1:
        return 'negative'
    else:
        return 'positive'