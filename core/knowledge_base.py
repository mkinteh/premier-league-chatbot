#!/usr/bin/env python3
import csv
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def simple_preprocess(text):
    return re.sub(r'[^\w\s]', '', text.lower())

fallback_file = "data/QA_KB.csv"
fallback_questions = []
fallback_answers = []

try:
    with open(fallback_file, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 2:
                question = row[0].strip()
                answer = row[1].strip()
                fallback_questions.append(question)
                fallback_answers.append(answer)
except Exception as e:
    print("Error loading fallback Q/A KB:", e)

if fallback_questions:
    vectoriser = TfidfVectorizer(preprocessor=simple_preprocess).fit(fallback_questions)
    fallback_vectors = vectoriser.transform(fallback_questions)
else:
    vectoriser = None
    fallback_vectors = None

def get_fallback_answer(user_input):
    if vectoriser is None or fallback_vectors is None:
        return None
    user_vector = vectoriser.transform([user_input])
    cos_sims = cosine_similarity(user_vector, fallback_vectors)
    best_index = cos_sims.argmax()
    best_score = cos_sims[0, best_index]
    if best_score > 0.9:
        return fallback_answers[best_index]
    else:
        return None