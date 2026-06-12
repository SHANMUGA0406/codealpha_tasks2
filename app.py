import streamlit as st
import nltk
import string

from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt')

faq_questions = [
    "What is Artificial Intelligence?",
    "What is Machine Learning?",
    "What is Deep Learning?",
    "What is Python?",
    "What is NLP?"
]

faq_answers = [
    "Artificial Intelligence is the simulation of human intelligence by machines.",
    "Machine Learning is a subset of AI that learns from data.",
    "Deep Learning uses neural networks with multiple layers.",
    "Python is a popular programming language used in AI and data science.",
    "NLP stands for Natural Language Processing."
]

def preprocess(text):
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in string.punctuation]
    return " ".join(tokens)

st.title("FAQ Chatbot")

user_question = st.text_input("Ask a Question")

if st.button("Get Answer"):

    processed_faq = [preprocess(q) for q in faq_questions]
    processed_user = preprocess(user_question)

    vectorizer = TfidfVectorizer()

    vectors = vectorizer.fit_transform(
        processed_faq + [processed_user]
    )

    similarity = cosine_similarity(
        vectors[-1],
        vectors[:-1]
    )

    best_match = similarity.argmax()

    st.success(faq_answers[best_match])