import streamlit as st
import joblib
from preprocess import clean_tweet

# Load model and vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.title("Tweet Sentiment Analyzer 😎")

tweet = st.text_input("Enter a tweet:")

if st.button("Analyze"):
    cleaned = clean_tweet(tweet)
    vector = vectorizer.transform([cleaned])
    result = model.predict(vector)[0]
    sentiment = "Positive 😊" if result == 4 else "Negative 😡"
    st.success(f"Sentiment: {sentiment}")
