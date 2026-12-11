import streamlit as st
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
import time

st.set_page_config(page_title="Sentiment Analysis App")

# NLP setup (download once)
@st.cache_resource  # Cache NLTK resource downloads across sessions
def download_nltk_data():
    nltk.download('stopwords')
    nltk.download('punkt')
    nltk.download('punkt_tab')

download_nltk_data()

stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    tokens = word_tokenize(str(text).lower())
    filtered_tokens = [word for word in tokens if word.isalnum() and word not in stop_words]
    stemmed_tokens = [stemmer.stem(word) for word in filtered_tokens]
    return ' '.join(stemmed_tokens)

# Train SVM model
@st.cache_resource
def train_model():
    # Load dataset
    df = pd.read_csv("imdb_master.csv", encoding='latin1')
    df = df[df['label'] != 'unsup'].sample(10000, random_state=42)

    preprocessed_reviews = df['review'].apply(preprocess)

    vectorizer = TfidfVectorizer(max_features=10000)
    X = vectorizer.fit_transform(preprocessed_reviews)
    y = df['label'].map({'pos': 1, 'neg': 0})

    model = LinearSVC()
    model.fit(X, y)

    return vectorizer, model

# App UI
st.title("Text Sentiment Analysis")
st.write("Enter a movie review in English and the model will predict whether it is Positive or Negative.")

# Sidebar info
with st.sidebar:
    st.header("Information")
    st.write("The model is trained on 10,000 samples from the IMDB dataset using Linear SVC.")
    if st.button('Re-train Model'):
        st.cache_resource.clear()
        st.rerun()

# Load model
with st.spinner('Preparing model... please wait.'):
    vec, classifier = train_model()

# Text input field
user_input = st.text_area("Write your review here:", height=150)

if st.button("Analyze Sentiment"):
    if user_input.strip() != "":
        # 1. Preprocess
        cleaned_text = preprocess(user_input)

        # 2. Vectorize
        vectorized_text = vec.transform([cleaned_text])

        # 3. Predict
        prediction = classifier.predict(vectorized_text)
        result = "Positive" if prediction[0] == 1 else "Negative"

        # Display result
        if prediction[0] == 1:
            st.success(f"Prediction: {result}")
        else:
            st.error(f"Prediction: {result}")
    else:
        st.warning("Please enter some text first.")

st.caption("Built with Streamlit & Scikit-Learn")


