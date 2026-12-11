# Movie Review Sentiment Analysis

Sentiment analysis project using machine learning and natural language processing techniques on the IMDb movie review dataset.

## Overview

The project compares two machine learning approaches:

- Support Vector Machine (Linear SVC)
- Neural Network (MLPClassifier)

The models classify movie reviews as:

- Positive
- Negative

## Dataset

IMDb Movie Review Dataset

Dataset source:
https://www.kaggle.com/utathya/imdb-review-dataset

## Technologies

- Python
- Scikit-Learn
- NLTK
- Streamlit
- TF-IDF Vectorization

## Results

SVM Accuracy: 85.45%

Neural Network Accuracy: 83.6%

SVM achieved similar performance with significantly lower training time.

## Application

The Streamlit application allows users to enter a movie review and instantly receive a sentiment prediction.

## Run

streamlit run app.py
