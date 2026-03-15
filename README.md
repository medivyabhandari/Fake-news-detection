# Fake News Detection System

## Overview

This project implements a machine learning model to classify news articles as **Fake** or **Real** using Natural Language Processing (NLP) techniques.

## Features

- Text preprocessing for cleaning news articles
- TF-IDF vectorization for feature extraction
- Machine learning models:
  - Logistic Regression
  - Naive Bayes
- Model evaluation using accuracy and confusion matrix
- Saved trained model for deployment

## Technologies Used

- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- Naive Bayes
- Joblib

## Dataset

Fake and Real News Dataset from Kaggle.

Files used:

- Fake.csv
- True.csv

## Project Structure

fake-news-detection
│
├── dataset
│ ├── Fake.csv
│ └── True.csv
│
├── notebook
│ └── fake_news_detection.ipynb
│
├── model
│ ├── fake_news_model.pkl
│ └── tfidf_vectorizer.pkl
│
├── src
│ └── predict.py
│
├── README.md
└── requirements.txt

## Model Training Process

1. Load Fake and Real news datasets
2. Apply text preprocessing
3. Convert text into numerical features using TF-IDF
4. Train Logistic Regression and Naive Bayes models
5. Evaluate model using accuracy and confusion matrix
6. Save trained model for future use

## Model Performance

Logistic Regression Accuracy: 98%
Naive Bayes Accuracy: 93%

## Evaluation Metrics:

Logistic Regression Accuracy: 0.9871937639198218
Confusion Matrix:
[[4575   60]
 [  55 4290]]

Naive Bayes Accuracy: 0.939532293986637
Confusion Matrix:
[[4415  220]
 [ 323 4022]]


### Conclusion

Two machine learning models were trained for fake news detection.

Logistic Regression achieved higher accuracy compared to Naive Bayes.
Both models were evaluated using accuracy and confusion matrix.

The trained model and TF-IDF vectorizer were saved for future deployment.