import joblib
import re

model = joblib.load("../model/fake_news_model.pkl")
vectorizer = joblib.load("../model/tfidf_vectorizer.pkl")


def preprocess(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\d', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text


def predict_news(news):

    news = preprocess(news)

    vector = vectorizer.transform([news])

    prediction = model.predict(vector)

    if prediction[0] == 0:
        return "Fake News"
    else:
        return "Real News"


if __name__ == "__main__":

    news = input("Enter news text: ")

    result = predict_news(news)

    print("Prediction:", result)