import pandas as pd
from sklearn.model_selection import train_test_split

from src.text_preprocessing import clean_text
from src.train_model import train_fake_news_model, save_model
from src.evaluate_model import evaluate_model

def main():
    # Load dataset
    df = pd.read_csv("dataset/fake_news.csv")

    # Text preprocessing
    df['clean_text'] = df['text'].apply(clean_text)

    X = df['clean_text']
    y = df['label']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    # Train model
    model, vectorizer = train_fake_news_model(X_train, y_train)

    # Evaluate
    evaluate_model(model, vectorizer, X_test, y_test)

    # Save model
    save_model(model, vectorizer, "models/fake_news_model.pkl")

    # Sample prediction
    sample_news = "Breaking news claims miracle medicine discovered"
    sample_clean = clean_text(sample_news)
    sample_vec = vectorizer.transform([sample_clean])
    prediction = model.predict(sample_vec)

    print("\nSample News Prediction:")
    print("News:", sample_news)
    print("Prediction:", prediction[0])

if __name__ == "__main__":
    main()
