from sklearn.metrics import accuracy_score, classification_report

def evaluate_model(model, vectorizer, X_test, y_test):
    X_test_vec = vectorizer.transform(X_test)
    predictions = model.predict(X_test_vec)

    print("\nModel Accuracy:", accuracy_score(y_test, predictions))
    print("\nClassification Report:\n")
    print(classification_report(y_test, predictions))
