from sklearn.metrics import accuracy_score

def evaluate_classification(model, X_test, y_test):
    print("SAP_RPT huggingface: evaluating classification...")

    # Predict probabilities
    prediction_probabilities = model.predict_proba(X_test)

    # Predict labels
    predictions = model.predict(X_test)
    return accuracy_score(y_test, predictions)