from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report

def evaluate_classification(model, X_test, y_test):
    print("TabPFN-Client: evaluating classification...")

    # Predict probabilities
    prediction_probabilities = model.predict_proba(X_test)

    # Predict labels
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    return accuracy