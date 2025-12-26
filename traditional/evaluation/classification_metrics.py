from sklearn.metrics import accuracy_score

def evaluate_classification(model, X_test, y_test):
    print("Traditional ML: evaluating classification...")

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    return accuracy