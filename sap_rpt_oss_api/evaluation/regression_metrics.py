from sklearn.metrics import r2_score

def evaluate_regression(model, X_test, y_test):
    print("SAP_RPT huggingface: evaluating regression...")
    predictions = model.predict(X_test)
    r2 = r2_score(y_test, predictions)
    return r2