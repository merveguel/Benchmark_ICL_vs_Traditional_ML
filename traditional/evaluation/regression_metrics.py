from sklearn.metrics import mean_squared_error

def evaluate_regression(model, X_test, y_test):
    print("Traditional ML: evaluating regression...")

    y_pred = model.predict(X_test)
    return mean_squared_error(y_test, y_pred)