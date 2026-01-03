import numpy as np
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error

def evaluate_regression(model, X_test, y_test):
    print("RandomForest ML: evaluating regression...")

    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    return r2