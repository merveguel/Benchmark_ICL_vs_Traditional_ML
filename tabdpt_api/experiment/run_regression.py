from tabdpt_api.data.regression_data import load_regression_data
from tabdpt_api.models.regression_model import train_rf_regressor
from tabdpt_api.evaluation.regression_metrics import evaluate_regression
from tabdpt_api.access_token import access_token
from tabdpt_api.persistence.sklearn_io import save_model

X_train, X_test, y_train, y_test = load_regression_data()

model = train_rf_regressor(X_train, y_train)
mse = evaluate_regression(model, X_test, y_test)

print(f"TabDPT-API MSE: {mse:.2f}")

# To store the model -> final model(checkpoint)
save_model(model, "tabdpt_api/artifacts/rf_classifier.joblib")