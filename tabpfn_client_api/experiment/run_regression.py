from tabpfn_client_api.data.regression_data import load_regression_data
from tabpfn_client_api.models.regression_model import train_rf_regressor
from tabpfn_client_api.evaluation.regression_metrics import evaluate_regression
from tabpfn_client_api.access_token import access_token
from tabpfn_client_api.persistence.sklearn_io import save_model

X_train, X_test, y_train, y_test = load_regression_data()

model = train_rf_regressor(X_train, y_train)
r2_score = evaluate_regression(model, X_test, y_test)

print(f"TabPFN-Client MSE: {r2_score:.2f}")

# To store the model -> final model(checkpoint)
save_model(model, "tabpfn_client_api/artifacts/rf_classifier.joblib")