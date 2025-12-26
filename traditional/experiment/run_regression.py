from traditional.data.regression_data import load_regression_data
from traditional.models.regression_model import train_rf_regressor
from traditional.evaluation.regression_metrics import evaluate_regression
from traditional.persistence.sklearn_io import save_model

X_train, X_test, y_train, y_test = load_regression_data()

model = train_rf_regressor(X_train, y_train)
mse = evaluate_regression(model, X_test, y_test)

print(f"Traditional ML MSE: {mse:.2f}")

# To store the model -> final model(checkpoint)
save_model(model, "traditional/artifacts/rf_classifier.joblib")