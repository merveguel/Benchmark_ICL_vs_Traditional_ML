from randomforest_traditional_ml.data.regression_data import load_regression_data
from randomforest_traditional_ml.models.regression_model import train_rf_regressor
from randomforest_traditional_ml.evaluation.regression_metrics import evaluate_regression
from randomforest_traditional_ml.persistence.sklearn_io import save_model

X_train, X_test, y_train, y_test = load_regression_data()

model = train_rf_regressor(X_train, y_train)
r2_score = evaluate_regression(model, X_test, y_test)

print(f"RandomForest ML MSE: {r2_score}")

# To store the model -> final model(checkpoint)
save_model(model, "randomforest_traditional_ml/artifacts/rf_classifier.joblib")