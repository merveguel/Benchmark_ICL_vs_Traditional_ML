from randomforest_traditional_ml.data.classification_data import (load_classification_data)
from randomforest_traditional_ml.models.classification_model import train_rf_classifier
from randomforest_traditional_ml.evaluation.classification_metrics import evaluate_classification
from randomforest_traditional_ml.persistence.sklearn_io import save_model

X_train, X_test, y_train, y_test = load_classification_data()

model = train_rf_classifier(X_train, y_train)
report = evaluate_classification(model, X_test, y_test)

# print(f"RandomForest ML Accuracy: {accuracy:.3f}")
print(report)

# To store the model -> final model(checkpoint)
save_model(model, "randomforest_traditional_ml/artifacts/rf_classifier.joblib")