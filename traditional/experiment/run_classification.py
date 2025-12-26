from traditional.data.classification_data import (load_classification_data)
from traditional.models.classification_model import train_rf_classifier
from traditional.evaluation.classification_metrics import evaluate_classification
from traditional.persistence.sklearn_io import save_model

X_train, X_test, y_train, y_test = load_classification_data()

model = train_rf_classifier(X_train, y_train)
accuracy = evaluate_classification(model, X_test, y_test)

print(f"Traditional ML Accuracy: {accuracy:.3f}")

# To store the model -> final model(checkpoint)
save_model(model, "traditional/artifacts/rf_classifier.joblib")