from tabdpt_api.data.classification_data import (load_classification_data)
from tabdpt_api.models.classification_model import train_rf_classifier
from tabdpt_api.evaluation.classification_metrics import evaluate_classification
from tabdpt_api.persistence.sklearn_io import save_model
from tabdpt_api.access_token import access_token
from transformers import AutoModel

X_train, X_test, y_train, y_test = load_classification_data()

model = train_rf_classifier(X_train, y_train)
accuracy = evaluate_classification(model, X_test, y_test)

print(f"TabDPT-API Accuracy: {accuracy:.3f}")

# To store the model -> final model(checkpoint)
save_model(model, "tabdpt_api/artifacts/rf_classifier.joblib")
