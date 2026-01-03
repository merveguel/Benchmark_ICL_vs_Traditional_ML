from sap_rpt_oss_api.data.classification_data import (load_classification_data)
from sap_rpt_oss_api.models.classification_model import train_rf_classifier
from sap_rpt_oss_api.evaluation.classification_metrics import evaluate_classification
from sap_rpt_oss_api.persistence.sklearn_io import save_model
from transformers import AutoModel

X_train, X_test, y_train, y_test = load_classification_data()

model = train_rf_classifier(X_train, y_train)
report = evaluate_classification(model, X_test, y_test)

# print(f"SAP_RPT huggingface Accuracy: {accuracy:.3f}")
print(report)

# To store the model -> final model(checkpoint)
save_model(model, "sap_rpt_oss_api/artifacts/rf_classifier.joblib")
