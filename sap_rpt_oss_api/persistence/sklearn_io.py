import joblib

def save_model(model, path):
    print("SAP_RPT huggingface: saving model...")

    joblib.dump(model, path)

def load_model(path):
    return joblib.load(path)