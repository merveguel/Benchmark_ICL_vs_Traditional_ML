import joblib

def save_model(model, path):
    print("TabICL-API: saving model...")

    joblib.dump(model, path)

def load_model(path):
    return joblib.load(path)