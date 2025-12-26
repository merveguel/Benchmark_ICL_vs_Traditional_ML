import joblib

def save_model(model, path):
    print("Traditional ML: saving model...")

    joblib.dump(model, path)

def load_model(path):
    return joblib.load(path)