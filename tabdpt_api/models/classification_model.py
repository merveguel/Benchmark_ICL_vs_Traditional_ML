from tabpfn_client import init, TabPFNClassifier

def train_rf_classifier(X_train, y_train):
    print("TabDPT-API: training model...")

    model = TabPFNClassifier()
    model.fit(X_train, y_train)
    return model