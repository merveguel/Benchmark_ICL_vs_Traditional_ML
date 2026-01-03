from tabdpt import TabDPTClassifier

def train_rf_classifier(X_train, y_train):
    print("TabDPT-API: training model...")

    model = TabDPTClassifier()
    model.fit(X_train, y_train)
    return model