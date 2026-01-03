from xgboost import XGBClassifier

def train_rf_classifier(X_train, y_train, n_estimators=100, random_state=42):
    print("XGBoost ML: training model...")

    model = XGBClassifier(
        n_estimators=n_estimators,
        random_state=random_state
    )
    model.fit(X_train, y_train)
    return model