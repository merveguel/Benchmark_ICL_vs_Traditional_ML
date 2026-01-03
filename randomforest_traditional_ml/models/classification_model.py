from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBRegressor

def train_rf_classifier(X_train, y_train, n_estimators=100, random_state=42):
    print("RandomForest ML: training model...")

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state
    )
    model.fit(X_train, y_train)
    return model