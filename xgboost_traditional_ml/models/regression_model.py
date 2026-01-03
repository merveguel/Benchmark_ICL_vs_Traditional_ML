from xgboost import XGBRegressor

def train_rf_regressor(X_train, y_train, n_estimators=200, random_state=42):
    print("XGBoost ML: training model...")

    model = XGBRegressor(
        n_estimators=n_estimators,
        random_state=random_state
    )
    model.fit(X_train, y_train)
    return model