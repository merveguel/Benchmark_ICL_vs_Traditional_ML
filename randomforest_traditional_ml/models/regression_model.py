from sklearn.ensemble import RandomForestRegressor

def train_rf_regressor(X_train, y_train, n_estimators=200, random_state=42):
    print("RandomForest ML: training model...")

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state
    )
    model.fit(X_train, y_train)
    return model