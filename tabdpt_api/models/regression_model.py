from tabdpt import TabDPTRegressor

def train_rf_regressor(X_train, y_train):
    print("TabDPT-API: training model...")

    model = TabDPTRegressor()
    model.fit(X_train, y_train)
    return model

