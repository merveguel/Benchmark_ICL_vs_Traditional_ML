from tabpfn_client import init, TabPFNRegressor

def train_rf_regressor(X_train, y_train):
    print("TabPFN-Client: training model...")

    model = TabPFNRegressor()
    model.fit(X_train, y_train)
    return model