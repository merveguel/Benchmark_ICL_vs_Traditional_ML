from sap_rpt_oss import SAP_RPT_OSS_Regressor

def train_rf_regressor(X_train, y_train):
    print("SAP_RPT huggingface: training model...")

    model = SAP_RPT_OSS_Regressor(max_context_size=8192, bagging=8)
    model.fit(X_train, y_train)
    return model