import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

def load_regression_data(test_size=0.33, random_state=42):
    print("TabDPT-API: fetching data...")

    X, y = load_diabetes(return_X_y=True)

    # X = pd.DataFrame(data.data, columns=data.feature_names)
    # y = pd.Series(data.target)

    X, y = X[:4096], y[:4096]


    return train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )