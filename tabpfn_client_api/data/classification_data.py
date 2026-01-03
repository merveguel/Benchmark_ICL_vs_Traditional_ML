import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

def load_classification_data(test_size=0.2, random_state=42):
    print("TabPFN-Client: fetching data...")
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target)

    print("Unique labels:", np.unique(y))
    print("Number of classes:", len(np.unique(y)))

    return train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )