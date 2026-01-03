from skrub import TableVectorizer
from tabicl import TabICLClassifier
from sklearn.pipeline import make_pipeline

def train_rf_classifier(X_train, y_train):
    print("TabICL-API: training model...")

    pipeline = make_pipeline(
        TableVectorizer(),  # Automatically handles various data types
        TabICLClassifier()
    )

    pipeline.fit(X_train, y_train)
    return pipeline
