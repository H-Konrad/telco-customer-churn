import pandas as pd

from sklearn.cluster import KMeans

def add_churn_probabilities(data, model):
    data = data.copy()
    X = data.drop(columns = ["Churn"])
    data["churn_probability"] = model.predict_proba(X)[:, 1]

    return data

def segment_customers(data, preprocessor, n_clusters = 4, random_state = 123):
    data = data.copy()
    X = preprocessor.fit_transform(data)

    model = KMeans(
        n_clusters = n_clusters,
        random_state = random_state,
        n_init = 10
    )

    data["segment"] = model.fit_predict(X)

    return data