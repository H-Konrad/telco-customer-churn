import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.calibration import CalibratedClassifierCV

from src.preprocessing import clean_data, create_features, divide_features
from src.evaluation import evaluate_model

data_path = "data/clean_telco.parquet"

def split_data(data, target = "Churn", test_size = 0.2, random_state = 123):
    X = data.drop(columns = [target])
    y = data[target]

    return train_test_split(
        X,
        y,
        test_size = test_size,
        random_state = random_state,
        stratify = y
    )

def create_preprocessor(numerical_features, binary_features, categorical_features):
    return ColumnTransformer(
        transformers = [
            (
                "numerical",
                StandardScaler(),
                numerical_features
            ),
            (
                "binary",
                OrdinalEncoder(),
                binary_features
            ),
            (
                "categorical",
                OneHotEncoder(),
                categorical_features
            )
        ]
    )

def create_models(y_train, random_state = 123):
    scale_pos_weight = (y_train == 0).sum()/(y_train == 1).sum()

    models =  {
        "logistic_regression": LogisticRegression(
            random_state = random_state,
            class_weight = "balanced"
        ),
        "random_forest": RandomForestClassifier(
            random_state = random_state,
            class_weight = "balanced"
        ),
        "xgboost": XGBClassifier(
            random_state = random_state,
            scale_pos_weight = scale_pos_weight
        )
    }

    return models

def create_pipelines(models, preprocessor):
    pipelines = {}

    for name, model in models.items():
        pipelines[name] = Pipeline(
            steps = [
                ("preprocessor", preprocessor),
                ("model", model)
            ]
        )

    return pipelines

def optimise_model(model, params, X_train, y_train, scoring = "roc_auc", cv = 3):
    grid_search = GridSearchCV(
        estimator = model, 
        param_grid = params,
        scoring = scoring, 
        cv = cv,
        n_jobs = -1
    )

    grid_search.fit(X_train, y_train)

    print("\nBest Parameters:")
    print(grid_search.best_params_)

    return grid_search.best_estimator_

def calibrate_model(model, X_train, y_train, method = "sigmoid", cv = 3):
    calibrated_model = CalibratedClassifierCV(
        estimator = model,
        method = method, 
        cv = cv,
        ensemble = False,
        n_jobs = -1
    )

    calibrated_model.fit(
        X_train,
        y_train
    )

    return calibrated_model

def save_model(model, file_path):
    joblib.dump(model, file_path)



def main():
    data = pd.read_parquet(data_path)
    data = clean_data(data)
    data = create_features(data)

    X_train, X_test, y_train, y_test = split_data(data)
    numerical_features, binary_features, categorical_features = divide_features(X_train)

    preprocessor = create_preprocessor(
        numerical_features = numerical_features,
        binary_features = binary_features,
        categorical_features = categorical_features
    )

    models = create_models(y_train)
    pipelines = create_pipelines(
        models = models,
        preprocessor = preprocessor
    )

    parameters = {
        "random_forest": {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [2, 4, 6],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 3, 5]
        },

        "xgboost": {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [3, 5, 7],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__subsample": [0.5, 0.75, 1.0]
        }
    }

    for name, model in pipelines.items():

        print(f"\nTRAINING: {name}")

        model.fit(X_train, y_train)

        print("\nInitial Performance")
        evaluate_model(model, X_test, y_test)

        if name in parameters:
            print("\nOPTIMISATION")

            model = optimise_model(
                model = model,
                params = parameters[name],
                X_train = X_train,
                y_train = y_train
            )

            print("\nOptimised Performance")
            evaluate_model(model, X_test, y_test)

        save_model(
            model = model,
            file_path = f"models/uncalibrated/{name}.joblib"
        )

        calibrated_model = calibrate_model(
            model = model,
            X_train = X_train,
            y_train = y_train
        )

        save_model(
            model = calibrated_model,
            file_path = f"models/calibrated/{name}.joblib"
        )

if __name__ == "__main__":
    main()