from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from archive.modelling import ModelTraining

def create_models(
        data, 
        target,
        numerical_features,
        binary_features,
        categorical_features,
        random_state = 123
    ):
    scale_pos_weight = len(data[data[target] == 0]) / len(data[data[target] == 1])

    models = {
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

    model_classes = {}
    for name, model in models.items():
        model_classes[name] = ModelTraining(
            model = model,
            data = data,
            target = target,
            numerical_features = numerical_features,
            binary_features = binary_features,
            categorical_features = categorical_features
        )


    return model_classes