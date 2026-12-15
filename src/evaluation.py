import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, RocCurveDisplay, roc_curve, precision_score, 
    recall_score, f1_score, ConfusionMatrixDisplay, precision_recall_curve, PrecisionRecallDisplay,
    roc_auc_score, average_precision_score, brier_score_loss, log_loss
)
from sklearn.calibration import CalibrationDisplay
import shap

def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, probabilities):.4f}")
    print(f"Confusion Matrix:\n{confusion_matrix(y_test, predictions)}")

def get_metrics(model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions),
        "Recall": recall_score(y_test, predictions),
        "F1 Score": f1_score(y_test, predictions),
        "Average Precision": average_precision_score(y_test, probabilities)
    }

    return metrics

def get_calibration_metrics(model, X_test, y_test):
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Brier Score": brier_score_loss(y_test, probabilities),
        "Log Loss": log_loss(y_test, probabilities),
        "ROC AUC": roc_auc_score(y_test, probabilities)
    }

    return metrics

def plot_confusion_matrix(
        model,
        X_test,
        y_test,
        ax,
        title
    ):
    predictions = model.predict(X_test)
    cm = confusion_matrix(
        y_true = y_test, 
        y_pred = predictions
    )

    chart =  ConfusionMatrixDisplay(
        confusion_matrix = cm,
        display_labels = ["Retained", "Churned"]
    )

    chart.plot(ax = ax)
    ax.set_title(title)
    ax.tick_params(axis = "y", rotation = 90)
    
def plot_precision_recall(
        model, 
        X_test,
        y_test, 
        ax,
        title = "Precision vs Recall",
        label = None
    ):
    y_score = model.predict_proba(X_test)[:, 1]

    average_precision = average_precision_score(
        y_true = y_test,
        y_score = y_score
    )

    precision, recall, _ = precision_recall_curve(
        y_true = y_test,
        y_score = y_score,
        pos_label = model.classes_[1]
    )

    chart = PrecisionRecallDisplay(
        precision = precision,
        recall = recall,
        average_precision = average_precision,
        name = label
    )

    chart.plot(ax = ax)
    ax.set_title(title)

def plot_roc_auc(
        model, 
        X_test,
        y_test, 
        ax,
        title = "ROC Curve Comparison",
        label = None
    ):
    y_score = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(
        y_true = y_test,
        y_score = y_score
    )
    fpr, tpr, _ = roc_curve(
        y_true = y_test, 
        y_score = y_score,
        pos_label = model.classes_[1]
    )

    chart = RocCurveDisplay(
        fpr = fpr,
        tpr = tpr,
        roc_auc = auc,
        name = label
    )

    chart.plot(ax = ax)
    ax.set_title(title)

def plot_calibration(
        model,
        X_test,
        y_test,
        ax,
        title,
        label
    ):
    CalibrationDisplay.from_estimator(
        estimator = model,
        X = X_test,
        y = y_test,
        n_bins = 10,
        strategy = "quantile",
        name = label,
        ax = ax
    )

    ax.set_title(title)

def plot_feature_importance(
        model,
        ax,
        title
    ):
    if title == "Logistic Regression":
        importances = np.abs(model.named_steps["model"].coef_[0])
    else:
        importances = model.named_steps["model"].feature_importances_

    preprocessor = model.named_steps["preprocessor"]
    column_names = preprocessor.get_feature_names_out()

    importance_df = pd.DataFrame({
        "Feature": column_names,
        "Importance": importances
    })

    importance_df["Feature"] = importance_df["Feature"].str.split("__").str[1]

    top_10 = importance_df.sort_values(
        by = "Importance",
        ascending = False
    ).head(10)

    ax.barh(
        y = top_10["Feature"],
        width = top_10["Importance"]
    )

    ax.set_title(f"Top 10 {title} Features")
    ax.set_ylabel("Feature")

def calculate_shap_values(model, X_test):
    preprocessor = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]
    X_transformed = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    feature_names = [name.split("__")[1] for name in feature_names]

    explainer = shap.TreeExplainer(
        model = estimator,
        feature_names = feature_names
    )
    
    shap_values = explainer(X_transformed)

    return shap_values