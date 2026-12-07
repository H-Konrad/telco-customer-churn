import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, RocCurveDisplay, roc_curve, precision_score, 
    recall_score, f1_score, ConfusionMatrixDisplay, precision_recall_curve, PrecisionRecallDisplay,
    roc_auc_score
)

def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, probabilities):.4f}")
    print(f"Confusion Matrix:\n{confusion_matrix(y_test, predictions)}")

def get_metrics(
        model,
        X_test,
        y_test
    ):
    predictions = model.predict(X_test)

    metrics = {
        "Accuracy": round(accuracy_score(y_test, predictions), 3),
        "Precision": round(precision_score(y_test, predictions), 3),
        "Recall": round(recall_score(y_test, predictions), 3),
        "F1 Score": round(f1_score(y_test, predictions), 3)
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
    title = None,
    label = None
    ):
    y_score = model.predict_proba(X_test)[:, 1]
    precision, recall, _ = precision_recall_curve(
        y_true = y_test,
        y_score = y_score,
        pos_label = model.classes_[1]
    )

    chart = PrecisionRecallDisplay(
        precision = precision,
        recall = recall,
        name = label
    )

    chart.plot(ax = ax)
    ax.set_title(title)

def plot_roc_auc(
    model, 
    X_test,
    y_test, 
    ax,
    title = None,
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

def plot_feature_importance(
        model,
        ax,
        title
    ):
    if title == "Logistic Regression":
        importances = np.abs(model.estimator_.named_steps["model"].coef_[0])
    else:
        importances = model.estimator_.named_steps["model"].feature_importances_

    preprocessor = model.estimator_.named_steps["preprocessor"]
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