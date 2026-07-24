import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, confusion_matrix, RocCurveDisplay, roc_curve, precision_score, 
    recall_score, f1_score, ConfusionMatrixDisplay, precision_recall_curve, PrecisionRecallDisplay,
    roc_auc_score
)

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
