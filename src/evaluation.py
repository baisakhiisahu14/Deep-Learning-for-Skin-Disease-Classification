import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc
)

from sklearn.preprocessing import label_binarize

from config import RESULTS_PATH

RESULTS_DIR = os.path.dirname(RESULTS_PATH)

os.makedirs(RESULTS_DIR, exist_ok=True)

def plot_training_accuracy(history, history_fine):

    train_accuracy = (
        history.history["accuracy"]
        + history_fine.history["accuracy"]
    )

    val_accuracy = (
        history.history["val_accuracy"]
        + history_fine.history["val_accuracy"]
    )

    plt.figure(figsize=(8, 5))

    plt.plot(
        train_accuracy,
        label="Training Accuracy"
    )

    plt.plot(
        val_accuracy,
        label="Validation Accuracy"
    )

    plt.title("Model Accuracy")

    plt.xlabel("Epoch")

    plt.ylabel("Accuracy")

    plt.legend()

    plt.grid()

    plt.savefig(
        os.path.join(RESULTS_DIR, "accuracy.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    plt.close()

def plot_training_loss(history, history_fine):

    train_loss = (
        history.history["loss"]
        + history_fine.history["loss"]
    )

    val_loss = (
        history.history["val_loss"]
        + history_fine.history["val_loss"]
    )

    plt.figure(figsize=(8, 5))

    plt.plot(
        train_loss,
        label="Training Loss"
    )

    plt.plot(
        val_loss,
        label="Validation Loss"
    )

    plt.title("Model Loss")

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.legend()

    plt.grid()

    plt.savefig(
        os.path.join(RESULTS_DIR, "loss.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    plt.close()

def generate_predictions(model, val_generator):

    val_generator.reset()

    predictions = model.predict(val_generator)

    y_pred = np.argmax(
        predictions,
        axis=1
    )

    y_true = val_generator.classes

    print("Predictions generated successfully.")

    return predictions, y_pred, y_true

def calculate_metrics(y_true, y_pred):

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    print("\nMODEL PERFORMANCE")

    print("-------------------------")

    print("Accuracy:", round(accuracy, 4))

    print("Precision:", round(precision, 4))

    print("Recall:", round(recall, 4))

    print("F1 Score:", round(f1, 4))

    return accuracy, precision, recall, f1

def generate_classification_report(
    y_true,
    y_pred,
    class_names
):

    print("\nCLASSIFICATION REPORT\n")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=np.arange(len(class_names)),
            target_names=class_names,
            zero_division=0
        )
    )

def plot_confusion_matrix(
    y_true,
    y_pred,
    class_names
):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(len(class_names))
    )

    plt.figure(figsize=(9, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title("Confusion Matrix - EfficientNetB0")

    plt.xlabel("Predicted Class")

    plt.ylabel("Actual Class")

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.yticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        os.path.join(RESULTS_DIR, "confusion_matrix.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    plt.close()

def plot_roc_curve(
    y_true,
    predictions,
    class_names
):

    num_classes = len(class_names)

    y_true_bin = label_binarize(
        y_true,
        classes=np.arange(num_classes)
    )

    if num_classes == 2:

        y_true_bin = np.column_stack([
            1 - y_true_bin[:, 0],
            y_true_bin[:, 0]
        ])

    plt.figure(figsize=(9, 7))

    roc_auc_scores = {}

    for i in range(num_classes):

        if len(np.unique(y_true_bin[:, i])) < 2:

            print(
                f"ROC unavailable for {class_names[i]}"
            )

            continue

        fpr, tpr, _ = roc_curve(
            y_true_bin[:, i],
            predictions[:, i]
        )

        roc_auc_scores[i] = auc(fpr, tpr)

        plt.plot(
            fpr,
            tpr,
            label=(
                f"{class_names[i]} "
                f"(AUC = {roc_auc_scores[i]:.3f})"
            )
        )

    plt.plot(
        [0, 1],
        [0, 1],
        "k--",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title("Multi-Class ROC Curve - EfficientNetB0")

    plt.legend(loc="lower right")

    plt.grid()

    plt.savefig(
        os.path.join(RESULTS_DIR, "roc_curve.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    plt.close()

    return roc_auc_scores
  
def save_results(
    accuracy,
    precision,
    recall,
    f1
):

    results = pd.DataFrame({

        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ],

        "Value": [
            accuracy,
            precision,
            recall,
            f1
        ]

    })

    print("\nFINAL RESULTS")

    print(results)

    results.to_csv(
        RESULTS_PATH,
        index=False
    )

    print("\nResults saved successfully.")

def evaluate_model(
    model,
    history,
    history_fine,
    val_generator,
    class_names
):

    print("\nSTARTING MODEL EVALUATION")

    plot_training_accuracy(
        history,
        history_fine
    )

    plot_training_loss(
        history,
        history_fine
    )

    predictions, y_pred, y_true = generate_predictions(
        model,
        val_generator
    )

    accuracy, precision, recall, f1 = calculate_metrics(
        y_true,
        y_pred
    )
  
    generate_classification_report(
        y_true,
        y_pred,
        class_names
    )

    plot_confusion_matrix(
        y_true,
        y_pred,
        class_names
    )

    roc_auc_scores = plot_roc_curve(
        y_true,
        predictions,
        class_names
    )

    save_results(
        accuracy,
        precision,
        recall,
        f1
    )

    print("\nMODEL EVALUATION COMPLETED.")

    return predictions, y_pred, y_true, roc_auc_scores
