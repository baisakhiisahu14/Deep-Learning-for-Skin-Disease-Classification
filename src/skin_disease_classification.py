
# ============================================================
# SKIN DISEASE CLASSIFICATION USING EFFICIENTNETB0
# ============================================================


# =========================
# 1. MOUNT GOOGLE DRIVE
# =========================

from google.colab import drive
drive.mount('/content/drive')


# =========================
# 2. IMPORT LIBRARIES
# =========================

import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import cv2

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing.image import load_img, img_to_array

from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input

from tensorflow.keras.layers import (
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    BatchNormalization
)

from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)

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


# =========================
# 3. CONFIGURATION
# =========================

dataset_path = "/content/drive/MyDrive/MINOR/MINOR/DATASET"

IMG_SIZE = 260
BATCH_SIZE = 32
EPOCHS = 5
FINE_TUNE_EPOCHS = 5
SEED = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

if not os.path.isdir(dataset_path):
    raise FileNotFoundError(
        f"Dataset directory not found: {dataset_path}"
    )

print("TensorFlow version:", tf.__version__)
print("GPU available:", tf.config.list_physical_devices('GPU'))


# =========================
# 4. DATA PREPROCESSING
# =========================

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=25,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    validation_split=0.2
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2
)


# =========================
# 5. TRAINING GENERATOR
# =========================

train_generator = train_datagen.flow_from_directory(
    dataset_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True,
    seed=SEED
)


# =========================
# 6. VALIDATION GENERATOR
# =========================

val_generator = val_datagen.flow_from_directory(
    dataset_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False,
    seed=SEED
)

class_names = list(train_generator.class_indices.keys())
NUM_CLASSES = train_generator.num_classes

print("\nClass indices:", train_generator.class_indices)
print("Number of classes:", NUM_CLASSES)
print("Training images:", train_generator.samples)
print("Validation images:", val_generator.samples)


# =========================
# 7. BUILD EFFICIENTNETB0
# =========================

base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Freeze pretrained layers

base_model.trainable = False

x = base_model.output

x = GlobalAveragePooling2D()(x)

x = BatchNormalization()(x)

x = Dense(
    256,
    activation="relu"
)(x)

x = Dropout(0.5)(x)

outputs = Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)

model = Model(
    inputs=base_model.input,
    outputs=outputs
)

model.summary()


# =========================
# 8. COMPILE MODEL
# =========================

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)


# =========================
# 9. CALLBACKS
# =========================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.3,
    patience=2,
    min_lr=1e-7
)


# =========================
# 10. INITIAL MODEL TRAINING
# =========================

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    callbacks=[early_stop, reduce_lr]
)


# =========================
# 11. FINE-TUNING
# =========================

base_model.trainable = True

# Freeze earlier layers and fine-tune
# the final 80 layers

for layer in base_model.layers[:-80]:
    layer.trainable = False

# Keep Batch Normalization layers frozen

for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history_fine = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=FINE_TUNE_EPOCHS,
    callbacks=[early_stop, reduce_lr]
)


# =========================
# 12. SAVE TRAINED MODEL
# =========================

model.save_weights(
    "/content/model_weights.weights.h5"
)

model.save(
    "/content/skin_disease_efficientnetb0.keras"
)

print("Model and weights saved successfully.")


# =========================
# 13. TRAINING ACCURACY
# =========================

train_accuracy = (
    history.history["accuracy"]
    + history_fine.history["accuracy"]
)

val_accuracy = (
    history.history["val_accuracy"]
    + history_fine.history["val_accuracy"]
)

plt.figure(figsize=(8, 5))

plt.plot(train_accuracy, label="Training Accuracy")
plt.plot(val_accuracy, label="Validation Accuracy")

plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()
plt.grid()
plt.show()


# =========================
# 14. TRAINING LOSS
# =========================

train_loss = (
    history.history["loss"]
    + history_fine.history["loss"]
)

val_loss = (
    history.history["val_loss"]
    + history_fine.history["val_loss"]
)

plt.figure(figsize=(8, 5))

plt.plot(train_loss, label="Training Loss")
plt.plot(val_loss, label="Validation Loss")

plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid()
plt.show()


# =========================
# 15. MODEL PREDICTION
# =========================

val_generator.reset()

predictions = model.predict(val_generator)

y_pred = np.argmax(predictions, axis=1)

y_true = val_generator.classes

print("Predictions generated successfully.")


# =========================
# 16. PERFORMANCE METRICS
# =========================

accuracy = accuracy_score(y_true, y_pred)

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


# =========================
# 17. CLASSIFICATION REPORT
# =========================

print("\nCLASSIFICATION REPORT\n")

print(
    classification_report(
        y_true,
        y_pred,
        labels=np.arange(NUM_CLASSES),
        target_names=class_names,
        zero_division=0
    )
)


# =========================
# 18. CONFUSION MATRIX
# =========================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=np.arange(NUM_CLASSES)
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

plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()
plt.show()


# =========================
# 19. ROC CURVE AND AUC
# =========================

y_true_bin = label_binarize(
    y_true,
    classes=np.arange(NUM_CLASSES)
)

plt.figure(figsize=(9, 7))

roc_auc_scores = {}

for i in range(NUM_CLASSES):

    if len(np.unique(y_true_bin[:, i])) < 2:
        print(f"ROC unavailable for {class_names[i]}")
        continue

    fpr, tpr, _ = roc_curve(
        y_true_bin[:, i],
        predictions[:, i]
    )

    roc_auc_scores[i] = auc(fpr, tpr)

    plt.plot(
        fpr,
        tpr,
        label=f"{class_names[i]} (AUC = {roc_auc_scores[i]:.3f})"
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
plt.show()


# =========================
# 20. GRAD-CAM IMPLEMENTATION
# =========================

last_conv_layer_name = "top_conv"

def make_gradcam_heatmap(
    img_array,
    model,
    last_conv_layer_name,
    pred_index=None
):

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[
            model.get_layer(last_conv_layer_name).output,
            model.output
        ]
    )

    with tf.GradientTape() as tape:

        conv_output, preds = grad_model(
            img_array,
            training=False
        )

        if pred_index is None:
            pred_index = tf.argmax(preds[0])

        class_channel = preds[:, pred_index]

    grads = tape.gradient(
        class_channel,
        conv_output
    )

    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )

    conv_output = conv_output[0]

    heatmap = conv_output @ pooled_grads[..., tf.newaxis]

    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
    )

    return heatmap.numpy()


# =========================
# 21. DISPLAY GRAD-CAM
# =========================

def show_gradcam(img_path):

    img = load_img(
        img_path,
        target_size=(IMG_SIZE, IMG_SIZE)
    )

    img_array = img_to_array(img)

    img_pre = preprocess_input(
        np.expand_dims(img_array, axis=0)
    )

    prediction = model.predict(
        img_pre,
        verbose=0
    )

    predicted_class = np.argmax(prediction[0])

    confidence = prediction[0][predicted_class]

    heatmap = make_gradcam_heatmap(
        img_pre,
        model,
        last_conv_layer_name,
        predicted_class
    )

    original_img = cv2.imread(img_path)

    if original_img is None:
        raise ValueError("Could not read image: " + img_path)

    original_img = cv2.cvtColor(
        original_img,
        cv2.COLOR_BGR2RGB
    )

    original_img = cv2.resize(
        original_img,
        (IMG_SIZE, IMG_SIZE)
    )

    heatmap = cv2.resize(
        heatmap,
        (IMG_SIZE, IMG_SIZE)
    )

    heatmap = np.uint8(255 * heatmap)

    heatmap_color = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    heatmap_color = cv2.cvtColor(
        heatmap_color,
        cv2.COLOR_BGR2RGB
    )

    superimposed_img = cv2.addWeighted(
        original_img,
        0.6,
        heatmap_color,
        0.4,
        0
    )

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(original_img)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(superimposed_img)

    plt.title(
        f"Grad-CAM: {class_names[predicted_class]}\n"
        f"Confidence: {confidence:.2%}"
    )

    plt.axis("off")

    plt.tight_layout()
    plt.show()


# =========================
# 22. GRAD-CAM ON 10 IMAGES
# =========================

sample_count = min(
    10,
    len(val_generator.filepaths)
)

sample_images = random.sample(
    val_generator.filepaths,
    sample_count
)

for img_path in sample_images:

    print("\nImage:", os.path.basename(img_path))

    show_gradcam(img_path)


# =========================
# 23. TEST A SINGLE IMAGE
# =========================

def predict_skin_disease(image_path):

    img = load_img(
        image_path,
        target_size=(IMG_SIZE, IMG_SIZE)
    )

    img_array = img_to_array(img)

    img_array = preprocess_input(
        np.expand_dims(img_array, axis=0)
    )

    prediction = model.predict(
        img_array,
        verbose=0
    )

    predicted_class = np.argmax(prediction[0])

    print("\nPrediction:", class_names[predicted_class])

    print(
        "Confidence:",
        f"{prediction[0][predicted_class] * 100:.2f}%"
    )

    print("\nClass probabilities:")

    for i, name in enumerate(class_names):
        print(
            f"{name}: {prediction[0][i] * 100:.2f}%"
        )


# Example:
# predict_skin_disease("/content/test.jpg")


# =========================
# 24. SAVE RESULTS
# =========================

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
    "/content/model_performance.csv",
    index=False
)

print("\nPROJECT EXECUTION COMPLETED SUCCESSFULLY.")
