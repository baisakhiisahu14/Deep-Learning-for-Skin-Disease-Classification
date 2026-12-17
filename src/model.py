import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import (
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    BatchNormalization
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from config import (
    IMG_SIZE,
    INITIAL_LEARNING_RATE
)
def build_model(NUM_CLASSES):

    base_model = EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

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
    return model, base_model

def compile_model(model):

    model.compile(
        optimizer=Adam(
            learning_rate=INITIAL_LEARNING_RATE
        ),

        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    print("Model compiled successfully.")
