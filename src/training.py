import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)

from config import (
    EPOCHS,
    FINE_TUNE_EPOCHS,
    FINE_TUNE_LEARNING_RATE,
    MODEL_WEIGHTS_PATH,
    MODEL_SAVE_PATH
)

def create_callbacks():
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
    return [early_stop, reduce_lr]

def train_initial_model(
    model,
    train_generator,
    val_generator
):
  
    callbacks = create_callbacks()

    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=EPOCHS,
        callbacks=callbacks
    )
    return history

def fine_tune_model(
    model,
    base_model,
    train_generator,
    val_generator

):
  
    base_model.trainable = True
    for layer in base_model.layers[:-80]:
        layer.trainable = False
    for layer in base_model.layers:

        if isinstance(
            layer,
            tf.keras.layers.BatchNormalization
        ):
            layer.trainable = False

    model.compile(
        optimizer=Adam(
            learning_rate=FINE_TUNE_LEARNING_RATE
        ),
      
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks = create_callbacks()

    history_fine = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=FINE_TUNE_EPOCHS,
        callbacks=callbacks
    )
    return history_fine

def train_model(

    model,
    base_model,
    train_generator,
    val_generator
):
  
    print("\nINITIAL MODEL TRAINING")

    history = train_initial_model(
        model,
        train_generator,
        val_generator
    )
  
    print("\nSTARTING FINE-TUNING")

    history_fine = fine_tune_model(
        model,
        base_model,
        train_generator,
        val_generator
    )
    return model, history, history_fine

def save_trained_model(model):

    model.save_weights(
        MODEL_WEIGHTS_PATH
    )

    model.save(
        MODEL_SAVE_PATH
    )
    print("\nModel and weights saved successfully.")
