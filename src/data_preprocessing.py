import os
import tensorflow as tf

from google.colab import drive

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from tensorflow.keras.applications.efficientnet import preprocess_input

from config import (
    DATASET_PATH,
    IMG_SIZE,
    BATCH_SIZE,
    SEED
)

def mount_google_drive():

    drive.mount('/content/drive')

def validate_dataset():

    if not os.path.isdir(DATASET_PATH):

        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_PATH}"
        )

    print("Dataset directory found successfully.")

def create_data_generators():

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

    train_generator = train_datagen.flow_from_directory(

        DATASET_PATH,

        target_size=(IMG_SIZE, IMG_SIZE),

        batch_size=BATCH_SIZE,

        class_mode="categorical",

        subset="training",

        shuffle=True,

        seed=SEED
    )

    val_generator = val_datagen.flow_from_directory(

        DATASET_PATH,

        target_size=(IMG_SIZE, IMG_SIZE),

        batch_size=BATCH_SIZE,

        class_mode="categorical",

        subset="validation",

        shuffle=False,

        seed=SEED
    )

    class_names = list(
        train_generator.class_indices.keys()
    )

    num_classes = train_generator.num_classes

    print("\nClass indices:", train_generator.class_indices)

    print("Number of classes:", num_classes)

    print("Training images:", train_generator.samples)

    print("Validation images:", val_generator.samples)


    return train_generator, val_generator, class_names, num_classes
