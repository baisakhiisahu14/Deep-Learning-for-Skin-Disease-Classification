import os
import random
import numpy as np
import tensorflow as tf

DATASET_PATH = "/content/drive/MyDrive/MINOR/MINOR/DATASET"

IMG_SIZE = 260
BATCH_SIZE = 32
EPOCHS = 5
FINE_TUNE_EPOCHS = 5

SEED = 42
INITIAL_LEARNING_RATE = 1e-4
FINE_TUNE_LEARNING_RATE = 1e-5
FINE_TUNE_LAYERS = 80
NUM_CLASSES = None

MODEL_WEIGHTS_PATH = "/content/model_weights.weights.h5"

MODEL_SAVE_PATH = "/content/skin_disease_efficientnetb0.keras"

RESULTS_PATH = "/content/model_performance.csv"

def set_seed():

    tf.random.set_seed(SEED)

    np.random.seed(SEED)

    random.seed(SEED)

def validate_dataset():

    if not os.path.isdir(DATASET_PATH):

        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_PATH}"
        )

    print("Dataset directory found successfully.")
