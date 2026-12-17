
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from config import set_seed
from data_preprocessing import (
    mount_google_drive,
    validate_dataset,
    create_data_generators
)
from model import build_model, compile_model
from training import train_model, save_trained_model
from evaluation import evaluate_model
from explainability import generate_gradcam_samples
from inference import predict_skin_disease


def main():

    mount_google_drive()

    set_seed()

    validate_dataset()

    train_generator, val_generator, class_names, num_classes = create_data_generators()

    model, base_model = build_model(num_classes)

    compile_model(model)

    model, history, history_fine = train_model(
        model,
        base_model,
        train_generator,
        val_generator
    )

    save_trained_model(model)

    evaluate_model(
        model,
        history,
        history_fine,
        val_generator,
        class_names
    )

    generate_gradcam_samples(
        model,
        val_generator,
        class_names
    )

    print("\nSkinSense AI pipeline completed successfully.")


if __name__ == "__main__":
    main()
