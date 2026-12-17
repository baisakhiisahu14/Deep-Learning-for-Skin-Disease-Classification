import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.efficientnet import preprocess_input

from config import IMG_SIZE


def predict_skin_disease(image_path, model, class_names):

    img = load_img(
        image_path,
        target_size=(IMG_SIZE, IMG_SIZE)
    )

    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    predictions = model.predict(img_array)

    predicted_index = np.argmax(predictions[0])
    predicted_class = class_names[predicted_index]
    confidence = predictions[0][predicted_index] * 100

    print("\nSkin Disease Prediction")
    print("-----------------------------")
    print("Predicted Disease:", predicted_class)
    print(f"Confidence: {confidence:.2f}%")

    print("\nClass Probabilities:")

    for i, class_name in enumerate(class_names):
        probability = predictions[0][i] * 100
        print(f"{class_name}: {probability:.2f}%")

    return predicted_class, confidence, predictions[0]
