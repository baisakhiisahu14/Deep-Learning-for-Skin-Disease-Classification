import os
import random
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.image import (
    load_img,
    img_to_array
)

from tensorflow.keras.applications.efficientnet import (
    preprocess_input
)

from config import IMG_SIZE

LAST_CONV_LAYER_NAME = "top_conv"

def make_gradcam_heatmap(

    img_array,

    model,

    last_conv_layer_name,

    pred_index=None

):

    grad_model = tf.keras.models.Model(

        inputs=model.inputs,

        outputs=[
            model.get_layer(
                last_conv_layer_name
            ).output,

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

        tf.reduce_max(heatmap)
        + tf.keras.backend.epsilon()

    )


    return heatmap.numpy()
  
def show_gradcam(

    img_path,

    model,

    class_names,

    last_conv_layer_name=LAST_CONV_LAYER_NAME

):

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

        raise ValueError(
            "Could not read image: " + img_path
        )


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

def generate_gradcam_samples(

    model,

    val_generator,

    class_names,

    sample_count=10

):

    sample_count = min(

        sample_count,

        len(val_generator.filepaths)

    )


    sample_images = random.sample(

        val_generator.filepaths,

        sample_count

    )

    for img_path in sample_images:

        print("\nImage:", os.path.basename(img_path))
      
        show_gradcam(

            img_path,
            model,
            class_names,
            LAST_CONV_LAYER_NAME
        )
