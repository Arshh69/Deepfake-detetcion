import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

# Load the trained model
model = tf.keras.models.load_model("deepfake_model.keras")

# Path to the image you want to test
img_path = "c:/Users/ASUS/Downloads/OIP.jpg"  # change this path to your test image

# Load and preprocess the image
img = image.load_img(img_path, target_size=(224, 224))

img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0) / 255.0

# Predict
prediction = model.predict(img_array)
confidence = prediction[0][0]  # extract the numeric prediction value

if confidence > 0.5:
    label = "REAL"
    confidence = confidence * 100
else:
    label = "FAKE"
    confidence = (1 - confidence) * 100

print(f"🧠 Prediction: {label} image (Confidence: {confidence:.2f}%)")
