import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load trained model
model = tf.keras.models.load_model("brain_tumor_final_model.keras")

# Class names
class_names = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

# Image path
img_path = "test.jpg"

# Load image (IMPORTANT: use 300x300)
img = image.load_img(img_path, target_size=(300, 300))

# Convert to array
img = image.img_to_array(img)

# Add batch dimension
img = np.expand_dims(img, axis=0)

# Normalize
img = img / 255.0

# Predict
prediction = model.predict(img)

index = np.argmax(prediction)

print("Prediction :", class_names[index])
print("Confidence :", round(np.max(prediction) * 100, 2), "%")