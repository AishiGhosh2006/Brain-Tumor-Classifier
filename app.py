import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from PIL import Image

# Load model
model = tf.keras.models.load_model("brain_tumor_final_model.keras")

# Class names
class_names = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

st.set_page_config(page_title="Brain Tumor Classifier")

st.title("🧠 Brain Tumor MRI Classification")

uploaded_file = st.file_uploader(
    "Upload an MRI Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    img = Image.open(uploaded_file)

    st.image(img, caption="Uploaded MRI",width=True)

    img = img.resize((300,300))

    img = image.img_to_array(img)

    img = np.expand_dims(img, axis=0)

    img = img/255.0

    prediction = model.predict(img)

    index = np.argmax(prediction)

    confidence = np.max(prediction)*100

    st.success(f"Prediction: {class_names[index]}")

    st.write(f"Confidence: {confidence:.2f}%")