import os
import json
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.resnet_v2 import preprocess_input

st.set_page_config(
    page_title="Street Food Image Classification",
    page_icon="🍔",
    layout="centered"
)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "streetfood_fixed.keras")
CLASS_PATH = os.path.join(os.path.dirname(__file__), "class_names.json")
IMG_SIZE = (224, 224)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_class_names():
    with open(CLASS_PATH, "r") as f:
        return json.load(f)

def preprocess_image(image: Image.Image):
    image = image.convert("RGB")
    image = image.resize(IMG_SIZE)
    img_array = np.array(image, dtype=np.float32)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def pretty_label(label: str) -> str:
    return label.replace("_", " ").title()

def food_emoji(label: str) -> str:
    emoji_map = {
        "falafel": "🧆",
        "burger": "🍔",
        "pani_puri": "🥙",
        "pretzel": "🥨",
        "shawarma": "🌯",
        "hot_dog": "🌭",
        "tacos": "🌮",
        "crepes": "🥞",
        "pad_thai": "🍜",
    }
    return emoji_map.get(label, "🍽️")

model = load_model()
CLASS_NAMES = load_class_names()

st.title("🍔 Street Food Image Classification")
st.caption("Upload a street food image and get the top predictions from the model.")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    col1, col2 = st.columns([1.1, 0.9])

    with col1:
        st.image(image, caption="Uploaded Image", use_container_width=True)

    with col2:
        st.markdown("### Ready to classify")
        st.write("The app predicts the most likely street food class and shows the top 3 probabilities.")

        if st.button("Predict", use_container_width=True):
            x = preprocess_image(image)
            preds = model.predict(x, verbose=0)[0]

            pred_idx = int(np.argmax(preds))
            pred_label = CLASS_NAMES[pred_idx]
            confidence = float(preds[pred_idx])

            st.markdown("### Prediction Result")
            st.success(f"{food_emoji(pred_label)} **{pretty_label(pred_label)}**")
            st.metric("Confidence", f"{confidence:.2%}")

            top_indices = preds.argsort()[-3:][::-1]

            st.markdown("### Top 3 Predictions")
            rank_cols = st.columns(3)

            for rank, i in enumerate(top_indices):
                label = CLASS_NAMES[i]
                prob = float(preds[i])

                with rank_cols[rank]:
                    st.markdown(
                        f"**#{rank + 1}**  \n"
                        f"{food_emoji(label)} {pretty_label(label)}  \n"
                        f"**{prob:.2%}**"
                    )
                    st.progress(min(max(prob, 0.0), 1.0))

            st.markdown("### Probability Breakdown")
            chart_data = {
                "Class": [pretty_label(name) for name in CLASS_NAMES],
                "Probability": [float(p) for p in preds[:len(CLASS_NAMES)]],
            }
            st.bar_chart(chart_data, x="Class", y="Probability", use_container_width=True)

st.caption("This app uses the exact class order saved during training.")