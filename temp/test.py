import argparse
import os
import base64
import sys
import requests
import streamlit as st
import numpy as np
import tensorflow as tf
import streamlit.components.v1 as components
from tensorflow.keras.preprocessing import image

sys.path.append("../")
from src.features.extract_name import get_ID

# on initialise les chemins des fichiers
classifier_path = "../models/classifier/mushroom_classifier.h5"
background_path = "../src/streamlit/background.jpg"

# on initialise les constantes
img_size_classifier = (64, 64)
seuil_classifier = 2 / 3


# fonction de chargement d'une image
def load_image(img_path=None):
    img = None
    if img_path:
        img = image.load_img(img_path)
    else:
        uploaded_file = st.file_uploader(
            "Choose an image...", type=["jpg", "jpeg", "png"]
        )
        if uploaded_file is not None:
            img = image.load_img(uploaded_file)
            st.session_state["uploaded_image"] = img
            st.experimental_rerun()

    return img


def resize_image(img, size):
    img = img.resize(size)
    img = image.img_to_array(img) / 255
    img = np.expand_dims(img, axis=0)
    return img


# fonction de prédiction champignon ou non
def predict(image, model, threshold):
    probabilities = model.predict(image)
    result = probabilities[0][0]
    if result > threshold:
        return True, result
    else:
        return False, result


# fonction de traitement d'une image
def process_image(img_path, size, model_path, threshold):
    image = load_image(img_path)
    image = resize_image(image, size)
    model = tf.keras.models.load_model(model_path)
    return predict(image, model, threshold)


# fonction de conversion d'une image en base64
def get_base64_encoded_image(file_path):
    with open(file_path, "rb") as file:
        encoded = base64.b64encode(file.read()).decode()
    return encoded


# application streamlit
def streamlit_app(model_path, size, threshold):
    # on change le fond de l'application
    encoded_image = get_base64_encoded_image(background_path)
    # on applique le style à l'application streamlit pour afficher l'image de fond et le texte en jaune
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: linear-gradient(rgba(0, 0, 0, 0.5), rgba(0, 0, 0, 0.5)), url("data:image/jpg;base64,{encoded_image}");
            background-size: cover;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6, .stApp p {{
            color: yellow;
        }}
        .stApp .stAlert {{
            color: yellow;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Reconnaissance de champignons")
    model = tf.keras.models.load_model(model_path)

    col1, col2 = st.columns([1, 1])

    with col1:
        if "uploaded_image" in st.session_state:
            image = st.session_state["uploaded_image"]
        else:
            image = load_image()

        if image is not None:
            st.image(image, caption="Uploaded Image.", use_column_width=True)
            st.markdown(
                """
                <style>
                [data-testid="stImage"] img {
                    border: 5px solid yellow;
                    padding: 5px;
                }
                </style>
                """,
                unsafe_allow_html=True,
            )

    with col2:
        if image is not None:
            image = resize_image(image, size)
            is_mushroom, probability = predict(image, model, threshold)
            if is_mushroom:
                st.success(f"Champignon à {probability*100:.0f}%.")
                st.info("A suivre...")
            else:
                st.error("Pas un champignon")

    mushroom_name = "Amanita smithiana"
    mushroom_ID = get_ID(mushroom_name)

    st.header(mushroom_name)
    # on affiche les informations sur le champignon de Mushroom Observer
    if mushroom_ID != 0:
        url = f"https://mushroomobserver.org/names/{mushroom_ID}"
        cookies = {"mo_user": "175891+11lzyihpwrnnyh7ooi9rnfml0er66lmtcsvibxcg"}
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
            "Accept-Language": "en-US,en;q=0.5",
            "Referer": "https://www.google.com/",
            "Connection": "keep-alive",
        }
        response = requests.get(url, cookies=cookies, headers=headers)
        if response.status_code == 200:
            iframe_html = f"""
                <html>
                    <head>
                        <base href="{url}">
                    </head>
                    <body>
                        {response.text}
                    </body>
                </html>
            """
            components.html(iframe_html, height=400, scrolling=True)

    # on affiche la page Wikipedia du champignon si elle existe
    if mushroom_name is not None:
        wiki_url = f"https://en.wikipedia.org/wiki/{mushroom_name.replace(' ', '_')}"
        response = requests.get(wiki_url)
        if response.status_code == 200:
            components.iframe(wiki_url, height=400, scrolling=True)


def main():
    parser = argparse.ArgumentParser(description="Mushroom Classifier")
    parser.add_argument("--image_path", type=str, help="Path to the image")
    parser.add_argument(
        "--classifier_path", type=str, default=classifier_path, help="Path to the model"
    )
    parser.add_argument(
        "--classifier_threshold",
        type=float,
        default=seuil_classifier,
        help="Probability threshold for classification",
    )
    parser.add_argument(
        "--classifier_size",
        type=tuple,
        default=img_size_classifier,
        help="Size to resize the image to",
    )
    args = parser.parse_args()

    if args.image_path:
        if not os.path.exists(args.image_path):
            print("Image path does not exist.")
            return

        is_mushroom, probability = process_image(
            args.image_path,
            args.classifier_size,
            args.classifier_path,
            args.classifier_threshold,
        )
        if is_mushroom:
            print(f"Champignon à {probability*100:.0f}%.")
            print("A suivre...")
        else:
            print("Pas un champignon")
    else:
        streamlit_app(
            args.classifier_path, args.classifier_size, args.classifier_threshold
        )


if __name__ == "__main__":
    main()
