import os
import pickle
import numpy as np
import streamlit as st
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model

# on recupere le chemin de l'app
script_dir = os.path.dirname(os.path.abspath(__file__))

# on initialise le chemin du modele
cnn_path = os.path.join(script_dir, "../../models/Classification/CNN_Final.keras")

# on initialise le chemin du dictionnaire des labels
dict_path = os.path.join(script_dir, "../../models/Classification/dict_labels.pkl")

# on charge le modele
cnn_model = load_model(cnn_path)

# on charge le dictionnaire des labels
dict_labels = pickle.load(open(dict_path, "rb"))

# on initialise les constantes
img_size_CNN = (128, 128)  # taille des images pour le CNN
img_normalization = (
    False  # les images sont-elles normalisees ? dans le cas d'EfficientNet : non
)


def resize_image(img, size, normalization=True):
    img_resized = image.smart_resize(img, size)
    if normalization:
        img_resized = img_resized / 255.0
    img_resized = np.expand_dims(img_resized, axis=0)
    return img_resized


def predict_label(img):
    img = resize_image(img, img_size_CNN, img_normalization)
    prediction = cnn_model(img)
    mushroom_name = dict_labels[np.argmax(prediction)]
    return mushroom_name
