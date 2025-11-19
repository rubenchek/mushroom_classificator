import os
import numpy as np
import streamlit as st
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model

# on recupere le chemin de l'app
script_dir = os.path.dirname(os.path.abspath(__file__))

# on initialise le chemin du modele
classifier_path = os.path.join(
    script_dir, "../../models/classifier/mushroom_classifier.h5"
)

# on charge le modele
classifier_model = load_model(classifier_path)

# on initialise les constantes
img_size_classifier = (64, 64)  # taille des images pour le classifier
seuil_classifier = 2 / 3  # seuil de detection du classifier


def resize_image(img, size, normalization=True):
    img_resized = image.smart_resize(img, size)
    if normalization:
        img_resized = img_resized / 255.0
    img_resized = np.expand_dims(img_resized, axis=0)
    return img_resized


def mushroom_or_not(image, threshold=seuil_classifier):
    image = resize_image(image, img_size_classifier)
    probabilities = classifier_model.predict(image, verbose=0)
    result = probabilities[0][0]
    if result > threshold:
        return True, result
    else:
        return False, result
