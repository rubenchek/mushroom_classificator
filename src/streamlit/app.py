# global imports
import os
import base64
import torch
import pickle
import requests
import streamlit as st
import numpy as np
import tensorflow as tf
import streamlit.components.v1 as components
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
from ultralytics import YOLO
from io import BytesIO
import sys
sys.path.append('C:\\Users\\pasca\\Miniconda3\\envs\\env_stream\\Lib\\site-packages')


# pour eviter les messages d'erreurs de tensorflow en cas ou la carte graphique n'est pas disponible
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# on recupere le chemin de l'app
script_dir = os.path.dirname(os.path.abspath(__file__))

# on initialise les chemins des fichiers
detector_path = os.path.join(
    script_dir,
    "../../models/detector/mushroom_detector_v001/weights/mushroom_detector_v001.pt",
)  # mushroom detector
classifier_path = os.path.join(
    script_dir, "../../models/classifier/mushroom_classifier.h5"
)  # mushroom classifier
cnn_path = os.path.join(
    script_dir, "../../models/Classification/CNN_Final.keras"
)  # CNN final
dict_path = os.path.join(
    script_dir, "../../models/Classification/dict_labels.pkl"
)  # dictionnaire des labels
id_to_name_path = os.path.join(
    script_dir, "../../references/dict_names.pkl"
)  # dictionnaire name_id -> text_name
name_to_id_path = os.path.join(
    script_dir, "../../references/dict_names_reverse.pkl"
)  # dictionnaire text_name -> name_id
image_to_obs_path = os.path.join(
    script_dir, "../../references/dict_images.pkl"
)  # dictionnaire image_id -> observation_id
obs_to_name_path = os.path.join(
    script_dir, "../../references/dict_observations.pkl"
)  # dictionnaire observation_id -> text_name
background_path = os.path.abspath(
    os.path.join(script_dir, "background.jpg")
)  # background image

# on initialise les constantes
confidence_threshold = 0.5  # Pourcentage de confiance du detecteur
padding = 0  # Marge autour du crop
img_size_classifier = (64, 64)  # taille des images pour le classifier
seuil_classifier = 2 / 3  # seuil de detection du classifier
img_size_CNN = (128, 128)  # taille des images pour le CNN
img_normalization = (
    False  # les images sont-elles normalisees ? dans le cas d'EfficientNet : non
)

# on initialise les variables
img = None  # image chargee
img_cropped = None  # image croppee
is_mushroom = False  # champignon predit par le classifier ?

# on charge les modeles
detector_model = YOLO(detector_path)
classifier_model = load_model(classifier_path)
cnn_model = load_model(cnn_path)


# fonction de conversion d'une image en base64
def get_base64_encoded_image(file_path):
    try:
        with open(file_path, "rb") as file:
            encoded = base64.b64encode(file.read()).decode()
        return encoded
    except Exception as e:
        st.error(f"Error encoding image: {e}")
        return None


# style pour afficher l'image de fond et le texte en jaune
def apply_style():
    encoded_image = get_base64_encoded_image(background_path)
    if encoded_image:
        st.markdown(
            f"""
            <style>
            .stApp {{
                background: linear-gradient(rgba(0, 0, 0, 0.25), rgba(0, 0, 0, 0.25)), url("data:image/jpg;base64,{encoded_image}");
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
            .stFileUploader label, .stFileUploader div {{
                color: red !important;
            }}
            </style>
            """,
            unsafe_allow_html=True,
        )


# fonction de chargement d'une image
def load_image(upload_placeholder):
    uploaded_file = st.file_uploader(
        "Choisissez une image...", type=["jpg", "jpeg", "png"]
    )
    if uploaded_file is not None:
        upload_placeholder.empty()
        img = image.load_img(uploaded_file)
        return img, uploaded_file.name
    return None, None


# fonction de conversion d'une image en base64
def image_to_base64(img_array):
    img = image.array_to_img(img_array.astype("uint8"))
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return img_str


# fonction pour afficher une image avec une bordure jaune
def display_image_with_border(img_array):
    img_base64 = image_to_base64(img_array)
    st.markdown(
        f"""
        <div style="display: flex; justify-content: center;">
            <img src="data:image/png;base64,{img_base64}" style="border: 10px solid yellow; padding: 5px;">
        </div>
        """,
        unsafe_allow_html=True,
    )


@torch.no_grad()
# fonction pour detecter les champignons dans une image
def detect_mushrooms_in_image(
    image, confidence_threshold, class_mushroom, save_txt=False
):
    results = detector_model(
        image, conf=confidence_threshold, save_txt=save_txt, stream=True, verbose=False
    )
    detected_scores = []
    detected_localisation = []

    for r in results:
        if (r.boxes.cls == torch.tensor([class_mushroom])).any():
            detected_scores.extend(r.boxes.conf.tolist())
            detected_localisation.extend(r.boxes.xywhn.tolist())

    return detected_scores, detected_localisation


# Fonction pour rogner les images
def crop_image(img, x_norm, y_norm, width_norm, height_norm, padding):
    """Rogner une image en utilisant des coordonnées normalisées (centre et dimensions)."""
    img_height, img_width = img.shape[:2]

    # Convertir les coordonnées normalisées en pixels
    x_center = int(x_norm * img_width)
    y_center = int(y_norm * img_height)
    width = int(width_norm * img_width)
    height = int(height_norm * img_height)

    # Ajouter le padding aux dimensions
    width += int(padding * img_width)
    height += int(padding * img_height)

    # Calculer les coordonnées du coin supérieur gauche
    x_start = x_center - (width // 2)
    y_start = y_center - (height // 2)

    # Assurer que les coordonnées ne sortent pas des limites de l'image
    x_start = max(0, x_start)
    y_start = max(0, y_start)
    x_end = min(x_start + width, img_width)
    y_end = min(y_start + height, img_height)

    # Rogner l'image
    cropped_img = img[y_start:y_end, x_start:x_end]
    return cropped_img


# fonction pour mettre l'image a la bonne taille avec normalisation
def resize_image(img, size, normalization=True):
    img_resized = image.smart_resize(img, size)
    if normalization:
        img_resized = img_resized / 255.0
    img_resized = np.expand_dims(img_resized, axis=0)
    return img_resized


# fonction de prédiction champignon ou non
def predict(image, threshold):
    probabilities = classifier_model.predict(image, verbose=0)
    result = probabilities[0][0]
    if result > threshold:
        return True, result
    else:
        return False, result


# fonction de prediction avec le CNN final
def predict_CNN(image, dict_path):
    prediction = cnn_model(image)
    dict_labels = pickle.load(open(dict_path, "rb"))
    mushroom_name = dict_labels[np.argmax(prediction)]
    return mushroom_name


# fonction pour obtenir le name_ID d'un champignon a partir de son nom
def get_ID(name):
    dict = pickle.load(open(name_to_id_path, "rb"))
    id = 0
    if name in dict.keys():
        id = dict[name]
    return id


# fonction pour obtenir le nom d'un champignon a partir de son name_ID
def get_name(id):
    dict = pickle.load(open(id_to_name_path, "rb"))
    name = ""
    if id in dict.keys():
        name = dict[id]
    return name


# fonction pour obtenir le nom d'un champignon a partir de son observation_ID
def get_obs_name(id):
    dict = pickle.load(open(obs_to_name_path, "rb"))
    name = ""
    if id in dict.keys():
        name_id = dict[id]
        name = get_name(name_id)
    return name


# fonction pour obtenit l'ID de l'observation d'un champignon a partir de l'ID de l'image
def get_observation_ID(image_ID):
    observation_ID = 0
    # on verifie si l'ID est un entier ou une chaine de caracteres
    if isinstance(image_ID, str):
        parts = image_ID.rsplit(".", 1)
        if len(parts) == 2:
            # on recupere l'ID avant le point
            image_ID = parts[0]
        # on verifie si l'ID est un entier
        if image_ID.isdigit():
            image_ID = int(image_ID)
        else:
            return observation_ID
    # on charge le dictionnaire image_id -> observation_id
    dict = pickle.load(open(image_to_obs_path, "rb"))
    # on verifie si l'ID est dans le dataframe
    if image_ID in dict.keys():
        observation_ID = dict[image_ID]
    return observation_ID


# fonction d'affichage de la page Mushroom Observer
def display_mushroom_observer_page(name_ID):
    url = f"https://mushroomobserver.org/names/{name_ID}"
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


# fonction d'affichage de la page Wikipedia
def display_wikipedia_page(mushroom_name):
    wiki_url = f"https://en.wikipedia.org/wiki/{mushroom_name.replace(' ', '_')}"
    response = requests.get(wiki_url)
    if response.status_code == 200:
        components.iframe(wiki_url, height=400, scrolling=True)


### corps principal de l'application ###
st.title("Reconnaissance de champignons")

# on definit les onglets et leurs placeholders
tab1, tab2, tab3 = st.tabs(["Chargement de l'image", "Détection", "CNN"])
upload_placeholder = tab1.empty()
detection_placeholder = tab2.empty()
cnn_placeholder = tab3.empty()

# onglet 1 : chargement de l'image
with tab1:
    apply_style()
    img, img_filename = load_image(upload_placeholder)
    if img is not None:
        # on reinitialise les variables
        img_cropped = None
        is_mushroom = False
        # on vide les placeholders
        detection_placeholder.empty()
        cnn_placeholder.empty()
        # on affiche l'image
        img_array = image.img_to_array(img)
        display_image_with_border(img_array)

# onglet 2 : detection
with tab2:
    apply_style()
    detection_placeholder = st.empty()
    if img is not None:
        with detection_placeholder.container():
            st.write("Détection de champignons en cours...")
        # on calcule les detections de champignons dans l'image
        scores, localisations = detect_mushrooms_in_image(img, confidence_threshold, 0)
        with detection_placeholder.container():
            if scores:
                st.success("Champignon dans l'image")
                # s'il y a plusieurs detections, on prend celle avec le score le plus élevé
                best_detection = np.argmax(scores)
                localisation = localisations[best_detection]
                # on crop l'image
                img_array = image.img_to_array(img)
                img_cropped = crop_image(img_array, *localisation, padding=padding)
                # on affiche l'image croppee
                display_image_with_border(img_cropped)
                # on redimensionne l'image pour le classifier
                img_resized = resize_image(img_cropped, img_size_classifier)
                # on predit si c'est un champignon ou non
                is_mushroom, probability = predict(img_resized, seuil_classifier)
                if is_mushroom:
                    st.success(f"Champignon à {probability*100:.0f}%.")
                else:
                    st.error("Pas un champignon")
            else:
                st.error("Pas de champignon dans l'image")

# onglet 3 : CNN
with tab3:
    apply_style()
    if img_cropped is not None and is_mushroom:
        with cnn_placeholder.container():
            st.write("Classification en cours...")
        # on redimensionne l'image pour le CNN final
        img_resized = resize_image(
            img_cropped, img_size_CNN, normalization=img_normalization
        )
        # on predit le champignon
        mushroom_name = predict_CNN(img_resized, dict_path)
        with cnn_placeholder.container():
            st.success(f"Champignon : {mushroom_name}")
            # on regarde si l'image provient de Mushroom Observer
            observation_ID = get_observation_ID(img_filename)
            if observation_ID != 0:
                st.info(f"Observation_ID correspondant à l'image : {observation_ID}")
                mushroom_name_from_observation = get_obs_name(observation_ID)
                if mushroom_name_from_observation != "":
                    st.info(
                        f"Nom du champignon correspondant à l'observation : {mushroom_name_from_observation}"
                    )
            # on recupere l'ID du champignon
            mushroom_ID = get_ID(mushroom_name)
            # on affiche la page Mushroom Observer
            display_mushroom_observer_page(mushroom_ID)
            # on affiche la page Wikipedia
            display_wikipedia_page(mushroom_name)
