import os
import sys
import base64
import pickle
import requests
import streamlit as st
import numpy as np
import streamlit.components.v1 as components
from PIL import Image
from io import BytesIO
from tensorflow.keras.preprocessing import image

# on ajoute le chemin du dossier parent au path pour pouvoir importer les modules
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(script_dir, ".."))
sys.path.append(parent_dir)

# on importe les fonctions des autres fichiers
from models.detection_model import detect_mushrooms_in_image, crop_image
from models.classifier_model import mushroom_or_not
from models.CNN_model import predict_label


@st.cache_data
def load_image_low_res(image_path, size=(100, 100)):
    img = Image.open(image_path)
    img = img.resize(size)
    return img


def load_image():
    uploaded_file = st.file_uploader(
        "Choisissez une image...", type=["jpg", "jpeg", "png"]
    )
    if uploaded_file is not None:
        img = image.load_img(uploaded_file)
        return img, None
    return None, None


@st.cache_data
def image_to_base64(img_array):
    img = image.array_to_img(img_array.astype("uint8"))
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return img_str


def display_image(img_array):
    img_base64 = image_to_base64(img_array)
    st.markdown(
        f"""
        <div style="display: flex; justify-content: center;">
            <img src="data:image/png;base64,{img_base64}" style="pointer-events: none; width: 100%;" />
        </div>
        """,
        unsafe_allow_html=True,
    )


# fonction pour obtenit l'ID de l'observation d'un champignon a partir de l'ID de l'image
@st.cache_data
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
    image_to_obs_path = os.path.join(script_dir, "../../references/dict_images.pkl")
    dict = pickle.load(open(image_to_obs_path, "rb"))
    # on verifie si l'ID est dans le dataframe
    if image_ID in dict.keys():
        observation_ID = dict[image_ID]
    return observation_ID


# fonction pour obtenir le nom d'un champignon a partir de son name_ID
@st.cache_data
def get_name(id):
    id_to_name_path = os.path.join(script_dir, "../../references/dict_names.pkl")
    dict = pickle.load(open(id_to_name_path, "rb"))
    name = ""
    if id in dict.keys():
        name = dict[id]
    return name


# fonction pour obtenir le nom d'un champignon a partir de son observation_ID
@st.cache_data
def get_obs_name(id):
    obs_to_name_path = os.path.join(
        script_dir, "../../references/dict_observations.pkl"
    )
    dict = pickle.load(open(obs_to_name_path, "rb"))
    name = ""
    if id in dict.keys():
        name_id = dict[id]
        name = get_name(name_id)
    return name


# fonction pour obtenir le name_ID d'un champignon a partir de son nom
@st.cache_data
def get_ID(name):
    name_to_id_path = os.path.join(
        script_dir, "../../references/dict_names_reverse.pkl"
    )
    dict = pickle.load(open(name_to_id_path, "rb"))
    id = 0
    if name in dict.keys():
        id = dict[name]
    return id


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


# fonction pour afficher les prédictions
def show_predictions():
    # on definit le chemin des exemples
    examples_path = os.path.abspath(os.path.join(script_dir, "../visualization/sample"))
    # on initialise la liste de choix
    options = [
        "Sélectionnez une option",
        "Ajouter une image",
        "Choisir un exemple d'images de Mushroom Observer",
    ]

    # fonction d'initialisation des variables
    def init():
        st.session_state["img"] = None
        st.session_state["img_filename"] = None
        st.session_state["selected_example"] = None
        st.session_state["img_cropped"] = None
        st.session_state["is_mushroom"] = None
        st.session_state["obs_name"] = None

    # on initialise les variables
    init()
    # on affiche le titre de la page et les onglets
    st.title("Prédictions")

    # initialisation des sections
    if "ex_detection" not in st.session_state:
        st.session_state["ex_detection"] = False
    if "ex_prediction" not in st.session_state:
        st.session_state["ex_prediction"] = False

    # on définit la premiere section
    st.write("Choix du fichier")
    selection = st.selectbox(
        "Sélectionnez une option", options, 0, label_visibility="collapsed"
    )

    if selection == "Ajouter une image":
        init()
        st.session_state["img"], st.session_state["img_filename"] = load_image()
        st.session_state["ex_detection"] = True
    elif selection == "Choisir un exemple d'images de Mushroom Observer":
        init()
        examples = os.listdir(examples_path)
        placeholder = st.empty()
        # on affiche les exemples en tant qu'icones
        with placeholder:
            cols = st.columns(4)
            for i, example in enumerate(examples):
                with cols[i % 4]:
                    img_ex_path = os.path.join(examples_path, example)
                    img_ex = load_image_low_res(img_ex_path)
                    display_image(np.array(img_ex))
                    if st.button(f"{example}", key=example, use_container_width=True):
                        st.session_state["selected_example"] = example
        if st.session_state["selected_example"] is not None:
            st.session_state["img"] = image.load_img(
                os.path.join(examples_path, st.session_state["selected_example"])
            )
            st.session_state["img_filename"] = st.session_state["selected_example"]
            st.session_state["ex_detection"] = True
            placeholder.empty()
        else:
            st.session_state["ex_detection"] = False
            st.session_state["ex_prediction"] = False

    # on definit la deuxieme section
    with st.expander(
        "Affichage et Détection", expanded=st.session_state["ex_detection"]
    ):
        if st.session_state["img"] is not None:
            col1, col2 = st.columns(2)
            with col1:
                st.info("Image originale")
                display_image(image.img_to_array(st.session_state["img"]))
            with col2:
                with st.spinner("Détection en cours..."):
                    scores, localisations = detect_mushrooms_in_image(
                        st.session_state["img"]
                    )
                if scores:
                    # s'il y a plusieurs detections, on prend celle avec le score le plus élevé
                    best_detection = np.argmax(scores)
                    localisation = localisations[best_detection]
                    # on crop l'image
                    img_array = image.img_to_array(st.session_state["img"])
                    st.session_state["img_cropped"] = crop_image(
                        img_array, *localisation
                    )
                    # on verifie si c'est un champignon
                    with st.spinner("Prédiction en cours..."):
                        st.session_state["is_mushroom"], proba = mushroom_or_not(
                            st.session_state["img_cropped"]
                        )
                    # on affiche les resultats
                    if st.session_state["is_mushroom"]:
                        st.success(
                            f"Champignon détecté avec une probabilité de {proba:.0%}"
                        )
                    else:
                        st.error(f"Objet détecté mais ce n'est pas un champignon")
                        st.session_state["ex_prediction"] = False
                    # on affiche l'image croppee
                    display_image(st.session_state["img_cropped"])
                    st.session_state["ex_prediction"] = True
                else:
                    st.error("Pas de champignon dans l'image")
                    st.session_state["ex_prediction"] = False

    # on definit la troisieme section
    with st.expander(
        "Prédiction de l'espèce", expanded=st.session_state["ex_prediction"]
    ):
        if st.session_state["is_mushroom"]:
            with st.spinner("Identification en cours..."):
                mushroom_name = predict_label(st.session_state["img_cropped"])
            mushroom_ID = get_ID(mushroom_name)
            if st.session_state["img_filename"] is not None:
                obs_ID = get_observation_ID(st.session_state["img_filename"])
                if obs_ID != 0:
                    st.session_state["obs_name"] = get_obs_name(obs_ID)
            col1, col2 = st.columns([3.5, 0.5])
            with col1:
                st.success(f"Le champignon détecté est un {mushroom_name}")
                if st.session_state["obs_name"] is not None:
                    st.info(
                        f"D'après Mushroom Observer le champignon est un {st.session_state['obs_name']}"
                    )
            with col2:
                display_image(st.session_state["img_cropped"])
            with st.spinner("Chargement des informations Mushroom Observer..."):
                display_mushroom_observer_page(mushroom_ID)
            with st.spinner("Chargement des informations Wikipedia..."):
                display_wikipedia_page(mushroom_name)
