import os
import base64
import numpy as np
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from io import BytesIO
from PIL import Image
from tensorflow.keras.preprocessing import image

# on definit les chemins
script_dir = os.path.dirname(os.path.abspath(__file__))
img_path = os.path.abspath(
    os.path.join(script_dir, "../visualization/data_description/")
)

df_obs_initial = pd.read_csv(img_path + "/observations_1pGi0_sample.csv")
df_obs_latest = pd.read_csv(img_path + "/observations.csv", sep="\t")
df_taxo = pd.read_csv(img_path + "/taxonomie.csv", index_col=0)
df_cleaned = pd.read_csv(img_path + "/test_traitement_data_Pascal.csv")


# fonction pour convertir une image en base64
def image_to_base64(img_array):
    img = image.array_to_img(img_array.astype("uint8"))
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return img_str


# fonction pour afficher une image
def display_image(img_path, width=None, height=None, style_width=100, use_style=True):
    img_html = get_image_html(img_path, width, height, style_width, use_style)
    st.markdown(img_html, unsafe_allow_html=True)


# fonction pour recuperer une image sous forme img_html pour l'inclure dans un markdown
def get_image_html(img_path, width=None, height=None, style_width=100, use_style=True):
    img = Image.open(img_path)
    if width is not None or height is not None:
        if width is None:
            width = int(img.size[0] * height / img.size[1])
        elif height is None:
            height = int(img.size[1] * width / img.size[0])
        size = (width, height)
        img = img.resize(size)
    img_array = np.array(img)
    img_base64 = image_to_base64(img_array)
    if use_style:
        style = f"width:{style_width}%;"
    else:
        style = ""
    img_html = f'<div style="text-align: center;"><img src="data:image/png;base64,{img_base64}" alt="Image" style={style}>'
    return img_html


# fonction pour afficher un texte justifié
def write_text_justified(text):
    # on decoupe le texte en lignes
    lines = text.split("\n")
    # on initialise une liste pour stocker les lignes traitées
    processed_lines = []

    for line in lines:
        # on verifie si la ligne commence par un tiret
        if line.strip().startswith("- "):
            # on convertit la ligne en bullet point
            line = f"<li style='text-align: justify;'>{line.strip()[2:]}</li>"
        else:
            # on convertit la ligne en paragraphe justifié
            line = f"<div style='text-align: justify;'>{line}</div>"
        processed_lines.append(line)

    # on reconstitue le texte traité en une seule chaine
    processed_text = "\n".join(processed_lines)

    # s'il y a des bullet points, on entoure le texte de balises ul pour créer une liste non ordonnée
    if any(line.startswith("<li>") for line in processed_lines):
        processed_text = f"<ul>{processed_text}</ul>"

    # on affiche le texte traité
    st.markdown(processed_text, unsafe_allow_html=True)


def show_data_description():
    st.title("Description des données")
    st.write(
        "Pour améliorer la qualité de notre modèle, nous avons effectué plusieurs étapes de prétraitement :"
    )
    # on definit les onglets
    tabs = [
        "Présentation des données",
        "Exploration des données",
        "Taxonomie",
        "Dataset preprocessed",
    ]
    tab1, tab2, tab3, tab4 = st.tabs(tabs)
    with tab1:
        mushroom_observer()
    with tab2:
        data_exploration()
    with tab3:
        taxonomic_order()
    with tab4:
        preprocessed_dataset()


def mushroom_observer():
    st.header("Mushroom Observer")
    write_text_justified(
        "L’une des principales sources des données utilisée dans cette étude a été le site Mushroom Observer puis, afin de compléter \
        certaines informations manquantes, le site MycoBank."
    )
    display_image(img_path + "/MO_MB.png")

    st.write("")
    st.header("Base primaire")
    write_text_justified(
        "Voilà la base de données que nous avons pu récupérer depuis le site MushroomObserver:"
    )
    st.dataframe(df_obs_initial.head(10))

    # Afficher les pourcentages de NA
    st.write("")
    st.header("Analyse des données manquantes")
    write_text_justified(
        "Les premières constatations furent que nous disposions de beaucoup d’informations mais que celles-ci n’étaient pas forcément très \
        fiables ou utiles. Nous avons donc voulu étudier les données manquantes"
    )
    percent_missing = pd.DataFrame(
        {
            "Missing Percentage": (df_obs_initial.isna().mean() * 100)
            .round(2)
            .astype(str)
            + "%"
        }
    )
    st.dataframe(percent_missing.sort_values(by="Missing Percentage", ascending=False))

    # Répartition des labels
    st.header("Mise à jour du dataset")
    write_text_justified(
        """
    Le site Mushroom Observer a changé son accès aux données durant notre étude. En voici les changements et\
    les différents impacts que ce changement a eu dans notre étude. 
    """
    )
    st.dataframe(df_obs_latest.head(10))
    write_text_justified(
        """Nous avons pris comme hypothèse que les colonnes id, name_id et thumb_image_id correspondaient\
    respectivement aux colonnes observation_id, consensus_name_id et name_id du premier dataset (base primaire)."""
    )

    # display_image(img_path + "/dataframes.png")
    st.write("")
    st.header("Choix des colonnes pour le projet")
    write_text_justified(
        """
    Face à un nombre important de données manquantes et dans le cadre de notre objectif principal la création\
    d’un modèle de reconnaissance d’images — nous avons pris la décision de restreindre notre sélection de colonnes aux suivantes :
        - <b>consensus_name</b> : pour récupérer les labels (noms des espèces/genre/familles).
        - <b>consensus_rank</b> : pour identifier le niveau taxonomique associé.
        - <b>thumb_image_id</b> : pour collecter les images via un processus de web scraping.

    Ce choix garantit un dataset à la fois minimaliste et cohérent, tout en répondant aux exigences de notre projet.
    """
    )


def data_exploration():
    # Titre
    st.subheader("Rang taxonomiques")
    display_image(img_path + "/consensus_rank_level.png")
    st.subheader(
        "91,3% des observations de la base de données de Mushroom Observer sont au niveau Genus ou inférieur."
    )


def taxonomic_order():
    write_text_justified(
        """
    La taxonomie des champignons est hiérarchisée de la manière suivante: 
    """
    )
    # Charger l'image
    image = Image.open(img_path + "/taxonomic_order.png")
    st.image(image, use_container_width=False, width=600)
    # Texte
    write_text_justified(
        """
    Dans le cadre de notre projet il est important de définir quel rang taxonomique nous utiliserons pour faire nos prédictions.\
    Il n'est pas possible de récupérer l'arbre taxonomique de nos observation issues de MushroomObserver, nous avons donc récupérer\
    la base données de MycoBank que nous avons transformer afin de recréer les différents arbres taxonomiques.
    Voilà notre taxonomie finale:
    """
    )
    st.dataframe(df_taxo)


def preprocessed_dataset():
    st.header("Dataset final")
    write_text_justified(
        """
    Notre exploration de données nous a permis de préparer un dataset nettoyé composé de l'arbre taxonomique
    """
    )
    st.dataframe(df_cleaned.rename(columns={"image": "thumb_image_id"}))

    st.header("Détermination du rang taxonomique pour le label")

    write_text_justified(
        """
    Nous avons choisi de conserver le rang **espèce** comme label pour notre modèle, et ce pour plusieurs raisons :

    - <b>Spécificité et précision</b> : Ce niveau taxonomique permet de différencier des organismes très proches mais biologiquement distincts.
    - <b>Éviter les ambiguïtés des rangs supérieurs</b> : Les rangs taxonomiques supérieurs (genres, familles, ordres, etc.) regroupent souvent plusieurs espèces qui peuvent être visuellement très différentes.
    - <b>Pertinence pour l'utilisateur</b> : Le rang espèce est le plus pertinent pour les utilisateurs de notre modèle, qu'il s'agisse de mycologues, d'amateurs ou de cuisiniers souhaitant identifier un champignon spécifique.
    - <b>Stabilité taxonomique</b> : Le rang espèce est généralement indépendant des éventuelles révisions taxonomiques qui pourraient affecter les rangs supérieurs, garantissant une plus grande robustesse dans l'utilisation des labels.

    En choisissant ce niveau, nous
    maximisons à la fois la pertinence et la précision des prédictions de notre modèle.
    """
    )
    write_text_justified("")
    write_text_justified(
        """
    Voilà les répartition du nombre d'observation par espèce avant les étapes de preprocessing
    """
    )

    # Charger l'image
    image = Image.open(img_path + "/obs_by_species.png")
    st.image(image, use_container_width=False, width=900)
