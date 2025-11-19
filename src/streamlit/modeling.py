import os
import base64
import pickle
import requests
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from io import BytesIO
from PIL import Image
from tensorflow.keras.preprocessing import image
from itertools import cycle

# on definit les chemins
script_dir = os.path.dirname(os.path.abspath(__file__))
img_path = os.path.abspath(os.path.join(script_dir, "../visualization/modeling"))
icons_path = os.path.abspath(
    os.path.join(script_dir, "../visualization/modeling/espece_icon")
)
model_path = os.path.abspath(os.path.join(script_dir, "../../models/Classification"))

# # on recupere les dictionnaires des statistiques de prediction et des thumb_image_id
# dict_pred = pickle.load(
#     open(os.path.join(img_path, "dict_espece_predictions.pkl"), "rb")
# )
# dict_thumb = pickle.load(open(os.path.join(img_path, "dict_espece_image.pkl"), "rb"))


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


def show_predictions(espece, dict_espece):
    # on recupere la bonne prediction
    if espece in dict_espece:
        predictions_real = dict_espece[espece]
    else:
        predictions_real = 0
    nb_predictions = sum(dict_espece.values())
    # on recupere les mauvaises predictions et on les classe par ordre decroissant
    dict_count_diff = {k: v for k, v in dict_espece.items() if k != espece}
    dict_count_diff = dict(
        sorted(dict_count_diff.items(), key=lambda item: item[1], reverse=True)
    )
    # on va afficher nb_colonnes en commencant par l'image de la classe name
    nb_colonnes = 6
    # on compte le nombre de lignes necessaires pour afficher toutes les images
    nb_lignes = len(dict_espece) // nb_colonnes
    if len(dict_espece) % nb_colonnes != 0:
        nb_lignes += 1
    # on cree le graphique
    fig, ax = plt.subplots(
        nb_lignes, nb_colonnes, figsize=(nb_colonnes * 5, nb_lignes * 5)
    )
    fig.patch.set_facecolor("#e7eeaa")
    ax = ax.flatten()
    image_path = os.path.join(icons_path, str(dict_thumb[espece]) + ".png")
    img = plt.imread(image_path)
    ax[0].imshow(img)
    ax[0].axis("off")
    # on affiche les autres images
    for i, (key, value) in enumerate(dict_count_diff.items()):
        image_path = os.path.join(icons_path, str(dict_thumb[key]) + ".png")
        img = plt.imread(image_path)
        ax[i + 1].imshow(img)
        ax[i + 1].axis("off")
        ax[i + 1].set_title(
            f"{key} - {value/nb_predictions:.1%}", color="red", fontsize=18
        )
    # on supprime les axes inutilises
    for i in range(len(dict_count_diff), len(ax)):
        ax[i].axis("off")
    # on ajuste le layout
    plt.subplots_adjust(
        top=0.9, bottom=0.1, left=0.05, right=0.95, hspace=0.4, wspace=0.2
    )
    plt.tight_layout()
    # on sauvegarde le graphique dans un buffer
    buf = BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)
    # on affiche le graphique
    img_base64 = base64.b64encode(buf.getvalue()).decode()
    img_html = f'<div style="text-align: left;"><img src="data:image/png;base64,{img_base64}" style="width:100%;">'
    st.markdown(img_html, unsafe_allow_html=True)


@st.cache_data()
def get_image_from_url(url):
    response = requests.get(url)
    return BytesIO(response.content)


def display_row_kindwise(row, height=285):
    # on affiche le label correspondant à l'image
    label_text = f"{row['labels']}"
    label_text = (
        f"<div style='text-align: center; font-size: 16px;'><b>{label_text}</b></div>"
    )
    # on recupere l'image au format html
    with st.spinner("Chargement image..."):
        image_html = get_image_html(
            get_image_from_url(row["url"]), height=100, use_style=False
        )
    # on calcule le taux de bonne prediction a partir du dict_pred
    if row["labels"] in dict_pred[row["labels"]]:
        pred = dict_pred[row["labels"]][row["labels"]] / sum(
            dict_pred[row["labels"]].values()
        )
    else:
        pred = 0
    pred_text_1 = f"bien prédit à {pred:.0%}"
    pred_text_1 = f"<div style='text-align: center; font-size: 12px; color: darkgreen'><b>{pred_text_1}</b></div>"
    pred_text_2 = f"<br>{row['label_pred']}"
    if row["labels"] == row["label_pred"]:
        color = "black"
    else:
        color = "red"
    pred_text_2 = f"<div style='text-align: left; font-size: 12px; color: {color}'>{pred_text_2}</div>"
    pred_text_3 = f"<br>KINDWISE : {row['name']} à {row['probability']:.0%} et {row['is_mushroom']:.0%} d'être un champignon"
    if row["labels"] == row["name"]:
        color = "black"
    else:
        color = "red"
    pred_text_3 = f"<div style='text-align: left; font-size: 12px; color: {color}'>{pred_text_3}</div>"

    combined_html = f"<div style='border: 2px solid darkgreen; padding: 10px; margin: 5px; height: {height}px;'>{label_text}{image_html}{pred_text_1}{pred_text_2}{pred_text_3}</div>"
    st.markdown(combined_html, unsafe_allow_html=True)


def show_modeling():

    st.title("Modélisation")

    tabs = [
        "Premiers essais",
        "Choix du modèle backbone",
        "Modèle final",
        # "Résultats sur le dataset test",
    ]

    tab1, tab2, tab3 = st.tabs(tabs)
    with tab1:
        show_tab1_premiers_essais()
    with tab2:
        show_tab2_choix_du_modele_backbone()
    with tab3:
        show_tab3_modele_final()
    # with tab4:
    #     show_tab4_resultats_sur_le_dataset_test()


def show_tab1_premiers_essais():

    write_text_justified(
        "Les CNN personnalisés construits pour l’expérimentaton variaient en profondeur (nombre de couches convolutives et pooling)\
        et incluaient des ajustements hyperparamétriques tels que :\
        \n- Taux de dropout\
        \n- Learning rate\
        \n- Nombre d’époques"
    )
    st.write("")
    write_text_justified("Voici un image générique du type de CNNS qu'on a utilisé :")

    with st.spinner("Chargement image..."):
        display_image(
            os.path.join(img_path, "basic_cnn2.jpg"),
            # width=500,
            # height=500,
            style_width=50,
        )

    write_text_justified(
        "Les performances initales des modèles personnalisés se sont révélées insatisfaisantes.\
        \n- Les taux de précision ne dépassaient pas 0,1 %, même après avoir exploré divers ajustements d’hyperparamètres\
        \n- Après un assidu filtrage des données on est arrivés à 6,9 % sur un dataset nettoyé"
    )


def show_tab2_choix_du_modele_backbone():

    write_text_justified(
        "En Computer Vision, l’extraction des caractéristiques d’image est une étape préliminaire\
        essentielle pour permettre aux modèles d’interpréter et comprendre le contenu d’une image afin\
        d’être capable d’effectuer des taches de détections, de classifications ou encore de segmentations."
    )
    st.write("")
    write_text_justified("Voici une demonstration de Feature Extraction avec un CNN :")

    with st.spinner("Chargement image..."):
        display_image(
            os.path.join(img_path, "convolutional_neural_network.png"), style_width=50
        )

    st.write("")
    write_text_justified(
        "Là réside l’importance des backbones, des réseaux de neurones convolutifs pré-entrainés sur un grand ensemble de données"
    )
    write_text_justified(
        "Dans notre cas on a utilisé :\
        \n- ResNet\
        \n- Inception\
        \n- VGG\
        \n- EfficientNet"
    )

    with st.spinner("Chargement image..."):
        display_image(os.path.join(img_path, "Bb_accuracy.png"), style_width=50)
    st.write("")
    st.markdown(
        """
        <div style='text-align: center; font-weight: bold; font-size: 18px;'>
            Fig: Tests backbones : Accuracy
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write(""), st.write(""), st.write(""), st.write(""), st.write(""), st.write(
        ""
    ), st.write("")

    with st.spinner("Chargement image..."):
        display_image(os.path.join(img_path, "Bb_val_accuracy.png"), style_width=50)
    st.write("")
    st.markdown(
        """
        <div style='text-align: center; font-weight: bold; font-size: 18px;'>
            Fig: Tests backbones : ValAccuracy
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write(""), st.write(""), st.write(""), st.write(""), st.write(""), st.write(
        ""
    ), st.write("")

    with st.spinner("Chargement image..."):
        display_image(os.path.join(img_path, "Bb_loss.png"), style_width=50)
    st.write("")
    st.markdown(
        """
        <div style='text-align: center; font-weight: bold; font-size: 18px;'>
            Fig: Tests backbones : Loss
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write(""), st.write(""), st.write(""), st.write(""), st.write(""), st.write(
        ""
    ), st.write("")

    with st.spinner("Chargement image..."):
        display_image(os.path.join(img_path, "Bb_val_loss.png"), style_width=50)
    st.write("")
    st.markdown(
        """
        <div style='text-align: center; font-weight: bold; font-size: 18px;'>
            Fig: Tests backbones : ValLoss
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write(""), st.write(""), st.write(""), st.write(""), st.write(""), st.write(
        ""
    ), st.write("")


def show_tab3_modele_final():
    write_text_justified(
        "Après l’ensemble des tests que nous avons effectués,\
        nous avons décidé d’entrainer un modèle à base d’EfficientNetV2B1 :"
    )
    st.write("")
    with st.spinner("Chargement image..."):
        display_image(os.path.join(img_path, "EffNetB2.jpg"), style_width=50)
    st.write("")
    st.subheader("Résultats Top 6 + 3 modèles moins performants")
    st.write("")
    df = pd.read_csv(os.path.join(img_path, "Synthese_modeles.csv"), sep=";")
    df["Unfrozen_Layers"] = df["Unfrozen_Layers"].astype(int)
    df = df.applymap(lambda x: x.replace(",", ".") if isinstance(x, str) else x)
    columns = ["DropOut_1", "DropOut_2", "Accuracy", "Val_Accuracy", "Loss", "Val_Loss"]
    for column in columns:
        df[column] = pd.to_numeric(df[column])
    df_st = df.style.format(
        {
            "DropOut_1": "{:.0%}",
            "DropOut_2": "{:.0%}",
            "Accuracy": "{:.2%}",
            "Val_Accuracy": "{:.2%}",
            "Loss": "{:.2f}",
            "Val_Loss": "{:.2f}",
        }
    )
    st.dataframe(df_st)
    st.write("")
    cols = cycle(st.columns(3))
    for iter, row in df.iterrows():
        with next(cols):
            display_row_models(iter, row)
            st.write("")


def display_row_models(iter, row, height=320):
    label_text = f"{row['Backbone']} - Acc {row['Accuracy']:.0%} - Val_Acc {row['Val_Accuracy']:.0%}"
    label_text = (
        f"<div style='text-align: center; font-size: 16px;'><b>{label_text}</b></div>"
    )
    # on recupere l'image au format html
    with st.spinner("Chargement image..."):
        image_html = get_image_html(
            os.path.join(img_path, f"models/{iter}.png"), height=250, use_style=False
        )
    combined_html = f"<div style='border: 2px solid black; padding: 10px; margin: 5px; height: {height}px;'>{label_text}<br>{image_html}</div>"
    st.markdown(combined_html, unsafe_allow_html=True)


# def show_tab4_resultats_sur_le_dataset_test():
#     with st.spinner("Chargement image..."):
#         display_image(
#             os.path.join(img_path, "examples_predictions.png"),
#         )

#     st.subheader("Analyse des erreurs")
#     # on recupere les noms des especes
#     especes = list(dict_pred.keys())
#     # on cree une dictionnaire avec les statistiques de bonne prediction
#     stats = {}
#     for espece in especes:
#         if espece in dict_pred[espece]:
#             stats[espece] = dict_pred[espece][espece] / sum(dict_pred[espece].values())
#         else:
#             stats[espece] = 0

#     col1, col2 = st.columns([1, 2])
#     with col1:
#         # on affiche une option pour classer par ordre alphabetique ou par taux de bonne prediction
#         st.session_state.sort_order = st.radio(
#             "Trier par", ["Alphabétique", "Taux de bonne prédiction"]
#         )
#         if st.session_state.sort_order == "Alphabétique":
#             sorted_especes = sorted(especes)
#         else:
#             sorted_especes = sorted(especes, key=lambda x: stats[x], reverse=True)
#     with col2:
#         # on affiche un menu deroulant pour choisir une espece avec le taux de bonne prediction
#         espece = st.selectbox(
#             "Choisissez une espèce (taux de bonne prédiction)",
#             sorted_especes,
#             format_func=lambda x: f"{x} ({stats[x]:.1%})",
#         )
#     # on va creer le graphique qui contient l'image de l'espece et les images des mauvaises predictions avec leur taux
#     placeholder = st.empty()
#     if espece in dict_pred:
#         dict_espece = dict_pred[espece]
#         with st.spinner("Creation graphique..."):
#             # on affiche le graphique
#             with placeholder:
#                 show_predictions(espece, dict_espece)
#     else:
#         placeholder.empty()

#     st.subheader("Comparaison avec www.kindwise.com/mushroom-id")
#     # on charge le dataframe avec les resultats de kindwise sur 100 images de notre dataset de test
#     df_kindwise = pd.read_csv(os.path.join(img_path, "df_test_API.csv"), index_col=0)
#     # on charge le dictionnaire avec les labels des especes
#     dict_labels = pickle.load(open(os.path.join(model_path, "dict_labels.pkl"), "rb"))
#     # on va remplacer les labels par les noms des especes pour les colonnes 'labels' et 'label_pred'
#     df_kindwise["labels"] = df_kindwise["labels"].map(dict_labels)
#     df_kindwise["label_pred"] = df_kindwise["label_pred"].map(dict_labels)
#     # on affiche les images avec les labels et les predictions
#     cols = cycle(st.columns(5))
#     for iter, row in df_kindwise.iterrows():
#         with next(cols):
#             display_row_kindwise(row)
#             st.write("")
