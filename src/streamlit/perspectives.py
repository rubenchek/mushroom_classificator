import os
import base64
import pickle
import requests
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
from io import BytesIO
from PIL import Image
from tensorflow.keras.preprocessing import image
from itertools import cycle

# on definit les chemins
script_dir = os.path.dirname(os.path.abspath(__file__))
img_path = os.path.abspath(os.path.join(script_dir, "../visualization/perspectives"))
icons_path = os.path.abspath(
    os.path.join(script_dir, "../visualization/perspectives/espece_icon")
)
model_path = os.path.abspath(os.path.join(script_dir, "../../models/Classification"))

# on recupere les dictionnaires des statistiques de prediction et des thumb_image_id
dict_pred = pickle.load(
    open(os.path.join(img_path, "dict_espece_predictions.pkl"), "rb")
)
dict_thumb = pickle.load(open(os.path.join(img_path, "dict_espece_image.pkl"), "rb"))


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


def show_perspectives():
    st.title("Résultats et Perspectives")
    # on definit les onglets
    tabs = [
        "Résultats sur le dataset test",
        "Analyse des erreurs",
        "Comparaison avec Kindwise",
        "Analyse des résultats",
        "Perspectives",
    ]
    tab1, tab2, tab3, tab4, tab5 = st.tabs(tabs)
    with tab1:
        show_tab1()
    with tab2:
        show_tab2()
    with tab3:
        show_tab3()
    with tab4:
        show_tab4()
    with tab5:
        show_tab5()


def show_tab1():
    with st.spinner("Chargement image..."):
        display_image(
            os.path.join(img_path, "examples_predictions.png"),
        )


def show_tab2():
    st.subheader("Analyse des erreurs")
    # on recupere les noms des especes
    especes = list(dict_pred.keys())
    # on cree une dictionnaire avec les statistiques de bonne prediction
    stats = {}
    for espece in especes:
        if espece in dict_pred[espece]:
            stats[espece] = dict_pred[espece][espece] / sum(dict_pred[espece].values())
        else:
            stats[espece] = 0

    col1, col2 = st.columns([1, 2])
    with col1:
        # on affiche une option pour classer par ordre alphabetique ou par taux de bonne prediction
        st.session_state.sort_order = st.radio(
            "Trier par", ["Alphabétique", "Taux de bonne prédiction"]
        )
        if st.session_state.sort_order == "Alphabétique":
            sorted_especes = sorted(especes)
        else:
            sorted_especes = sorted(especes, key=lambda x: stats[x], reverse=True)
    with col2:
        # on affiche un menu deroulant pour choisir une espece avec le taux de bonne prediction
        espece = st.selectbox(
            "Choisissez une espèce (taux de bonne prédiction)",
            sorted_especes,
            format_func=lambda x: f"{x} ({stats[x]:.1%})",
        )
    # on va creer le graphique qui contient l'image de l'espece et les images des mauvaises predictions avec leur taux
    placeholder = st.empty()
    if espece in dict_pred:
        dict_espece = dict_pred[espece]
        with st.spinner("Creation graphique..."):
            # on affiche le graphique
            with placeholder:
                show_predictions(espece, dict_espece)
    else:
        placeholder.empty()


def show_tab3():
    # on charge le dataframe avec les resultats de kindwise sur 100 images de notre dataset de test
    df_kindwise = pd.read_csv(os.path.join(img_path, "df_test_API.csv"), index_col=0)
    # on charge le dictionnaire avec les labels des especes
    dict_labels = pickle.load(open(os.path.join(model_path, "dict_labels.pkl"), "rb"))
    # on va remplacer les labels par les noms des especes pour les colonnes 'labels' et 'label_pred'
    df_kindwise["labels"] = df_kindwise["labels"].map(dict_labels)
    df_kindwise["label_pred"] = df_kindwise["label_pred"].map(dict_labels)

    col1, col2 = st.columns(2)
    with col1:
        write_text_justified(
            "Aujourd'hui il existe de nombreuses applications proposant l'indentification de champignons à partir de photos ayant des taux \
                             de précision variables. <br><br>Ce phénomène a même commencé à inquiéter les mycologues, qui craignent que les utilisateurs inexpérimentés \
                             ne cueillent des champignons toxiques en se fiant à ces applications, au point que les médias ont commencé à en parler."
        )
        st.write("")
        with st.spinner("Chargement image..."):
            display_image(
                os.path.join(img_path, "wp_title.png"),
            )
        st.write("")
        write_text_justified(
            "Afin d'aprehender la qualité des résultats de notre modèle, nous avons comparé les prédictions de notre modèle avec celles de Kindwise, une application \
            d'identification de champignons en ligne. <br><br>Pour cela, nous avons utilisé un dataset de test de 100 images de notre base et effectuer des prédictions par \
            notre modèle et celui de Kindwise. <br><br>Pour chaque image, nous avons comparé les labels prédits par les deux modèles et les probabilités associées."
        )
        n_correct = df_kindwise["labels"].eq(df_kindwise["label_pred"]).sum()
        n_correct_kindwise = df_kindwise["name"].eq(df_kindwise["labels"]).sum()
        n_total = len(df_kindwise)
        st.write("")
        write_text_justified(
            f"<b>Résultats de notre modèle :</b> {n_correct} prédictions correctes sur {n_total}<br>\
            <b>Résultats de Kindwise :</b> {n_correct_kindwise} prédictions correctes sur {n_total}"
        )

    with col2:
        with st.spinner("Chargement image..."):
            display_image(
                os.path.join(img_path, "warning_anses.png"),
            )
        st.write("")
        write_text_justified(
            "<b>Avertissement de  l’Agence nationale de sécurité sanitaire, de l’alimentation, de l’environnement et du travail (Anses)</b>"
        )

    st.write("")
    st.subheader("Comparaison avec www.kindwise.com/mushroom-id")
    # on affiche un graphique avec les resultats de notre modele et de kindwise par tau de bonne prediction
    st.write("")
    with st.spinner("Chargement image..."):
        display_image(
            os.path.join(img_path, "kindwise.png"),
        )
    st.write("")
    # on affiche les images avec les labels et les predictions
    cols = cycle(st.columns(5))
    for iter, row in df_kindwise.iterrows():
        with next(cols):
            display_row_kindwise(row)
            st.write("")


def show_tab4():
    with st.spinner("Chargement image..."):
        display_image(
            os.path.join(img_path, "pareto_species.png"),
        )
    write_text_justified(
        "<br>Le diagramme de Pareto ci-dessus montre la distribution des erreurs de classification par espèce.\
            On constate que la courbe est assez proche de la droite, ce qui indique qu'il n'y a pas d'espèces qui se démarquent\
            nettement des autres en termes d'erreurs de classification. Cela suggère que les erreurs sont réparties de manière\
            relativement homogène entre les différentes espèces, sans qu'aucune ne soit particulièrement problématique.\
            <br><br>Pour essayez de comprendre pourquoi certaines espèces sont plus difficiles à classifier que d'autres,\
            nous avons analysé les erreurs de classification pour chaque espèce. Nous avons constaté que les erreurs étaient\
            souvent dues à des similitudes morphologiques entre les espèces, ce qui rend la classification plus difficile.\
            <br><br>Nous avons égelement regardé s'il existait une relation entre le pourcentage d'erreurs et le\
            nombre d'images par espèce."
    )
    st.write("")
    col1, col2 = st.columns(2)
    with col1:
        with st.spinner("Chargement image..."):
            display_image(
                os.path.join(img_path, "ratio_predictions_by_nb_images_species.png"),
            )
    with col2:
        with st.spinner("Chargement image..."):
            display_image(
                os.path.join(img_path, "ratio_predictions_by_nb_images_families.png"),
            )
    write_text_justified(
        "<br>Les graphiques ci-dessus montrent le pourcentage d'erreurs de classification en fonction du nombre d'images par \
        espèce et par famille. On constate que le nombre de photos par espèce n'a pas d'influence sur le pourcentage d'erreurs \
        suggèrant ainsi que la difficulté de classification n'est pas liée à la quantité de données disponibles. <br><br>Nous \
        avons regardé pour les espèces les mieux classifiées et les moins bien classifiées si les scores des modèles YOLO et \
        Classifier etait en correlation avec le taux de bonne prediction."
    )
    st.write("")
    col1, col2 = st.columns(2)
    with col1:
        with st.spinner("Chargement image..."):
            display_image(
                os.path.join(img_path, "ratio_predictions_by_mushroom_score.png"),
            )
    with col2:
        with st.spinner("Chargement image..."):
            display_image(
                os.path.join(img_path, "ratio_predictions_by_prob_classifier.png"),
            )
    write_text_justified(
        "<br>Les graphiques ci-dessus montrent que le score YOLO et le score Classifier ne sont pas corrélés avec \
        le taux de bonne prédiction. Cela suggère que la qualité de la détection des champignons et la qualité de la \
        classification ne sont pas liées. <br><br>En conclusion, il semble que la difficulté de classification des champignons \
        soit principalement liée à la qualité de données disponibles et à la complexité intrinsèque de la tâche de classification."
    )


def show_tab5():
    # Section 1 : Limitations
    st.header("Limitations et pistes d'améliorations")
    st.subheader("Qualité des Données")
    st.markdown(
        """
    - <b>Problèmes Identifiés :</b> 
        - <b>Labels incertains :</b>  Les incertitudes sur les labels, en particulier pour des classes morphologiquement proches, entraînent des difficultés pour obtenir une classification précise, réduisant la performance globale des modèles.
        - <b>Qualité d'images inégales</b> : Certaines images sont floues ou mal exposées, d'autres encore ne contiennent pas de champingons, rendant le dataset difficile à exploiter. Le temps consacré au prétraitement a limité l'exploration d'autres configurations de modèles.
    - <b>Pistes d'améliorations :</b>
        - <b>Validation des labels :</b> Une approche hybride de vérification des labels, combinant validation\
            humaine et automatisée, pourrait également être envisagée pour optimiser ce processus. 
        - <b>Sélection des images :</b> Améliorer nos modèles de sélections d'images contenant des champigons\
            entraînés sur un dataset personnalisé pour filtrer les images non pertinentes.
        - <b>Ajout de nouvelles sources :</b> Explorer des bases de données supplémentaires pour diversifier et enrichir le dataset.
    """,
        unsafe_allow_html=True,
    )

    st.subheader("Contraintes matérielles")
    st.markdown(
        """
    - <b>Problèmes Identifiés :</b>
        - <b>Résolution limitée :</b>  Les images réduites à 128x128 pixels perdent des détails essentiels pour discriminer certaines classes.\
            De plus des cette résolution est différentes des celles utilisées pour nos modèles backbone, rendant leurs efficacité sous-optimale.
        - <b>Complexité des modèles :</b>  Les contraintes matérielles imposent le choix de modèles légers, restreignant l'exploration de modèles plus complexes.
        - <b>Exploration limitée :</b> Les contraintes matérielles et temporelles ont limité l'exploration d'hyperparamètres et d'architectures avancées.
    - <b>Pistes d'améliorations :</b>
        - <b>Augmentation de la résolution des images :</b>  Passer à des images en 224x224 pixels ou plus pour capturer davantage de détails visuels et exploiter pleinement les modèles de transfert learning.
        - <b>Investir dans des ressources matérielles :</b> Utiliser des GPU/TPU plus performants pour permettre un entraînement plus rapide et tester des modèles avancés.
        - <b>Architectures complexes :</b>Travailler avec des configurations de modèles plus complexes, comme des architectures combinant plusieurs résolutions d’entrée (multi-scale input), afin de capturer des détails supplémentaires dans les images.
        - <b>Exploration systématique des hyperparamètres :</b> Utiliser des outils comme Optuna ou Hyperopt pour identifier automatiquement les meilleures configurations.  
    """,
        unsafe_allow_html=True,
    )

    st.subheader("Contexte Biologique et ajout de métadonnées")
    st.markdown(
        """
    - <b>Problèmes Identifiés :</b>
        - <b>Le visuel seul est insuffisant</b> : Même pour un expert, identifier un champignon à partir d'une seule photo est parfois impossible, surtout sans indications contextuelles.
    - <b>Pistes d'améliorations :</b>
        - <b>Captures sous différents angles</b> : Rajouter la capacité d'inclure plusieures photos permettant d'inclure le chapeau, les lamelles, le pied, et la base pour capturer des détails morphologiques.
        - <b>Contexte environnemental</b> : Ajouter des descriptions ou photos du sol, des arbres, ou de l’environnement immédiat.  
        - <b>Interactions écologiques</b> : Intégrer des informations sur les plantes ou autres espèces associées.  
        - <b>Ajout de Métadonnées</b> : Enrichir le dataset avec des informations supplémentaires, telles que la 
            - localisation géographique
            - la date et l'heure de la prise de photo
            - les conditions météorologiques
            - l'état de croissance
            - la taille
    """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        display_image(f"{img_path}/amanites-diff.jpg")


# amanite panthere et amanithe rhubesens deux especes qui se remblent en exemple
