import os
import base64
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from io import BytesIO
from PIL import Image
from tensorflow.keras.preprocessing import image


# on ajoute le chemin du dossier parent au path pour pouvoir importer les modules
script_dir = os.path.dirname(os.path.abspath(__file__))
img_path = os.path.abspath(os.path.join(script_dir, "../visualization/preprocessing"))


def image_to_base64(img_array):
    img = image.array_to_img(img_array.astype("uint8"))
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return img_str


def display_image(img_path, width=None, height=None, style_width=100):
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
    style = f"width:{style_width}%;"
    img_html = f'<div style="text-align: center;"><img src="data:image/png;base64,{img_base64}" alt="Image" style={style}>'
    st.markdown(img_html, unsafe_allow_html=True)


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


def show_preprocessing():
    st.title("Preprocessing")
    st.write(
        "Pour améliorer la qualité de notre modèle, nous avons effectué plusieurs étapes de prétraitement :"
    )
    # on definit les onglets
    tabs = [
        "Filtre Champignons Supérieurs",
        "Doublons / Anomalies",
        "YOLO",
        "Filtre Qualité des Images",
        "Classifier",
        "Datasets Finaux",
    ]
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(tabs)
    with tab1:
        show_filtre_champi_sup()
    with tab2:
        show_anomalies_doublons()
    with tab3:
        show_YOLO()
    with tab4:
        show_filtre_qualite_images()
    with tab5:
        show_classifier()
    with tab6:
        show_datasets_finaux()


def show_filtre_champi_sup():
    write_text_justified(
        "Le but de notre modèle étant d’effectuer une classification sur les champignons supérieurs, nous avons éliminez toutes les observations ayant un genus appartenant aux : "
    )
    with st.spinner("Chargement image..."):
        display_image(f"{img_path}/filtre_champi_sup.png", width=800, height=800)


def show_anomalies_doublons():

    write_text_justified(
        "Afin d'éviter des doublons, qui pourraient se retrouver à la fois dans les datasets d'entrainement et de test \
        et ainsi fausser les résultats de nos modèles, nous avons appliqué le procédé suivant :"
    )
    write_text_justified(
        "- Chaque image est transformée en une représentation binaire et un hash unique est généré à partir de ses octets. \
        Pour chaque image, son hash est comparé à ceux déjà enregistrés dans un dictionnaire. Si le hash existe déjà, \
        l'identifiant de l'image est ajouté à la liste associée, indiquant ainsi un doublon potentiel. \
        Sinon, un nouvel enregistrement est créé."
    )
    with st.spinner("Chargement image..."):
        display_image(f"{img_path}/images_en_double.png", width=800)
    st.write("")
    write_text_justified(
        "- Pour chaque hash ayant plusieurs images nous n'en conservons qu'une seule si elles correspondaient à la même \
            observation ou dans le cas de plusieurs observations si toutes les observations étaient de la même espèce."
    )
    write_text_justified(
        "Nous avons ensuite chercher à eliminer des images n'étant pas des champignons supérieurs en utilisant \
             deux auto-encodeurs convolutionnels successivement, le premier pour les images de chaque observation puis \
             le second pour les images de chaque espèce. Les images ayant une erreur de reconstruction supérieure au \
             95ème percentile ont été considérées comme des anomalies."
    )
    st.markdown(
        """
        <div style='text-align: center; font-weight: bold; font-size: 18px;'>
            Schema de l'architecture des auto-encodeurs
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.spinner("Chargement image..."):
        display_image(f"{img_path}/autoencoder.png")
    st.write("")
    st.markdown(
        """
        <div style='text-align: center; font-weight: bold; font-size: 18px;'>
            Exemple d'anomalie détectée pour une observation
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.spinner("Chargement image..."):
        display_image(f"{img_path}/anomalies_observations.png", width=800)
    st.write("")
    st.markdown(
        """
        <div style='text-align: center; font-weight: bold; font-size: 18px;'>
            Exemple d'anomalie détectée pour une espèce
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.spinner("Chargement image..."):
        display_image(f"{img_path}/anomalies_especes.png", width=800)
    st.write("")
    write_text_justified(
        "Comme on peut le constater les auto-encodeurs ont bien détecté des anomalies mais pas toutes. En effet, il reste encore \
        des éléments autres que des champignons et leurs environnements, mais aussi des images de mauvaise qualité. C'est pour \
        cela que nous avons décider d'affiner notre preprocessing en y ajoutant un modèle YOLO entrainé à trouver les champignons \
        au sein des images."
    )


def show_YOLO():
    st.header("Entrainement du model de détection")
    write_text_justified(
        "Afin de ne sélectionner que des images contenant des champignons, nous avons développé un modèle \
            de détection, basé sur une architecture YOLO v11n (version la plus légère du modèle YOLOv11), \
             qui a entrainé sur 2072 images annotées de champignons extraites de Open Image Dataset v7."
    )
    with st.spinner("Chargement image..."):
        display_image(f"{img_path}/OpenImages.png", width=800)
    st.write("")
    write_text_justified("""
        A la fin de son entrainement, notre modèle de détection de champignons convergeait avec :
            - une précision de 70%
            - un rappel de 60%
        Indiquant des performances satisfaisantes pour notre objectif de filtrage.
    """)
    st.write("")
    st.header("Résultats")
    st.subheader("Sélection des images avec champignons détectés")
    st.markdown(
        """
        <div style='text-align: center; font-weight: bold; font-size: 18px;'>
            Exemples de détection sur des images de notre dataset
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.spinner("Chargement image..."):
        display_image(f"{img_path}/Yolo.png")
    st.write("")
    write_text_justified("""
    Près d'un tier des images de notre base de donnée ne contient pas de champignons détectables par notre model 
    """)
    col1, col2, col3 = st.columns([1, 3, 1]) 
    with col2:
        display_image(f"{img_path}/detection_model_results.png")
        
    st.write("")
    st.subheader("Analyse des classes non détectables")
    write_text_justified(
        "Nous avons ensuite analysé les taux de rejet (champignon \
             non détecté sur l’image) par espèce pour s’assurer que notre modèle de détection n'était pas biaisé. \
             Il s'est avéré que les images réjétées ne représentaient pas des champignons supérieurs mais des éléments \
             comme des mousses, des lichens ou encore des images microscopiques. "
    )
    st.markdown(
        """
        <div style='text-align: center; font-weight: bold; font-size: 18px;'>
            Répartition des taux de rejet par espèce
        </div>
        """,
        unsafe_allow_html=True,
    )
    # on cree un pie chart pour montrer les taux de rejet par classe
    data = {
        "Category": ["Rejet < 35%", "35 à 65% de Rejet", "Rejet > 65%"],
        "Count": [309136, 56869, 40821],
    }
    df = pd.DataFrame(data)
    fig = px.pie(
        df,
        values="Count",
        names="Category",
        color_discrete_sequence=px.colors.qualitative.Light24,
    )
    fig.update_layout(
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.2,
            xanchor="center",
            x=0.5,
            font=dict(size=16),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=10, b=0),
        font=dict(size=16),
    )
    st.plotly_chart(fig)
    
    write_text_justified(
        "Pour garantir la qualité de notre dataset, nous avons filtré les classes avec un taux de rejet supérieur à \
        35%, pour ne conserver que les classes pour lesquelles la détection était considérée facile."
    )
    
    st.markdown(
        """
        <div style='text-align: center; font-weight: bold; font-size: 18px;'>
            Exemples de rejet sur des images de notre dataset
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.spinner("Chargement image..."):
        display_image(f"{img_path}/YoloRejet.png")
    
    st.subheader("Recadrage autour des détections")
    write_text_justified(
        """Une analyse approfondie par Grad-CAM nous a révélé que nos premiers modèles de classification se concentraient \
            davantage sur l’arrière-plan et les éléments autour des champignons que sur les champignons eux-mêmes. \
            Pour résoudre cela nous avons utilisé les coordonnées de localisation fournies par notre modèle de détection \
            afin de decouper les images autour des champignons détectés. Les images contenant plusieurs champignons ont donc été \
            'cropées' autant de fois que nécessaire augmentant ainsi la taille de notre dataset de près de 25%"""
    )
    col1, col2, col3 = st.columns([1, 3, 1]) 
    with col2:
        display_image(f"{img_path}/gradcam.png")
    st.write("")


def show_filtre_qualite_images():
    write_text_justified(
        "Afin de garantir une qualité suffisante des images croppées pour le modèle de classification, une série de filtres \
             a été mise en place :"
    )
    st.write("")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """
            <div style='text-align: center; font-weight: bold;'>
                Taille minimale
            </div>
            """,
            unsafe_allow_html=True,
        )
        write_text_justified(
            "Les images recadrées pouvant être grandement réduites, nous avons exclu celles dont les dimensions \
                étaient inférieures à 85x85 pixels, soit environ la moitié de la taille cible des inputs du modèle de \
                classification (128x128 pixels)."
        )
    with col2:
        st.markdown(
            """
            <div style='text-align: center; font-weight: bold;'>
                Pixélisation
            </div>
            """,
            unsafe_allow_html=True,
        )
        write_text_justified(
            "Les recadrages entrainant possiblement des images hautement pixélisées, nous les avons identifiées en \
            calculant la variance de leurs pixels des images et exclus celles ayant une variance inférieure à 1000."
        )
    with col3:
        st.markdown(
            """
            <div style='text-align: center; font-weight: bold;'>
                Flou
            </div>
            """,
            unsafe_allow_html=True,
        )
        write_text_justified(
            "Pour déterminer si une image était floue nous avons converti les images en niveau de gris et mesuré la \
            variation des intensités de pixels dans l’image. Si la variance des mesures de variation est inférieure à un seuil, \
            nous considérons l’image comme floue. Il est à noter que le seuil est ajusté empiriquement et sa justesse contrôlée \
            par l’affichage et l’appréciation des images considérées comme floues."
        )
    st.write("")
    col1, col2, col3 = st.columns(3)
    with col2:
        with st.spinner("Chargement image..."):
            display_image(f"{img_path}/pixelisation.png", width=300)
    with col3:
        with st.spinner("Chargement image..."):
            display_image(f"{img_path}/flou.png", width=300)
    st.write("")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            """
            <div style='text-align: center; font-weight: bold;'>
                Luminosité
            </div>
            """,
            unsafe_allow_html=True,
        )
        write_text_justified(
            "En appliquant un seuil binaire aux images converties en niveau de gris nous obtenons des images où les objets sont \
            blancs et le fond est noir. Un masque est créé en dessinant les contours des objets détectés sur un fond noir afin de \
            calculer la luminosité moyenne et la variance de la luminosité des pixels dans la zone masquée. L'intensité moyenne de \
            la luminosité est ensuite comparée à un seuil bas / obscurité et un seuil haut / surexposition pour déterminer si l’image \
            est trop sombre ou trop claire."
        )
    with col2:
        st.markdown(
            """
            <div style='text-align: center; font-weight: bold;'>
                Détection des bords
            </div>
            """,
            unsafe_allow_html=True,
        )
        write_text_justified(
            "A partir de l’image mise en niveau de gris, nous utilisons l’algorithme de détection de bords de Canny. \
            Le calcul du nombre de pixels considérés comme des bords est effectué et comparé à un seuil en dessous duquel \
            l’image est considérée comme n’ayant pas suffisamment d’information pour être pertinente."
        )
    with col3:
        st.markdown(
            """
            <div style='text-align: center; font-weight: bold;'>
                Détections des dessins
            </div>
            """,
            unsafe_allow_html=True,
        )
        write_text_justified(
            "Toujours avec l’image en niveau de gris, on applique un flou gaussien afin de réduire le bruit et les détails inutiles. \
            et on détecte les bords de l'image flouttée avec Canny. Nous calculons la densité des contours en divisant la somme des \
            pixels des contours par le nombre total de pixels, et nous la comparons à un seuil empirique pour rejeter les images qui \
            sont des dessins."
        )
    st.write("")
    col1, col2, col3 = st.columns(3)
    with col1:
        with st.spinner("Chargement image..."):
            display_image(f"{img_path}/luminosite.png", width=300)
    with col2:
        with st.spinner("Chargement image..."):
            display_image(f"{img_path}/bords.png", width=300)
    with col3:
        with st.spinner("Chargement image..."):
            display_image(f"{img_path}/dessin.png", width=300)


def show_classifier():
    write_text_justified(
        "Le modèle Classifier a été conçu pour améliorer la qualité des données issues de notre pipeline de détection de \
        champignons. Bien que le modèle de détection YOLO atteigne une précision satisfaisante (70 %), il reste sujet à des \
        erreurs, notamment en détectant des objets comme des doigts, des branches ou d'autres éléments non pertinents en tant \
        que champignons. \nPour affiner le dataset, nous avons introduit un modèle de classification capable de différencier les \
        images de champignons (mushrooms) des images ne contenant pas de champignons (not_mushrooms). Ce modèle fonctionne en \
        complément de YOLO, en agissant comme un filtre secondaire pour garantir une meilleure pertinence des données utilisées \
        en aval."
    )
    st.write("")
    write_text_justified(
        "Pour entraîner ce modèle, nous avons utilisé le Open Images Dataset V7, une base d'images riche et variée. \
        Les données ont été structurées de la manière suivante : \n- Classe Mushroom : 1 893 images extraites du dataset \
        d’entraînement. \n- Classe Not_Mushroom : 2 000 images correspondant à 349 autres classes disponibles dans le dataset. \
        \nCes données ont été divisées en deux ensembles : \n- Ensemble d'entraînement (train) : utilisé pour l'apprentissage \
        du modèle. \n- Ensemble de test (test) : utilisé pour évaluer la capacité du modèle à généraliser. \nDes techniques \
        d’augmentation des données ont été appliquées sur l’ensemble d’entraînement pour accroître la diversité et la robustesse \
        du modèle."
    )
    st.write("")
    st.markdown(
        """
        <div style='text-align: center; font-weight: bold; font-size: 18px;'>
            Architecture du modèle
        </div>
        """,
        unsafe_allow_html=True,
    )
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            <div style='text-align: center; font-weight: bold;'>
                Couches convolutives
            </div>
            """,
            unsafe_allow_html=True,
        )
        write_text_justified(
            "- 3 couches avec 32, 64 et 128 filtres, respectivement. \n- Noyaux de convolution de taille (3, 3). \
            \n- Fonction de pooling max pooling (2, 2). \
            \n- Dropout à 20 %. \n- Régularisation L2."
        )
    with col2:
        st.markdown(
            """
            <div style='text-align: center; font-weight: bold;'>
                Couches denses
            </div>
            """,
            unsafe_allow_html=True,
        )
        write_text_justified(
            "- couche dense de 256 neurones, Dropout à 20 % et Régularisation L2. \
            \n- couche dense finale mushrooms / not_mushrooms."
        )
    st.write("")
    st.markdown(
        """
        <div style='text-align: center; font-weight: bold; font-size: 18px;'>
             Exemples de prédictions pour des images d'Open Images V7
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.spinner("Chargement image..."):
        display_image(f"{img_path}/predictions_champi_open_images.png")
    st.write("")
    st.markdown(
        """
        <div style='text-align: center; font-weight: bold; font-size: 18px;'>
             Exemples de prédictions pour des images de notre dataset
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.spinner("Chargement image..."):
        display_image(f"{img_path}/predictions_champi_dataset.png")
    st.write("")
    write_text_justified(
        "Nous avons choisi de prendre comme seuil une probabilité de 2/3 d'être un champignon, même si l’extrait du test ci-dessus \
        contient une photo avec une paume de main, notre Classifier venant en complément du modèle de détection de champignons au sein des images. "
    )


def show_datasets_finaux():
    write_text_justified(
        "Notre Dataset initial présentait un déséquilibre de classe très important avec des espèces ayant plus de 5 000 images tandis \
        que d’autres en comptaient moins de 10. \nAfin de rééquilibrer notre Dataset nous avons adopté les stratégies suivantes :"
    )
    st.write("")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
        <div style='text-align: center; font-weight: bold;'>
             Limite maximale de 500 images par espèce
        </div>
        """,
            unsafe_allow_html=True,
        )

        write_text_justified(
            "- Réduction du temps de calcul par époque lors de l’entrainement\n- Volume d’observations suffisant pour garantir \
            de bonnes performances \n- Sélection en prioritisant les scores de détection les plus élevés. "
        )
    with col2:
        st.markdown(
            """
        <div style='text-align: center; font-weight: bold;'>
             Limite minimale de 100 images par espèce
        </div>
        """,
            unsafe_allow_html=True,
        )
        write_text_justified(
            "- 60 images minimum dans le dataset d’entrainement sans oversampling\n- Facteur d’imbalance \
            entre les classes extrêmes de 1 pour 5 \n- Evite un oversampling trop important et un potentiel surapprentissage."
        )

    st.write("")
    with st.spinner("Chargement image..."):
        display_image(f"{img_path}/images_par_classe.png", style_width=75)
    st.write("")
    write_text_justified(
        "Après toutes ces étapes de préprocessing nous avons obtenu un dataset composé de 798 classes entre 100 et 500 images \
        chacune, pour un total de 195 929."
    )
    write_text_justified(
        "Nous avons ensuite divisé ce dataset en trois sous-ensembles :\n- Train - dataset d’entrainement \
        (60%)\n- Val - dataset de validation (20%)\n- Test - dataset de test (20%)"
    )
    st.write("")
    write_text_justified(
        "La dernière étape de notre preprocessing a été d'effectuer un rééquilibrage du dataset d’entrainement \
                         et la création de 2 datasets finaux :\n - Un dataset d’entrainement avec Oversampling\n - Un dataset \
                         d’entrainement avec utilisation des poids des classes"
    )
    st.write("")
    st.subheader("Dataset d'entrainement avec Oversampling")
    write_text_justified(
        "Pour les classes ayant moins de 300 images (500 x 60%), nous avons utilisé les techniques d’augmentation \
        d’ImageDataGenerator de Keras afin de générer de nouvelles images différentes à partir de données existantes \
        tout en gardant les caractéristiques principales des images d’origines : \n- Rotations aléatoires (+/- 15°) \
        \n- Zooms avant (entre 0 et 10%) \n- Retournement horizontal ou vertical aléatoires \n- Translation dans toutes \
        les directions \n- Cisaillement aléatoire (10%) \n- Modification de luminosité (+/- 20%) \n - fill_mode = ‘reflect’ \
        pour éviter que les modèles ne se focalisent sur des artéfacts générés lors du remplissage des zones vides \
        lorsque l'on utilise la valeur par défaut 'nearest'."
    )
    st.write("")
    with st.spinner("Chargement image..."):
        display_image(f"{img_path}/augmentation_images.png")
    st.write("")
    st.subheader("Dataset d'entrainement avec utilisation des poids de classes")
    write_text_justified(
        "Pour ce dataset d’entraînement, nous avons choisi de ne pas appliquer d’oversampling, mais plutôt d’ajuster \
        les poids des classes en fonction de leur fréquence dans le dataset . Les classes sous-représentées ont donc été \
        affectées de poids plus élevés.\nCette approche permet au modèle d'accorder plus d’importance aux classes minoritaires \
        sans augmenter artificiellement le nombre d'exemples dans le dataset et ainsi diminuer le temps d’entrainement."
    )
    st.write("")
    st.markdown(
        """<div style='text-align: justify; font-weight: bold; font-size: 28px; color: darkblue'>Ce sont ces deux datasets \
            d'entrainement que nous avons utilisé pour déterminer quel modèle serait le plus performant.</div>""",
        unsafe_allow_html=True,
    )
