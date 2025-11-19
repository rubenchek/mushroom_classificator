import os
import base64
import streamlit as st

# on definit la configuration de streamlit
st.set_page_config(
    page_title="Reconnaissance de Champignons",
    page_icon=":mushroom:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# on stocke le chemin du dossier courant
script_dir = os.path.dirname(os.path.abspath(__file__))

# on charge nos modules
from background import set_background
from home import show_home
from data_description import show_data_description
from preprocessing import show_preprocessing
from modeling import show_modeling
from predictions import show_predictions
from perspectives import show_perspectives
from about import show_about

if "page" not in st.session_state:
    st.session_state["page"] = "Accueil"

# on charge le logo
logo_path = os.path.abspath(os.path.join(script_dir, "../visualization/logo.webp"))

# on affiche logo dans la barre de navigation
st.sidebar.markdown(
    f"""
    <div style="display: flex; justify-content: center;">
        <img src="data:image/webp;base64,{base64.b64encode(open(logo_path, "rb").read()).decode()}" width="200" alt="Logo">
    </div>
    """,
    unsafe_allow_html=True,
)

# on affiche le titre de l'application
st.sidebar.title("Reconnaissance de Champignons")

# on affiche le menu de navigation
menu = [
    "Accueil",
    "Description des données",
    "Preprocessing",
    "Modélisation",
    "Prédictions",
    "Résultats et Perspectives",
    "About",
]
selection = st.sidebar.radio("Navigation", menu)


set_background()

# on affiche la page correspondante
if selection == "Accueil":
    show_home()
elif selection == "Description des données":
    show_data_description()
elif selection == "Preprocessing":
    show_preprocessing()
elif selection == "Modélisation":
    show_modeling()
elif selection == "Prédictions":
    show_predictions()
elif selection == "Résultats et Perspectives":  
    show_perspectives()
elif selection == "About":
    show_about()
else:
    show_home()
