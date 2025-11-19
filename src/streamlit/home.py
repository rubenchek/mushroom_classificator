import os
import streamlit as st

script_dir = os.path.dirname(os.path.abspath(__file__))
img_path = os.path.abspath(os.path.join(script_dir, "../visualization/home"))


def show_home():
    st.title("Accueil")
    col1, col2 = st.columns([3, 1])
    with col1:
        st.write(
            "Ce projet a été réalisé dans le cadre de la formation Data Scientist de DataScientest."
        )
        st.write(
            "Il a pour objectif de réaliser un modèle de machine learning pour la reconnaissance de champignons."
        )
        st.write(
            "Vous pouvez accéder aux différentes pages du projet via le menu de gauche."
        )
        st.write("Bonne visite !")
    with col2:
        st.image(f"{img_path}/amanita_animation_adjusted.gif")
