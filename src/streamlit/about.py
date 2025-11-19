import os
import base64
import streamlit as st


def get_base64_of_bin_file(bin_file):
    with open(bin_file, "rb") as f:
        data = f.read()
    return base64.b64encode(data).decode()


def get_img_with_href(local_img_path, target_url, size=50):
    img_format = os.path.splitext(local_img_path)[-1].replace(".", "")
    bin_str = get_base64_of_bin_file(local_img_path)
    html_code = f"""
        <a href="{target_url}">
            <img src="data:image/{img_format};base64,{bin_str}" height={size}px/>
        </a>"""
    return html_code


def show_about():
    # on stocke le chemin du dossier courant
    currentdir = os.path.dirname(os.path.abspath(__file__))
    # DataScientest
    logo_dataScientest = get_img_with_href(
        os.path.join(currentdir, "../visualization/datascientestLogo.png"),
        "https://datascientest.com/",
    )
    c1, c2 = st.columns([0.5, 2])
    c1.markdown(logo_dataScientest, unsafe_allow_html=True)
    c2.markdown(
        f"""Le projet Reconnaissance de Champignons a été effectué au cours de la formation Data Scientist de <a href="https://datascientest.com">DataScientest</a>.""",
        unsafe_allow_html=True,
    )
    # membres de l'équipe
    st.write("")
    c1, c2, c3 = st.columns([0.5, 1, 1])
    with c1:
        st.markdown("Equipe projet :", unsafe_allow_html=True)
    with c2:
        logo_linkedin = get_img_with_href(
            os.path.join(currentdir, "../visualization/linkedin.png"),
            "https://www.linkedin.com/in/bourgoisvincent/",
            20,
        )
        st.markdown(
            f"""<a href="https://www.linkedin.com/in/bourgoisvincent/" style="text-decoration: none; color:black;">Vincent BOURGOIS</a> {logo_linkedin}""",
            unsafe_allow_html=True,
        )
    with c3:
        logo_linkedin = get_img_with_href(
            os.path.join(currentdir, "../visualization/linkedin.png"),
            "https://www.linkedin.com/in/chekrounruben/",
            20,
        )
        st.markdown(
            f"""<a href="https://www.linkedin.com/in/chekrounruben/" style="text-decoration: none; color:black;">Ruben CHEKROUN</a> {logo_linkedin}""",
            unsafe_allow_html=True,
        )
    c1, c2, c3 = st.columns([0.5, 1, 1])
    with c2:
        logo_linkedin = get_img_with_href(
            os.path.join(currentdir, "../visualization/linkedin.png"),
            "https://www.linkedin.com/in/pascal-gandin-b11a7779/",
            20,
        )
        st.markdown(
            f"""<a href="https://www.linkedin.com/in/pascal-gandin-b11a7779/" style="text-decoration: none; color:black;">Pascal GANDIN</a> {logo_linkedin}""",
            unsafe_allow_html=True,
        )
    with c3:
        logo_linkedin = get_img_with_href(
            os.path.join(currentdir, "../visualization/linkedin.png"),
            "https://www.linkedin.com/in/mario-arturo-quiroga-aguilar-47930bb6/",
            20,
        )
        st.markdown(
            f"""<a href="https://www.linkedin.com/in/mario-arturo-quiroga-aguilar-47930bb6/" style="text-decoration: none; color:black;">Mario QUIROGA</a> {logo_linkedin}""",
            unsafe_allow_html=True,
        )
    # notre mentor
    # st.write("")
    c1, c2 = st.columns([0.5, 2])
    with c2:
        st.markdown(
            "Un immense merci à notre mentor qui nous a accompagné, guidé et soutenu tout au long de cette aventure :",
            unsafe_allow_html=True,
        )
        logo_linkedin = get_img_with_href(
            os.path.join(currentdir, "../visualization/linkedin.png"),
            "https://www.linkedin.com/in/manon-georget-b16b111b6/",
            20,
        )
        st.markdown(
            f"""<a href="https://www.linkedin.com/in/manon-georget-b16b111b6/" style="text-decoration: none; color:black;">Manon GEORGET</a> {logo_linkedin}""",
            unsafe_allow_html=True,
        )
    # nos sources de données
    c1, c2 = st.columns([0.5, 2])
    with c1:
        st.markdown("Sources de données :", unsafe_allow_html=True)
    with c2:
        st.markdown(
            f"""<a href="https://mushroomobserver.org/">Le site collaboratif d'observations de champignons Mushroom Observer</a>.""",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""<a href="https://www.mycobank.org/">La base de données MycoBank</a>.""",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""<a href="https://www.gbif.org/">Le Global Biodiversity Information Facility (GBIF)</a>.""",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""<a href="https://storage.googleapis.com/openimages/web/visualizer/index.html?type=all&set=train&c=%2Fm%2F01sbwk"> Le jeu de données Open Images</a>.""",
            unsafe_allow_html=True,
        )
