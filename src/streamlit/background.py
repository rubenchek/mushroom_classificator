import os
import base64
import streamlit as st

# Get the directory of the current script
script_dir = os.path.dirname(os.path.abspath(__file__))
background_path = os.path.abspath(
    os.path.join(script_dir, "../visualization/background.jpg")
)


# Define the function to set the background
def set_background():
    with open(background_path, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            position: relative;
            background: url("data:image/jpg;base64,{encoded_string}");
            background-size: cover;
            background-repeat: no-repeat;
            background-attachment: fixed;
            filter: brightness(1.2); /* Increase brightness */
        }}
        .stApp::before {{
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(255, 255, 255, 0.5); /* Adjust the opacity here */
            z-index: 1;
        }}
        .stApp > div {{
            position: relative;
            z-index: 2;
            color: #000000; /* Set text color to black */
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
