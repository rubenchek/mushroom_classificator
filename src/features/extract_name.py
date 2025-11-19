import os
import sys
import pandas as pd

sys.path.append("../")

raw_path = "../data/raw"


def create_path_with_filename(path, filename):
    """
    cree un chemin complet en combinant un chemin de dossier et un nom de fichier

    Parameters:
    path (str): le chemin du dossier
    filename (str): le nom du fichier

    Returns:
    str: le chemin complet du fichier
    """
    return os.path.join(path, filename)


def get_ID(name):
    df_names = pd.read_csv(create_path_with_filename(raw_path, "names.csv"), sep="\t")
    ID = 0
    if name in df_names["text_name"].values:
        ID = df_names[df_names["text_name"] == name]["id"].values[0]
    return ID
