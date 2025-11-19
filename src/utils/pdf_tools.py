import os
from fpdf import FPDF
import time

def color_pos_neg_value(value):
    """
    fonction pour colorer les valeurs négatives en rouge et les valeurs positives en vert

    Parameters:
    value (int ou float): la valeur à colorer

    Example:
    renvoie 'color: red' si value < 0, 'color: green' si value > 0, 'color: black' sinon
    """
    if value < 0:
        color = 'red'
    elif value > 0:
        color = 'green'
    else:
        color = 'black'
    return 'color: %s' % color

def format_and_color_dataframe(df, format_0f_cols = None, format_2f_cols = None, format_percent_cols = None, color_cols = None, keep_cols = None):
    """
    fonction pour formater un DataFrame et colorer les valeurs en fonction de leur signe

    Parameters:
    df (pd.DataFrame): DataFrame à formater et colorer
    format_0f_cols (list, optional): colonnes à formater en {:.0f}
    format_2f_cols (list, optional): colonnes à formater en {:.2f}
    format_percent_cols (list, optional): colonnes à formater en {:.2f}%
    color_cols (list, optional): colonnes à colorer en fonction de leur signe
    keep_cols (list, optional): colonnes à conserver sans formattage ni coloration

    Returns:
    pd.DataFrame.style: DataFrame formatté et coloré
    """
    # on initialise les listes si elles ne sont pas fournies
    if format_0f_cols is None:
        format_0f_cols = []
    if format_2f_cols is None:
        format_2f_cols = []
    if format_percent_cols is None:
        format_percent_cols = []
    if color_cols is None:
        color_cols = []
    if keep_cols is None:
        keep_cols = []
    # on agrège toutes les colonnes en une seule liste
    all_cols = list(set(format_0f_cols + format_2f_cols + format_percent_cols + color_cols + keep_cols))
    # on verifie que les colonnes existent dans le DataFrame
    existing_cols = [col for col in df.columns if col in all_cols]
    # on filtre les colonnes à conserver
    df = df[existing_cols]
    # on applique le formatage numérique
    format_dict = {col: '{:.0f}' for col in format_0f_cols if col in existing_cols}
    format_dict.update({col: '{:.2f}' for col in format_2f_cols if col in existing_cols})
    format_dict.update({col: '{:.2f}%' for col in format_percent_cols if col in existing_cols})
    df = df.style.format(format_dict)
    # on applique le formatage des couleurs
    for col in [col for col in color_cols if col in existing_cols]:
        df = df.map(color_pos_neg_value, subset = [col])
    return df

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

def create_title(title, pdf):
    """
    cree un titre pour un document PDF

    Parameters:
    title (str): le titre du document
    pdf (FPDF): le document PDF

    Returns:
    None
    """
    # on ajoute le titre
    pdf.set_font('Arial', 'b', 20)  
    pdf.ln(40)
    pdf.write(5, title)
    pdf.ln(10)
    # on ajoute la date
    pdf.set_font('Arial', '', 14)
    pdf.set_text_color(r = 128, g = 128, b = 128)
    today = time.strftime("%d/%m/%Y")
    pdf.write(4, f'{today}')
    # on ajoute un saut de ligne
    pdf.ln(10)

def write_to_pdf(pdf, words):
    """
    ajout de texte à un document PDF

    Parameters:
    pdf (FPDF): le document PDF
    words (str): le texte à ajouter

    Returns:
    None
    """
    # on definit la couleur et la police du texte
    pdf.set_text_color(r = 0, g = 0, b = 0)
    pdf.set_font('Arial', '', 12)
    # on ajoute le texte
    pdf.write(5, words)

class PDF(FPDF):
    """
    on definit une classe PDF qui herite de la classe FPDF de fpdf    
    """
    def footer(self):
        """
        on definit le footer du document PDF qui affiche le numero de page

        Parameters:
        None

        Returns:
        None
        """
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.set_text_color(128)
        self.cell(0, 10, 'Page ' + str(self.page_no()), 0, 0, 'C')