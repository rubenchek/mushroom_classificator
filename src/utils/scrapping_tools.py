import requests
import re
from bs4 import BeautifulSoup

def get_consensus_name_info(consensus_name_id, df_rank_encoding):
    """
    Cette fonction permet de recuperer les informations de classification d'un consensus name a partir de son id.
    Elle renvoit une liste de tuples (consensus_rank_level, consensus_name_id) qui representent les niveaux de classification
    du consensus name.
    
    Args:
    - consensus_name_id: int, l'id du consensus name
    - df_rank_encoding: pd.DataFrame, le DataFrame qui contient l'encodage des consensus ranks
    
    Returns:
    - list of tuples: une liste de tuples (consensus_rank_level, consensus_name_id) qui representent les niveaux de classification
    du consensus name. Si la page n'existe pas, la fonction renvoit None.
    """

    url = f"https://mushroomobserver.org/names/{consensus_name_id}"
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3'}
    cookies = {'mo_user': '175891+11lzyihpwrnnyh7ooi9rnfml0er66lmtcsvibxcg'}
    
    try:
        response = requests.get(url, headers = headers, cookies = cookies)
        if response.status_code == 200:
            soup = BeautifulSoup(response.content, 'html.parser')
            # on cherche la section 'mb-2' qui contient les informations de classification
            section = soup.find(class_="mb-2")
            # on renvoit None si la section n'existe pas
            if not section:
                return None
            p_info = []
            # chaque tag <p> correspond a un niveau de classification
            for p in section.find_all('p'):
                # on recupere le texte
                text = p.get_text(strip = True)
                # on recupere l'url
                a_tag = p.find('a')
                href = a_tag['href'] if a_tag else None
                # on ajoute le texte et l'url a la liste
                p_info.append((text, href))
            return transform_name_info(p_info, df_rank_encoding)
        else:
            # si on n'a pas pu acceder a la page on renvoit None
            return None
    except requests.exceptions.RequestException as e:
        print(f"An error occurred: {e}")
        return None

def transform_name_info(name_info_list, df_rank_encoding):
    """
    Cette fonction permet de transformer une liste de tuples (text, href) en une liste de tuples (consensus_rank_level, number).
    Elle renvoit une liste de tuples (consensus_rank_level, number) qui representent les niveaux de classification
    du consensus name.
    
    Args:
    - name_info_list: list of tuples, une liste de tuples (text, href) qui representent les informations de classification
    d'un consensus name
    - df_rank_encoding: pd.DataFrame, le DataFrame qui contient l'encodage des consensus ranks
    
    Returns:
    - list of tuples: une liste de tuples (consensus_rank_level, number) qui representent les niveaux de classification
    du consensus name.
    """

    transformed_list = []
    for text, href in name_info_list:
        # on extrait le texte avant ':'
        text_before_colon = text.split(':')[0]
        words = text_before_colon.split()
        for word in words:
            # on verifie si un des mots de text_before_colon est dans 'consensus_rank'
            if word in df_rank_encoding['consensus_rank'].values:
                text_before_colon = word
                # on recupere le consensus_rank_level correspondant
                consensus_rank_level = df_rank_encoding.loc[df_rank_encoding['consensus_rank'] == text_before_colon, 'consensus_rank_level'].values[0]
                consensus_rank_level = int(consensus_rank_level)
                # on extrait le chiffre apres '/names/'
                number = int(re.search(r'/names/(\d+)', href).group(1))
                # on ajoute le tuple a la liste
                transformed_list.append((consensus_rank_level, number))
                break
    return transformed_list