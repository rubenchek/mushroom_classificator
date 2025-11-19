import numpy as np
import cv2


def detect_blur(image, seuil):
    """
    Fonction qui permet de detecter si une image est floue ou non

    Parameters:
    image (np.array): image à analyser
    seuil (int): seuil de detection du flou

    Returns:
    bool: True si l'image est floue, False sinon
    """
    image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(image_gray, cv2.CV_64F)
    variance = laplacian.var()
    return variance < seuil


def detect_lumiere(image, seuil_sombre, seuil_lum):
    """
    Fonction qui permet de detecter si une image est trop sombre ou trop lumineuse

    Parameters:
    image (np.array): image à analyser
    seuil_sombre (int): seuil de detection de la luminosité sombre
    seuil_lum (int): seuil de detection de la luminosité lumineuse

    Returns:
    bool: True si l'image est trop sombre ou trop lumineuse, False sinon
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean_brightness = gray.mean()
    return mean_brightness < seuil_sombre or mean_brightness > seuil_lum


def detect_bord(image, seuil_bord):
    """
    Fonction qui permet de detecter si une image est trop sombre ou trop lumineuse

    Parameters:
    image (np.array): image à analyser
    seuil_bord (int): seuil de detection des bords

    Returns:
    bool: True si l'image a des contours nets, False sinon
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    seuil = cv2.Canny(gray, 50, 150)
    seuil_count = np.sum(seuil > 0)
    return seuil_count < seuil_bord


def test_img(image, seuil_blur, seuil_sombre, seuil_lum, seuil_bord):
    """
    Fonction qui permet de detecter si une image est floue, trop sombre, trop lumineuse ou contient trop de bords

    Parameters:
    image (np.array): image à analyser
    seuil_blur (int): seuil de detection du flou
    seuil_sombre (int): seuil de detection de la luminosité sombre
    seuil_lum (int): seuil de detection de la luminosité lumineuse
    seuil_bord (int): seuil de detection des bords

    Returns:
    bool: True si l'image est ok, False sinon
    str: message
    """
    if image is None:
        print("Impossible de lire l'image")
        return False, "image None"
    if detect_blur(image, seuil_blur):
        return False, "blur"
    elif detect_lumiere(image, seuil_sombre, seuil_lum):
        return False, "lum"
    elif detect_bord(image, seuil_bord):
        return False, "bord"
    else:
        return True, "ok"


def convert_binary_to_numpy(image_data):
    """
    Fonction qui permet de convertir une image binaire en numpy array

    Parameters:
    image_data (binary): image binaire à convertir

    Returns:
    np.array: image convertie en numpy array
    """
    image_array = np.frombuffer(image_data, np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image_rgb


def resize_to_square(image, size=224):
    """
    Fonction qui permet de redimensionner une image en un carré de taille size

    Parameters:
    image (np.array): image à redimensionner
    size (int): taille du carré

    Returns:
    np.array: image redimensionnée
    """
    # on recupere les dimensions de l'image
    h, w = image.shape[:2]
    # on recupere le plus petit cote
    side_length = min(h, w)
    # on calcule les coordonnees du centre de l'image
    center_x, center_y = w // 2, h // 2
    # on calcule les coordonnees des coins du carre
    new_x = center_x - side_length // 2
    new_y = center_y - side_length // 2
    # on coupe l'image pour obtenir un carre
    cropped_image = image[new_y : new_y + side_length, new_x : new_x + side_length]
    # on redimensionne l'image
    square_image = cv2.resize(cropped_image, (size, size), interpolation=cv2.INTER_AREA)
    return square_image


def convert_to_jpeg(image_np):
    """
    Fonction qui permet de convertir une numpy array en image JPEG

    Parameters:
    image_np (np.array): image à convertir

    Returns:
    binary: image convertie en bytes
    """
    # Encode la numpy array en image JPEG
    success, encoded_image = cv2.imencode(".jpg", image_np)
    if not success:
        raise ValueError("Could not encode image to JPEG format")
    # convertit l'image encodée en bytes
    image_bytes = encoded_image.tobytes()
    return image_bytes


def is_sketch_or_label(image, threshold):
    """
    Fonction qui permet de detecter si une image est un dessin ou une étiquette

    Parameters:
    image (np.array): image à analyser
    threshold (float): seuil de detection

    Returns:
    bool: True si l'image est un dessin ou une étiquette, False sinon
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    white_pixels = np.sum(gray > 200)
    total_pixels = gray.size
    return (white_pixels / total_pixels) > threshold


def is_blurred(image, threshold):
    """
    Fonction qui permet de detecter si une image est floue

    Parameters:
    image (np.array): image à analyser
    threshold (float): seuil de detection

    Returns:
    bool: True si l'image est floue, False sinon
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    return variance < threshold


def is_too_dark(image, threshold):
    """
    Fonction qui permet de detecter si une image est trop sombre

    Parameters:
    image (np.array): image à analyser
    threshold (float): seuil de detection

    Returns:
    bool: True si l'image est trop sombre, False sinon
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.mean(gray) < threshold


def is_too_bright(image, threshold):
    """
    Fonction qui permet de detecter si une image est trop lumineuse

    Parameters:
    image (np.array): image à analyser
    threshold (float): seuil de detection

    Returns:
    bool: True si l'image est trop lumineuse, False sinon
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.mean(gray) > threshold


def has_clear_borders(image, threshold):
    """
    Fonction qui permet de detecter si une image a des contours nets

    Parameters:
    image (np.array): image à analyser
    threshold (int): seuil de detection

    Returns:
    bool: True si l'image a des contours nets, False sinon
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    return np.sum(edges) > threshold


def is_img_ok(
    image,
    sketch_threshold,
    blur_threshold,
    dark_threshold,
    bright_threshold,
    border_threshold,
):
    """
    Fonction qui permet de detecter si une image est un dessin, floue, trop sombre, trop lumineuse ou contient trop de bords

    Parameters:
    image (np.array): image à analyser
    sketch_threshold (float): seuil de detection de dessin
    blur_threshold (float): seuil de detection du flou
    dark_threshold (float): seuil de detection de la luminosité sombre
    bright_threshold (float): seuil de detection de la luminosité lumineuse
    border_threshold (int): seuil de detection des bords

    Returns:
    bool: True si l'image est ok, False sinon
    str: message
    """
    if image is None:
        print("Impossible de lire l'image")
        return False, "image None"
    if is_sketch_or_label(image, sketch_threshold):
        return False, "sketch"
    elif is_blurred(image, blur_threshold):
        return False, "blur"
    elif is_too_dark(image, dark_threshold):
        return False, "dark"
    elif is_too_bright(image, bright_threshold):
        return False, "bright"
    elif not has_clear_borders(image, border_threshold):
        return False, "border"
    else:
        return True, "ok"


def sketch_or_label_level(image):
    """
    Fonction qui permet de detecter si une image est un dessin ou une étiquette

    Parameters:
    image (np.array): image à analyser

    Returns:
    float: niveau de dessin ou d'étiquette
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    white_pixels = np.sum(gray > 200)
    total_pixels = gray.size
    return white_pixels / total_pixels


def blurred_level(image):
    """
    Fonction qui permet de detecter si une image est floue

    Parameters:
    image (np.array): image à analyser

    Returns:
    float: niveau de flou
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    return variance


def brightness_level(image):
    """
    Fonction qui permet de detecter si une image est trop sombre ou trop lumineuse

    Parameters:
    image (np.array): image à analyser

    Returns:
    float: niveau de luminosité
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.mean(gray)


def borders_level(image):
    """
    Fonction qui permet de detecter si une image a des contours nets

    Parameters:
    image (np.array): image à analyser

    Returns:
    int: niveau de contours nets
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    return np.sum(edges)
