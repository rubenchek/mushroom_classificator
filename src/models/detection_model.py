import os
import torch
import streamlit as st
from ultralytics import YOLO

# on recupere le chemin de l'app
script_dir = os.path.dirname(os.path.abspath(__file__))

# on initialise le chemin du modele
detector_path = os.path.join(
    script_dir,
    "../../models/detector/mushroom_detector_v001/weights/mushroom_detector_v001.pt",
)

# on charge les modele
detector_model = YOLO(detector_path)

# on initialise les constantes
confidence_threshold = 0.5  # Pourcentage de confiance du detecteur
class_mushroom = 0  # Classe du champignon
padding = 0  # Marge autour du crop


@torch.no_grad()
# fonction pour detecter les champignons dans une image
def detect_mushrooms_in_image(
    image,
    confidence_threshold=confidence_threshold,
    class_mushroom=class_mushroom,
    save_txt=False,
):
    results = detector_model(
        image, conf=confidence_threshold, save_txt=save_txt, stream=True, verbose=False
    )
    detected_scores = []
    detected_localisation = []

    for r in results:
        if (r.boxes.cls == torch.tensor([class_mushroom])).any():
            detected_scores.extend(r.boxes.conf.tolist())
            detected_localisation.extend(r.boxes.xywhn.tolist())

    return detected_scores, detected_localisation


# Fonction pour rogner les images
def crop_image(img, x_norm, y_norm, width_norm, height_norm, padding=padding):
    """Rogner une image en utilisant des coordonnées normalisées (centre et dimensions)."""
    img_height, img_width = img.shape[:2]

    # Convertir les coordonnées normalisées en pixels
    x_center = int(x_norm * img_width)
    y_center = int(y_norm * img_height)
    width = int(width_norm * img_width)
    height = int(height_norm * img_height)

    # Ajouter le padding aux dimensions
    width += int(padding * img_width)
    height += int(padding * img_height)

    # Calculer les coordonnées du coin supérieur gauche
    x_start = x_center - (width // 2)
    y_start = y_center - (height // 2)

    # Assurer que les coordonnées ne sortent pas des limites de l'image
    x_start = max(0, x_start)
    y_start = max(0, y_start)
    x_end = min(x_start + width, img_width)
    y_end = min(y_start + height, img_height)

    # Rogner l'image
    cropped_img = img[y_start:y_end, x_start:x_end]
    return cropped_img
