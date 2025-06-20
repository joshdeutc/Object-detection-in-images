# detect_advanced.py

import cv2
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from tqdm import tqdm

# --- Importations nécessaires pour charger le modèle ---
# Ces classes doivent être définies pour que joblib puisse reconstruire l'objet
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog, local_binary_pattern
from recherche_selective_avec_random_forest import RANDOM_FOREST, SVM  # Importation des modèles utilisés
print("--- Script de Détection Avancé (Recherche Sélective + HOG Couleur) ---")

USE_ADVANCED_PREPROCESSING = True
### Paramètres de prétraitement et de détection
GAMMA = 0.7  # gamma > 1 éclaircit l'image, < 1 l'assombrit
BILA_D = 75   # Diamètre du filtre bilatéral
BILA_SIGMA_COLOR = 75
BILA_SIGMA_SPACE = 75
ALPHA = 1.3  # Coefficient d'ajustement du contraste
BETA = 0

# --- PARAMÈTRES ---
model_path = "ecocup_refine_seuil_0.5&0.7&0.8" # Doit correspondre au modèle entraîné
IMAGE_TO_TEST = "test/0030.jpg" # L'image que vous voulez tester
output_folder = "results"
os.makedirs(output_folder, exist_ok=True)

# Paramètres de détection
DETECTION_THRESHOLD = 0.7  # Seuil de confiance pour considérer une proposition comme un écocup
NMS_IOU_THRESHOLD = 0.5    # Seuil pour le nettoyage NMS


MIN_ASPECT_RATIO = 1.5  # Hauteur doit être au moins 1.2x plus grande que la largeur
MAX_ASPECT_RATIO = 3  # Hauteur ne doit pas être plus de 2.5x plus grande que la largeur

# --- DÉFINITIONS DE FONCTIONS (DOIVENT ÊTRE IDENTIQUES À CELLES DE L'ENTRAÎNEMENT) ---

WINDOW_SIZE = (128, 80) # Doit être identique à celle de l'entraînement
HOG_PARAMS = {"orientations": 9, "pixels_per_cell": (8, 8), "cells_per_block": (2, 2), "feature_vector": True}

def get_selective_search_proposals(image, strategy='fast'):
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(image)
    if strategy == 'fast': ss.switchToSelectiveSearchFast()
    else: ss.switchToSelectiveSearchQuality()
    return ss.process()


def adjust_contrast(image, alpha=ALPHA, beta=BETA):
    """
    Ajuste le contraste d'une image.
    alpha > 1 augmente le contraste, alpha < 1 le diminue.
    beta ajuste la luminosité (0 = inchangé).
    """
    # cv2.convertScaleAbs applique la transformation: output = image * alpha + beta
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)


def adjust_gamma(image, gamma=GAMMA):
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)


def extract_features_advanced(patch):
    try:
        # 1. Redimensionnement (toujours nécessaire)
        # Note : cv2.resize attend (largeur, hauteur)
        resized_patch = cv2.resize(patch, (WINDOW_SIZE[1], WINDOW_SIZE[0]))
    except cv2.error: 
        return np.array([])

    ### NOUVEAU : BLOC DE PRÉ-TRAITEMENT ###
    preprocessed_image = resized_patch
    if USE_ADVANCED_PREPROCESSING:
        # On applique la séquence de filtres
        preprocessed_image = adjust_gamma(preprocessed_image, gamma=GAMMA)
        preprocessed_image = cv2.bilateralFilter(preprocessed_image, BILA_D, BILA_SIGMA_COLOR, BILA_SIGMA_SPACE)
        preprocessed_image = adjust_contrast(preprocessed_image, alpha=ALPHA, beta=BETA)

    # --- EXTRACTION DES CARACTÉRISTIQUES SUR L'IMAGE PRÉ-TRAITÉE ---
    
    # 2. HOG Couleur (utilise les canaux de l'image pré-traitée)
    hogs = []
    # On s'assure que l'image a bien 3 canaux
    if len(preprocessed_image.shape) == 3 and preprocessed_image.shape[2] == 3:
        for i in range(preprocessed_image.shape[2]):
            channel = preprocessed_image[:, :, i]
            hog_features = hog(channel, **HOG_PARAMS)
            hogs.append(hog_features)
        color_hog_features = np.hstack(hogs)
    else: # Fallback pour les images déjà en gris
        color_hog_features = hog(preprocessed_image, **HOG_PARAMS)


    # 3. LBP (sur la version en niveaux de gris de l'image pré-traitée)
    gray_patch = cv2.cvtColor(preprocessed_image, cv2.COLOR_BGR2GRAY)
    lbp = local_binary_pattern(gray_patch, P=24, R=3, method='uniform')
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=26, range=(0, 26), density=True)
    
    # 4. Histogramme de Couleurs (sur la version HSV de l'image pré-traitée)
    hsv_patch = cv2.cvtColor(preprocessed_image, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv_patch], [0], None, [16], [0, 180]); cv2.normalize(hist_h, hist_h)
    hist_s = cv2.calcHist([hsv_patch], [1], None, [8], [0, 256]); cv2.normalize(hist_s, hist_s)
    hist_v = cv2.calcHist([hsv_patch], [2], None, [8], [0, 256]); cv2.normalize(hist_v, hist_v)
    color_hist = np.concatenate([hist_h.flatten(), hist_s.flatten(), hist_v.flatten()])
    
    # Concaténation finale de TOUS les descripteurs
    return np.hstack((color_hog_features, lbp_hist, color_hist))

def non_max_suppression(boxes, scores, iou_threshold):
    if len(boxes) == 0: return []
    x1 = boxes[:, 0]; y1 = boxes[:, 1]
    x2 = x1 + boxes[:, 2]; y2 = y1 + boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    indices = np.argsort(scores)[::-1]
    keep = []
    while len(indices) > 0:
        i = indices[0]; keep.append(i)
        if len(indices) == 1: break
        xx1 = np.maximum(x1[i], x1[indices[1:]]); yy1 = np.maximum(y1[i], y1[indices[1:]])
        xx2 = np.minimum(x2[i], x2[indices[1:]]); yy2 = np.minimum(y2[i], y2[indices[1:]])
        w = np.maximum(0, xx2 - xx1); h = np.maximum(0, yy2 - yy1)
        inter_area = w * h
        iou = inter_area / (areas[i] + areas[indices[1:]] - inter_area + 1e-6)
        indices_to_keep = np.where(iou <= iou_threshold)[0]
        indices = indices[indices_to_keep + 1]
    return keep

def detect(image_path, clf):
    print(f"Lancement de la détection sur {image_path}...")
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 1. Obtenir les propositions de régions
    print("Génération des propositions par Recherche Sélective...")
    candidate_boxes = get_selective_search_proposals(image)
    print(f"{len(candidate_boxes)} propositions trouvées.")

    ### NOUVEAU : Filtrage des propositions pour ne garder que les rectangles verticaux ###
    vertical_candidates = []
    for (x, y, w, h) in candidate_boxes:
        # Ignorer les boîtes trop petites ou celles qui sont plates/horizontales
        if w < 20 or h < 20 or w == 0 or h == 0: continue
        
        aspect_ratio = h / w
        if MIN_ASPECT_RATIO <= aspect_ratio <= MAX_ASPECT_RATIO:
            vertical_candidates.append((x, y, w, h))
    
    print(f"{len(vertical_candidates)} propositions verticales conservées pour analyse.")

    detections = []
    # On itère maintenant sur la liste filtrée, beaucoup plus petite !
    for (x, y, w, h) in tqdm(vertical_candidates, desc="Classification des candidats"):
        patch = image_rgb[y:y+h, x:x+w]
        
        features = extract_features_advanced(patch)
        if features.size == 0: continue
            
        # Détection robuste du type de modèle (SVM ou RandomForest)
        if hasattr(clf, 'decision_function'):
            score = clf.decision_function([features])[0] # Pour SVM
        else:
            score = clf.predict_proba([features])[0][1] # Pour RandomForest
        
        if score > DETECTION_THRESHOLD:
            detections.append({'box': (x,y,w,h), 'score': score})
            
    print(f"{len(detections)} détections brutes au-dessus du seuil de {DETECTION_THRESHOLD}.")
            
    # 5. Appliquer NMS pour nettoyer les résultats
    if not detections:
        print("Aucune détection finale après filtrage.")
        return []

    boxes = np.array([d['box'] for d in detections])
    scores = np.array([d['score'] for d in detections])
    kept_indices = non_max_suppression(boxes, scores, iou_threshold=NMS_IOU_THRESHOLD)
    
    final_detections = [
            (*detections[i]['box'], detections[i]['score'])
            for i in kept_indices
        ]    
    print(f"{len(final_detections)} détections conservées après NMS.")
        
    return final_detections

def visualize_detections(image_path, detections):
    img = Image.open(image_path)
    plt.figure(figsize=(15,15))
    plt.imshow(img)
    ax = plt.gca()
    for det in detections:
        x, y, w, h, score = det
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor='cyan', linewidth=3))
        ax.text(x, y-10, f'{score:.2f}', bbox=dict(facecolor='cyan', alpha=0.8))
    plt.axis('off')
    save_path = os.path.join(output_folder, f"detected_advanced_{os.path.basename(image_path)}")
    plt.savefig(save_path, bbox_inches='tight')
    plt.show()
    print(f"Résultat sauvegardé dans : {save_path}")


def filter_detections_by_size(detections):
    if len(detections) <= 1:
        return detections

    ### Premier filtre
    sizes = [w * h for (_, _, w, h, _) in detections]
    min_size = min(sizes)
    max_size = max(sizes)
    if min_size != max_size:
        # Supprimer toutes les détections de la plus petite taille
        filtered = [det for det, s in zip(detections, sizes) if s != min_size]
    else:
        return detections
    
    ### Deuxième filtre    
    while True:
        sizes = [w * h for (_, _, w, h, _) in filtered]
        min_size = min(sizes)
        max_size = max(sizes)
        if min_size == max_size or len(filtered) <= 15:
            break
        # Supprimer toutes les détections de la plus petite taille
        filtered = [det for det, s in zip(filtered, sizes) if s != min_size]

    return filtered
# --- EXÉCUTION ---
if __name__ == '__main__':
    if not os.path.exists(model_path):
        print(f"ERREUR: Fichier modèle '{model_path}' non trouvé.")
    else:
        print("Chargement du modèle avancé...")
        clf = joblib.load(model_path)
        print("✅ Modèle prêt.")
        
        if not os.path.exists(IMAGE_TO_TEST):
            print(f"ERREUR: Image de test '{IMAGE_TO_TEST}' non trouvée.")
        else:
            final_detections = detect(IMAGE_TO_TEST, clf)
            final_detections = filter_detections_by_size(final_detections)
            visualize_detections(IMAGE_TO_TEST, final_detections)