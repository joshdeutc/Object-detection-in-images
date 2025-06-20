# refine_with_hnm.py

import cv2
import numpy as np
import os
import joblib
import time
from tqdm import tqdm
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog, local_binary_pattern
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split # NOUVEAU
import matplotlib.pyplot as plt
import seaborn as sns


ajout = False



USE_ADVANCED_PREPROCESSING = True
### Paramètres de prétraitement et de détection
GAMMA = 0.7  # gamma > 1 éclaircit l'image, < 1 l'assombrit
BILA_D = 75   # Diamètre du filtre bilatéral
BILA_SIGMA_COLOR = 75
BILA_SIGMA_SPACE = 75
ALPHA = 1.3  # Coefficient d'ajustement du contraste
BETA = 0
print("--- Script de Raffinement de Modèle par Hard Negative Mining ---")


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

# --- PARAMÈTRES ---
BASE_MODEL_PATH = "ecocup_refine_seuil_0.5&0.7"  # Le modèle à charger
REFINED_MODEL_PATH = "ecocup_refine_seuil_0.5&0.7&0.8" # Le nouveau modèle à sauvegarder

# Dossier contenant les données sauvegardées par le script d'entraînement
SPLITS_FOLDER = "data_splits"
X_TRAIN_PATH = os.path.join(SPLITS_FOLDER, "X_train.npy")
Y_TRAIN_PATH = os.path.join(SPLITS_FOLDER, "y_train.npy")
NEG_PATH_ORIGIN = os.path.join(SPLITS_FOLDER, "negatif_originaux.npy")
POS_PATH_ORIGIN = os.path.join(SPLITS_FOLDER, "positif_originaux.npy")
X_INITIAUX_PATH = os.path.join(SPLITS_FOLDER, "X_initiale.npy")
Y_INITIAUX_PATH = os.path.join(SPLITS_FOLDER,"y_initiale.npy")
DATA_HARD_MINING_70 = os.path.join(SPLITS_FOLDER,"0.7_771hard_feature.npy")
DATA_HARD_MINING_80 = os.path.join(SPLITS_FOLDER,"0.8_12454hard_feature.npy")
DATA_HARD_MINING_50 = os.path.join(SPLITS_FOLDER,"0.5936hard_feature.npy")
# Dossier des images pour le mining
NEG_FOLDER = "train/images/neg"
HIST = True
output_folder = "results/recherche_selective"


# Paramètres du HNM
HNM_ITERATIONS = 1          # Nombre de cycles de ré-entraînement
HNM_THRESHOLD = 0.8         # Seuil de confiance pour trouver les HN (assez élevé pour être rapide)
TARGET_NEG_POS_RATIO = 2.0  # Ratio final Négatifs/Positifs visé
HNM_NMS_IOU = 0.5          # NMS pour éviter les HN redondants

# --- DÉFINITIONS DE FONCTIONS (identiques à l'entraînement et à la détection) ---
WINDOW_SIZE = (128, 80)
HOG_PARAMS = {"orientations": 9, "pixels_per_cell": (8, 8), "cells_per_block": (2, 2), "feature_vector": True}
MIN_ASPECT_RATIO = 1.2; MAX_ASPECT_RATIO = 2.5


def get_selective_search_proposals(image, strategy='fast'):
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(image)
    if strategy == 'fast': ss.switchToSelectiveSearchFast()
    else: ss.switchToSelectiveSearchQuality()
    return ss.process()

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

### Fonction "worker" pour le HNM parallélisé ###
def mine_hard_negatives_in_image(image_path, clf):
    hard_negatives_found = []
    image = cv2.imread(image_path)
    if image is None: return hard_negatives_found
    
    candidate_boxes = get_selective_search_proposals(image)
    
    vertical_candidates = []
    for (x, y, w, h) in candidate_boxes:
        if w < 20 or h < 20 or w == 0 or h == 0: continue
        aspect_ratio = h / w
        if MIN_ASPECT_RATIO <= aspect_ratio <= MAX_ASPECT_RATIO:
            vertical_candidates.append((x, y, w, h))
            
    detections = []
    for (x, y, w, h) in vertical_candidates:
        patch = image[y:y+h, x:x+w]
        features = extract_features_advanced(patch)
        if features.size == 0: continue
        
        # Le pipeline 'clf' gère le scaling + la prédiction
        score = clf.predict_proba([features])[0][1]
            
        if score > HNM_THRESHOLD:
            detections.append({'box': (x,y,w,h), 'score': score, 'features': features})
            
    if not detections: return []
    
    boxes = np.array([d['box'] for d in detections])
    scores = np.array([d['score'] for d in detections])
    kept_indices = non_max_suppression(boxes, scores, HNM_NMS_IOU)
    
    # On retourne les tuples (feature, score)
    return [(detections[i]['features'], detections[i]['score']) for i in kept_indices]

### Fonction principale qui orchestre le processus ###
def run_hnm_refinement():
    # 1. Chargement des artefacts de l'entraînement précédent
    print("Chargement du modèle de base et des données d'entraînement...")
    if not all(os.path.exists(p) for p in [BASE_MODEL_PATH, X_TRAIN_PATH, Y_TRAIN_PATH]):
        print("ERREUR: Fichiers manquants. Lancez d'abord le script d'entraînement initial.")
        return

    clf = joblib.load(BASE_MODEL_PATH)
    X_train = np.load(X_TRAIN_PATH)
    y_train = np.load(Y_TRAIN_PATH)
    Negatif_originaux = np.load(NEG_PATH_ORIGIN)
    Positif_originaux = np.load(POS_PATH_ORIGIN)
    harminning_70 = np.load(DATA_HARD_MINING_70, allow_pickle=True)
    harminning_80 = np.load(DATA_HARD_MINING_80, allow_pickle=True)
    harminning_50 = np.load(DATA_HARD_MINING_50, allow_pickle=True)

    n_select = int(len(harminning_70) * 0.45)
    n_select2 = int(len(harminning_80) * 0.056)
    n_select3 = int(len(harminning_50) * 0.1)
    harminning_70 = harminning_70[:n_select]  # ou np.random.choice(harminning2, n_select, replace=False) pour un tirage aléatoire
    harminning_80 = harminning_80[:n_select2] 
    harminning_50 = harminning_50[:n_select3] 
    if ajout :
      X_train_current = X_train 
      y_train_current = y_train

      for i in range(HNM_ITERATIONS):
          print(f"\n--- CYCLE D'ENTRAÎNEMENT N°{i+1}/{HNM_ITERATIONS} ---")

          print("Lancement du Hard Negative Mining (parallélisé)...")
          neg_image_files = [os.path.join(NEG_FOLDER, f) for f in os.listdir(NEG_FOLDER) if f.lower().endswith(('.jpg', '.png'))]
          # 1. On s'assure que random est bien importé (ajoutez "import random" en haut de votre fichier)
          import random
        
          # 2. On mélange la liste des fichiers pour garantir l'aléatoire à chaque cycle
          random.shuffle(neg_image_files)
          
          # 3. On ne garde que les 60% premiers de la liste mélangée
          subset_size = int(len(neg_image_files) * 0.2)
          files_to_mine = neg_image_files[:subset_size]
          
          print(f"Mining sur un sous-ensemble de {len(files_to_mine)}/{len(neg_image_files)} images négatives.")

          ### --- FIN DE LA MODIFICATION --- ###
          
          # La boucle Parallel utilise maintenant la liste réduite "files_to_mine"
          results = Parallel(n_jobs=-2)(delayed(mine_hard_negatives_in_image)(path, clf) for path in tqdm(files_to_mine, desc=f"HNM - Cycle {i+1}"))
          # Appel parallèle à notre nouvelle fonction "worker"          
          # Aplatir la liste de listes de features
          hard_negatives_features = [feature_score[0] for sublist in results for feature_score in sublist]

          if not hard_negatives_features:
              print("Aucun nouveau 'hard negative' trouvé. L'entraînement est terminé.")
              break
            
          np.save(os.path.join(SPLITS_FOLDER, f"{HNM_THRESHOLD}"+ "_" f"{len(hard_negatives_features)}" + "hard_feature.npy"), hard_negatives_features)

          
          print(f"{len(hard_negatives_features)} 'hard negatives' ajoutés au jeu d'entraînement.")
          
    else :
        X = np.vstack([Positif_originaux, harminning_70, harminning_50, harminning_80])
        y = np.array([1] * len(Positif_originaux) +[0] * len(harminning_70) + [0] * len(harminning_50)+ [0] * len(harminning_80))
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
        print(f"Normalisation des X_train et X_test...")
        scaler  = StandardScaler().fit(X_train)
        X_train_scaled = scaler.transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        print(f"Entraînement du modèle avec {len(X_train_scaled)} et {len(Positif_originaux)} échantillons...")
        clf.fit(X_train_scaled, y_train)
        y_scores = clf.predict_proba(X_test_scaled)[:, 1]  # Scores de confiance pour la classe
        if HIST :
            print("Génération de l'histogramme des scores de décision...")
            # Séparer les scores des positifs et des négatifs
            scores_pos = y_scores[y_test == 1]
            scores_neg = y_scores[y_test == 0]
            
            plt.figure(figsize=(10, 6))
            sns.histplot(scores_neg, color='red', label='Négatifs (Non-Ecocups)', kde=True, stat="density", linewidth=0)
            sns.histplot(scores_pos, color='green', label='Positifs (Ecocups)', kde=True, stat="density", linewidth=0)
            plt.legend()
            plt.title("Distribution des Scores de Prédiction sur la Validation")
            plt.xlabel("Score de Confiance (Probabilité d'être un écocup)")
            plt.ylabel("Densité")
            plt.grid(True)
            
            hist_save_path = os.path.join(output_folder, "validation_scores_histogram.png")
            plt.savefig(hist_save_path)
            plt.close() # Important pour ne pas bloquer le script
            print(f"Histogramme des scores sauvegardé dans : {hist_save_path}")
        # 3. Sauvegarde du modèle final raffiné
        print("\nEntraînement par HNM terminé.")
        joblib.dump(clf, REFINED_MODEL_PATH)
        print(f"✅ Modèle raffiné sauvegardé dans : {REFINED_MODEL_PATH}")

if __name__ == '__main__':
    # S'assurer que les fonctions de support sont bien remplies
    # (extract_features_advanced et non_max_suppression)
    # avant de lancer le processus.
    run_hnm_refinement()