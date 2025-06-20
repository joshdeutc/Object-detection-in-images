import cv2
import numpy as np
import os
import joblib
import time
from tqdm import tqdm
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from skimage.feature import hog, local_binary_pattern
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier # MODIFIÉ
from sklearn.model_selection import train_test_split # NOUVEAU
import seaborn as sns
import matplotlib.pyplot as plt 



print("--- Script d'entraînement AVANCÉ (Sélectif + Features Complètes + HNM Optionnel) ---")



MIN_ASPECT_RATIO = 1.2  # Hauteur doit être au moins 1.2x plus grande que la largeur
MAX_ASPECT_RATIO = 2.5 


USE_ADVANCED_PREPROCESSING = True
### Paramètres de prétraitement et de détection
GAMMA = 0.7  # gamma > 1 éclaircit l'image, < 1 l'assombrit
BILA_D = 75   # Diamètre du filtre bilatéral
BILA_SIGMA_COLOR = 75
BILA_SIGMA_SPACE = 75
ALPHA = 1.3  # Coefficient d'ajustement du contraste
BETA = 0

# --- PARAMÈTRES DE CONTRÔLE ---
FORCE_RETRAIN = True
USE_HARD_NEGATIVE_MINING = True # Activez ou désactivez le HNM ici
RANDOM_FOREST = True
SVM = not RANDOM_FOREST # Si vous voulez utiliser SVM à la place du RandomForest
HIST = True  # Afficher les histogrammes de précision et rappel

# --- PARAMÈTRES ---
model_path = "ecocup_tryingpls_0.05%.pkl"
train_pos_folder = "train/images/pos_aug"
train_annot_folder = "train/labels_csv_aug"
train_neg_folder = "train/images/neg"
output_folder = "results"  # Dossier de sortie pour les graphiques et résultats

WINDOW_SIZE = (128, 80)
HOG_PARAMS = {"orientations": 9, "pixels_per_cell": (8, 8), "cells_per_block": (2, 2), "feature_vector": True}
HNM_ITERATIONS = 1; HNM_THRESHOLD = 0.7; HNM_NMS_IOU = 0.5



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


def mine_hard_negatives_in_image(image_path, clf):
    """
    Worker qui trouve les hard negatives dans UNE SEULE image.
    Cette fonction est conçue pour être parallélisée.
    """
    image = cv2.imread(image_path)
    if image is None: 
        return []

    # On filtre les propositions pour ne garder que les verticales
    candidate_boxes = get_selective_search_proposals(image)
    vertical_candidates = []
    for (x, y, w, h) in candidate_boxes:
        if w < 20 or h < 20 or w == 0 or h == 0: continue
        aspect_ratio = h / w
        if MIN_ASPECT_RATIO <= aspect_ratio <= MAX_ASPECT_RATIO:
            vertical_candidates.append((x, y, w, h))

    # On classifie les candidats restants
    detections = []
    for (x, y, w, h) in vertical_candidates:
        patch = image[y:y+h, x:x+w]
        features = extract_features_advanced(patch)
        if features.size == 0: continue

        # On utilise la méthode de prédiction du pipeline
        if hasattr(clf, 'decision_function'):
            score = clf.decision_function([features])[0] # Pour SVM
        else:
            score = clf.predict_proba([features])[0][1] # Pour RandomForest

        if score > HNM_THRESHOLD:
            detections.append({'box': (x,y,w,h), 'score': score, 'features': features})
    
    # On applique le NMS sur les faux positifs de cette image
    if not detections: 
        return []

    boxes = np.array([d['box'] for d in detections])
    scores = np.array([d['score'] for d in detections])
    kept_indices = non_max_suppression(boxes, scores, HNM_NMS_IOU)
    
    # On ne retourne que les features des boîtes conservées
    hard_negatives_for_image = [detections[idx]['features'] for idx in kept_indices]
    
    return hard_negatives_for_image

def crop_patch_with_margin(image, x, y, w, h, margin_ratio=1.2):
    h_img, w_img, _ = image.shape
    cx, cy = x + w / 2, y + h / 2
    w_margin, h_margin = w * margin_ratio, h * margin_ratio
    x0 = int(max(0, cx - w_margin / 2)); y0 = int(max(0, cy - h_margin / 2))
    x1 = int(min(w_img, cx + w_margin / 2)); y1 = int(min(h_img, cy + h_margin / 2))
    return image[y0:y1, x0:x1]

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
        xx1 = np.maximum(x1[i], x1[indices[1:]]); yy1 = np.maximum(y1[i], y1[indices[1:]])
        xx2 = np.minimum(x2[i], x2[indices[1:]]); yy2 = np.minimum(y2[i], y2[indices[1:]])
        w = np.maximum(0, xx2 - xx1); h = np.maximum(0, yy2 - yy1)
        inter_area = w * h
        iou = inter_area / (areas[i] + areas[indices[1:]] - inter_area + 1e-6)
        # L'indexation correcte pour supprimer les éléments
        indices_to_keep = np.where(iou <= iou_threshold)[0]
        indices = indices[indices_to_keep + 1]
    return keep

def _load_data(annot_folder, img_folder, neg_folder):
    pos_samples = []
    if os.path.exists(annot_folder):
        for filename in tqdm(os.listdir(annot_folder), desc="Chargement des positifs"):
            if not filename.endswith('.csv'): continue
            base_name = filename.replace('.csv', '')
            image_path = next((os.path.join(img_folder, base_name + ext) for ext in ['.jpg', '.png', '.jpeg'] if os.path.exists(os.path.join(img_folder, base_name + ext))), None)
            if not image_path: continue
            image = cv2.imread(image_path)
            if image is None: continue
            annotations = np.loadtxt(os.path.join(annot_folder, filename), delimiter=",")
            if annotations.ndim == 1: annotations = np.array([annotations])
            for row in annotations:
                if len(row) > 4 and row[4] != 0: continue
                x, y, w, h = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                pos_samples.append(crop_patch_with_margin(image, x, y, w, h))
    neg_patches = []
    if os.path.exists(neg_folder):
        for filename in tqdm(os.listdir(neg_folder), desc="Chargement des négatifs"):
            if not filename.lower().endswith(('.jpg', '.png')): continue
            image = cv2.imread(os.path.join(neg_folder, filename))
            if image is None: continue
            for _ in range(5):
                h_img, w_img, _ = image.shape
                win_h, win_w = WINDOW_SIZE
                if h_img > win_h and w_img > win_w:
                    x = np.random.randint(0, w_img - win_w)
                    y = np.random.randint(0, h_img - win_h)
                    neg_patches.append(image[y:y+win_h, x:x+win_w])
    return pos_samples, neg_patches

def train_advanced_model():
    # --- 1. PRÉPARATION DES DONNÉES ---
    print("Préparation des données initiales...")
    # Remplacez _load_data par la vraie fonction de chargement
    pos_samples, neg_patches = _load_data(train_annot_folder, train_pos_folder, train_neg_folder)
    print(f"Données initiales chargées : {len(pos_samples)} positifs, {len(neg_patches)} négatifs.")

    X_pos_features = [extract_features_advanced(p) for p in tqdm(pos_samples, desc="Features Positives")]
    X_neg_features = [extract_features_advanced(p) for p in tqdm(neg_patches, desc="Features Négatives")]
    
    X_pos_features = [f for f in X_pos_features if f.size > 0]
    X_neg_features = [f for f in X_neg_features if f.size > 0]

    X_initial = np.array(X_pos_features + X_neg_features)
    y_initial = np.array([1]*len(X_pos_features) + [0]*len(X_neg_features))

    # --- 2. DÉCOUPAGE EN ENSEMBLES D'ENTRAÎNEMENT ET DE VALIDATION ---
    X_train, X_test, y_train, y_test = train_test_split(
        X_initial, y_initial, test_size=0.1, random_state=42, stratify=y_initial
    )

    print(f"Jeu de données découpé : {len(X_train)} pour l'entraînement, {len(X_test)} pour la validation.")

    ### NOUVEAU BLOC : Sauvegarde de tous les ensembles de données ###
    splits_folder = "data_splits"
    os.makedirs(splits_folder, exist_ok=True)
    print(f"\nSauvegarde des ensembles de données dans le dossier '{splits_folder}'...")

    # On sauvegarde les données brutes (non-scalées) pour une flexibilité maximale
    np.save(os.path.join(splits_folder, "X_train.npy"), X_train)
    np.save(os.path.join(splits_folder, "y_train.npy"), y_train)
    np.save(os.path.join(splits_folder, "X_test.npy"), X_test)
    np.save(os.path.join(splits_folder, "y_test.npy"), y_test)
    np.save(os.path.join(splits_folder, "negatif_originaux.npy"), X_neg_features)
    np.save(os.path.join(splits_folder, "positif_originaux.npy"), X_pos_features)
    np.save(os.path.join(splits_folder, "X_initiale.npy"), X_initial)
    np.save(os.path.join(splits_folder, "y_initiale.npy"), y_initial)
    

    print("✅ Ensembles d'entraînement et de validation sauvegardés avec succès.")
# --- 3. CRÉATION ET ENTRAÎNEMENT DU PIPELINE ---
    clf = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42, class_weight='balanced'))

    # On fait un premier entraînement sur les données de base
    print(f"Entraînement initial avec {len(X_train)} échantillons...")
    clf.fit(X_train, y_train)
    print(f"Score de base sur validation : {clf.score(X_test, y_test):.4f}")

    if USE_HARD_NEGATIVE_MINING:
      # On utilise X_train et y_train pour l'entraînement itératif
      # X_test et y_test restent intacts pour l'évaluation finale
      X_train_current = X_train 
      y_train_current = y_train

      for i in range(HNM_ITERATIONS):
          print(f"\n--- CYCLE D'ENTRAÎNEMENT N°{i+1}/{HNM_ITERATIONS} ---")
          
          # Le pipeline est déjà défini, on l'entraîne sur les données actuelles
          print(f"Entraînement du modèle avec {len(X_train_current)} échantillons...")
          clf.fit(X_train_current, y_train_current)
          print(f"Performance sur validation : {clf.score(X_test, y_test):.4f}")

          print("Lancement du Hard Negative Mining (parallélisé)...")
          neg_image_files = [os.path.join(train_neg_folder, f) for f in os.listdir(train_neg_folder) if f.lower().endswith(('.jpg', '.png'))]
          # 1. On s'assure que random est bien importé (ajoutez "import random" en haut de votre fichier)
          import random
        
          # 2. On mélange la liste des fichiers pour garantir l'aléatoire à chaque cycle
          random.shuffle(neg_image_files)
          
          # 3. On ne garde que les 60% premiers de la liste mélangée
          subset_size = int(len(neg_image_files) * 0.1)
          files_to_mine = neg_image_files[:subset_size]
          
          print(f"Mining sur un sous-ensemble de {len(files_to_mine)}/{len(neg_image_files)} images négatives.")

          ### --- FIN DE LA MODIFICATION --- ###
          
          # La boucle Parallel utilise maintenant la liste réduite "files_to_mine"
          results = Parallel(n_jobs=-2)(delayed(mine_hard_negatives_in_image)(path, clf) for path in tqdm(files_to_mine, desc=f"HNM - Cycle {i+1}"))
          # Appel parallèle à notre nouvelle fonction "worker"          
          # Aplatir la liste de listes de features
          hard_negatives_features = [feature for sublist in results for feature in sublist]

          if not hard_negatives_features:
              print("Aucun nouveau 'hard negative' trouvé. L'entraînement est terminé.")
              break
            
          np.save(os.path.join(splits_folder, f"{HNM_THRESHOLD}"+ "_" f"{len(hard_negatives_features)}" + "hard_feature.npy"), hard_negatives_features)

          
          print(f"{len(hard_negatives_features)} 'hard negatives' ajoutés au jeu d'entraînement.")
          
          # On ajoute les nouveaux négatifs à l'ensemble d'entraînement pour le prochain cycle
          X_train_current = np.vstack([X_train_current, np.array(hard_negatives_features)])
          y_train_current = np.hstack([y_train_current, np.zeros(len(hard_negatives_features))])

          # On ré-entraîne le modèle avec le jeu de données enrichi
          print("Ré-entraînement du modèle...")
          clf.fit(X_train_current, y_train_current)
          print(f"Nouveau score sur validation : {clf.score(X_test, y_test):.4f}")

    print("✅ Entraînement terminé.")
    
    # --- 4. ÉVALUATION FINALE SUR L'ENSEMBLE DE VALIDATION MIS DE CÔTÉ ---
    print("\n--- Évaluation finale sur l'ensemble de validation ---")
    
    # On donne les données de test BRUTES au pipeline, il s'occupe du scaling
    final_score = clf.score(X_test, y_test)
    y_scores = clf.predict_proba(X_test)[:, 1]
    
    print(f"Précision finale sur la validation : {final_score:.4f}")
    
    # --- 5. AFFICHAGE DE L'HISTOGRAMME (Votre code, maintenant correct) ---
    if HIST: # On suppose qu'une variable HIST = True est définie
        print("Génération de l'histogramme des scores de décision...")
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
        plt.close()
        print(f"Histogramme des scores sauvegardé dans : {hist_save_path}")
    
    
    # Évaluation finale sur l'ensemble de test mis de côté
    final_score = clf.score(X_test, y_test)
    print(f"✅ Précision finale sur l'ensemble de validation : {final_score:.4f}")
    joblib.dump(clf, model_path)
    print(f"✅ Modèle avancé sauvegardé dans : {model_path}")
    
    return clf

if __name__ == '__main__':
    train_advanced_model()