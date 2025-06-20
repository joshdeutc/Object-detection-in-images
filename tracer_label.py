# analyze_model.py

import cv2
import numpy as np
import os
import pandas as pd
import joblib
import time
from tqdm import tqdm
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog, local_binary_pattern
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt # Ajout nécessaire pour le graphique
from sklearn.metrics import precision_recall_curve, auc # Ajout nécessaire pour les métriques
import seaborn as sns


TRACER_COURBE = False
USE_HARD_NEGATIVE_MINING = not TRACER_COURBE
USE_ADVANCED_PREPROCESSING = not TRACER_COURBE
model_path = "ecocup_detector_advanced_3.pkl"
train_neg_folder = "train/images/neg"

HNM_THRESHOLD = 0.47  # Seuil de confiance pour considérer une détection comme un "hard negative"

### Paramètres de prétraitement et de détection
GAMMA = 0.5  # gamma > 1 éclaircit l'image, < 1 l'assombrit
BILA_D = 3   # Diamètre du filtre bilatéral
BILA_SIGMA_COLOR = 25
BILA_SIGMA_SPACE = 25
ALPHA = 1.5  # Coefficient d'ajustement du contraste
BETA = -2
hog_params = {"orientations": 9, "pixels_per_cell": (8, 8), "cells_per_block": (2, 2), "block_norm": 'L2-Hys', "feature_vector": True}




def find_optimal_f1_threshold(precision, recall, thresholds):
    """
    Trouve le seuil qui maximise le score F1 à partir des données de la courbe P-R.
    """
    # Le tableau 'thresholds' a une longueur de n-1 par rapport à precision/recall
    # On ajoute le dernier seuil (1.0) pour l'alignement
    thresholds = np.append(thresholds, 1.0)
    
    # Calcul des scores F1 pour chaque seuil
    f1_scores = (2 * precision * recall) / (precision + recall)
    
    # Gérer la division par zéro si precision+recall = 0
    f1_scores = np.nan_to_num(f1_scores)
    
    # Trouver l'index du meilleur score F1
    best_idx = np.argmax(f1_scores)
    
    # Retourner le seuil, le score F1 et les P/R correspondants
    return thresholds[best_idx], f1_scores[best_idx], precision[best_idx], recall[best_idx]

def sliding_window(image, window_size, overlap):
    h, w = image.shape[:2]
    step_x = int(window_size[1] * (1 - overlap)); step_y = int(window_size[0] * (1 - overlap))
    for y in range(0, h - window_size[0] + 1, step_y):
        for x in range(0, w - window_size[1] + 1, step_x):
            yield (x, y, image[y:y + window_size[0], x:x + window_size[1]])


def adjust_contrast(image, alpha=ALPHA, beta=BETA):
    """
    Ajuste le contraste d'une image.
    alpha > 1 augmente le contraste, alpha < 1 le diminue.
    beta ajuste la luminosité (0 = inchangé).
    """
    # cv2.convertScaleAbs applique la transformation: output = image * alpha + beta
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

def adjust_gamma(image, gamma=1.0):
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)
print("--- Outil d'analyse de modèle et de recherche de seuil ---")

# --- 1. DÉFINITIONS ET PARAMÈTRES ---

# Définition de la classe "coquille" pour le chargement.
# Elle doit exister pour que Python sache comment reconstruire l'objet.
class EcocupDetector:
    def __init__(self):
        self.model, self.scaler, self.window_size = None, None, (64, 64)

    def extract_features(self, image):
        h, w = self.window_size
        try:
            resized_color_image = cv2.resize(image, (w, h))
        except (cv2.error, AttributeError):
            return np.array([])
        
        # --- PIPELINE DE PRÉ-TRAITEMENT ---
        preprocessed_image = resized_color_image
        if USE_ADVANCED_PREPROCESSING:
            preprocessed_image = cv2.bilateralFilter(preprocessed_image, BILA_D, BILA_SIGMA_COLOR, BILA_SIGMA_SPACE)
            preprocessed_image = adjust_gamma(preprocessed_image, gamma=GAMMA)
            preprocessed_image = adjust_contrast(preprocessed_image, alpha=ALPHA, beta=BETA)

        gray_image = cv2.cvtColor(preprocessed_image, cv2.COLOR_RGB2GRAY)
        hsv_image = cv2.cvtColor(preprocessed_image, cv2.COLOR_RGB2HSV)

        # --- EXTRACTION DES CARACTÉRISTIQUES ---
        hog_features = hog(gray_image, **hog_params)
        lbp = local_binary_pattern(gray_image, 24, 3, 'uniform')
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=26, range=(0, 26), density=True)
        hist_h = cv2.calcHist([hsv_image], [0], None, [16], [0, 180]); cv2.normalize(hist_h, hist_h)
        hist_s = cv2.calcHist([hsv_image], [1], None, [8], [0, 256]); cv2.normalize(hist_s, hist_s)
        hist_v = cv2.calcHist([hsv_image], [2], None, [8], [0, 256]); cv2.normalize(hist_v, hist_v)
        color_hist = np.concatenate([hist_h.flatten(), hist_s.flatten(), hist_v.flatten()])
        
        return np.hstack((hog_features, lbp_hist, color_hist))

    def predict_patch(self, patch):
        if not self.model or not self.scaler: raise RuntimeError("Modèle/Scaler non entraînés.")
        features = self.extract_features(patch)
        if features.size == 0: return 0.0
        scaled_features = self.scaler.transform([features])
        return self.model.predict_proba(scaled_features)[0][1]
    
    def _mine_hard_negatives(self, neg_folder):
        image_files = [os.path.join(neg_folder, f) for f in os.listdir(neg_folder) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        
        # n_jobs=-2 laisse un coeur libre pour que le PC ne freeze pas
        results = Parallel(n_jobs=-2)(delayed(self._mine_in_single_image)(path) for path in tqdm(image_files, desc="Hard Negative Mining"))
        
        # Aplatir la liste de listes
        hard_negatives = [patch for sublist in results for patch in sublist]
        return hard_negatives

    ### NOUVEAU : Fonction de support pour la parallélisation ###
    def _mine_in_single_image(self, image_path):
        hard_negatives_found = []
        img = cv2.imread(image_path)
        if img is None: return hard_negatives_found
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        win_h, win_w = self.window_size
        for (x, y, window) in sliding_window(img, (win_h, win_w), 0.4):
            # On utilise predict_patch qui gère l'extraction ET le scaling
            score = self.predict_patch(window)
            if score > HNM_THRESHOLD:
                hard_negatives_found.append(window)
        return hard_negatives_found

# Votre fonction pour trouver le seuil optimal
def find_optimal_f1_threshold(precision, recall, thresholds):
    """
    Trouve le seuil qui maximise le score F1.
    """
    thresholds = np.append(thresholds, 1.0)
    f1_scores = (2 * precision * recall) / (precision + recall)
    f1_scores = np.nan_to_num(f1_scores)
    best_idx = np.argmax(f1_scores)
    return thresholds[best_idx], f1_scores[best_idx], precision[best_idx], recall[best_idx]

# Chemins vers les fichiers sauvegardés par le script d'entraînement
output_folder = "results"
 
splits_folder = "data_splits"
os.makedirs(splits_folder, exist_ok=True)
X_test_path = os.path.join(splits_folder, "X_test.npy")
y_test_path = os.path.join(splits_folder, "y_test.npy")
X_train_path = os.path.join(splits_folder, "X_train.npy")
y_train_path = os.path.join(splits_folder, "y_train.npy")

detector = joblib.load(model_path)
print("Chargement du modèle :", model_path)
X_test_raw = np.load(X_test_path)
y_test = np.load(y_test_path) # La variable `y_test` est maintenant définie
X_train_raw = np.load(X_train_path)
y_train = np.load(y_train_path) # La variable `y_train` est maintenant définie
print("✅ Fichiers chargés.")
X_test_scaled = X_test_raw
X_train_scaled = X_train_raw
os.makedirs(output_folder, exist_ok=True)

# --- 2. CHARGEMENT ET PRÉPARATION ---

    # Vérification de l'existence des fichiers
if not all(os.path.exists(p) for p in [model_path, X_test_path, y_test_path]):
    print("ERREUR: Le modèle ou les fichiers de validation du dossier 'data_splits' sont manquants.")
    print("Veuillez d'abord lancer le script 'train_detector.py' pour les générer.")
else:

    # Préparation des données en utilisant le scaler du modèle chargé
    print("Mise à l'échelle des données de test...")
    
    # Prédiction des scores sur l'ensemble de validation
    print("Calcul des scores de prédiction...")
    y_scores = detector.predict_proba(X_test_scaled)[:, 1] # La variable `y_scores` est maintenant définie

    # --- 3. ANALYSE ET TRACÉ DE LA COURBE (Votre code) ---
    if TRACER_COURBE :
        print("Calcul de la courbe Précision-Rappel et de l'AP...")
        precision, recall, thresholds = precision_recall_curve(y_test, y_scores)
        average_precision = auc(recall, precision)

        # Recherche du seuil optimal
        best_threshold, best_f1, best_precision, best_recall = find_optimal_f1_threshold(precision, recall, thresholds)

        print("\n" + "="*30)
        print("          RÉSULTATS DE L'ANALYSE")
        print("="*30)
        print(f"Précision Moyenne (AP) du modèle : {average_precision:.4f}")
        print("\n--- Seuil Optimal (basé sur le F1-Score) ---")
        print(f"Meilleur seuil trouvé : {best_threshold:.4f}")
        print(f"  - Score F1 à ce seuil : {best_f1:.4f}")
        print(f"  - Précision à ce seuil: {best_precision:.4f}")
        print(f"  - Rappel à ce seuil   : {best_recall:.4f}")
        print("="*30)

        # Création et sauvegarde du graphique
        plt.figure(figsize=(10, 7))
        plt.plot(recall, precision, color='royalblue', alpha=0.8, label='Courbe Précision-Rappel')
        plt.fill_between(recall, precision, step='post', alpha=0.2, color='royalblue')
        plt.scatter(best_recall, best_precision, marker='o', color='red', s=100, zorder=5, label=f'Meilleur F1-Score (Seuil={best_threshold:.2f})')
        plt.xlabel('Rappel (Recall)')
        plt.ylabel('Précision (Precision)')
        plt.ylim([0.0, 1.05]); plt.xlim([0.0, 1.0])
        plt.title(f'Courbe Précision-Rappel de Validation\nAP = {average_precision:0.4f}')
        plt.legend()
        plt.grid(True)
        os.makedirs(os.path.join(output_folder, model_path + '/'), exist_ok=True)
        save_path = os.path.join(output_folder, model_path + '/' + "validation_precision_recall_curve.png")
        plt.savefig(save_path)
        plt.show() # On peut l'afficher ici, car ce script est interactif
        
        print(f"\n✅ Graphique d'analyse sauvegardé dans : {save_path}")
    else :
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



  