# train_detector.py (Version finale avec Pré-traitement Avancé et Hard Negative Mining)

import cv2
import numpy as np
import os
import pandas as pd
import joblib
import time
import seaborn as sns
from tqdm import tqdm
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from skimage.feature import hog, local_binary_pattern
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt # Ajout nécessaire pour le graphique
from sklearn.metrics import precision_recall_curve, auc # Ajout nécessaire pour les métriques

print("--- Script d'entraînement du détecteur d'Ecocups (Complet) ---")

# --- PARAMÈTRES DE CONTRÔLE ---
FORCE_RETRAIN = True
# Activez/désactivez ces options pour expérimenter
USE_ADVANCED_PREPROCESSING = True
USE_HARD_NEGATIVE_MINING = False
HIST = True  # Afficher les histogrammes de précision et rappel
HNM_THRESHOLD = 0.8  # Seuil de confiance pour considérer une détection comme un "hard negative"
iou_threshold = 0.5


# --- PARAMÈTRES ET CHEMINS ---
model_path = "ecocup_withouthnm_2.pkl"
train_pos_folders = ["train/images/pos_aug"]
train_annot_folders = ["train/labels_csv_aug"]
train_neg_folder = "train/images/neg"
hog_params = {"orientations": 9, "pixels_per_cell": (8, 8), "cells_per_block": (2, 2), "block_norm": 'L2-Hys', "feature_vector": True}
output_folder = "results"  # Dossier de sortie pour les graphiques et résultats
# --- PARAMÈTRES DE PRÉ-TRAITEMENT ---
GAMMA = 0.8  # gamma > 1 éclaircit l'image, < 1 l'assombrit
BILA_D = 1   # Diamètre du filtre bilatéral
BILA_SIGMA_COLOR = 100
BILA_SIGMA_SPACE = 100
ALPHA = 1.5  # Coefficient d'ajustement du contraste
BETA = -0.5

# --- Margins pour le recadrage des patchs ---
MARGIN_RATIO = 1.5

def crop_patch_with_margin(image, x, y, w, h, margin_ratio=MARGIN_RATIO):
    h_img, w_img, _ = image.shape
    cx, cy = x + w / 2, y + h / 2
    w_margin, h_margin = w * margin_ratio, h * margin_ratio
    x0 = int(max(0, cx - w_margin / 2))
    y0 = int(max(0, cy - h_margin / 2))
    x1 = int(min(w_img, cx + w_margin / 2))
    y1 = int(min(h_img, cy + h_margin / 2))
    return image[y0:y1, x0:x1]


def non_max_suppression(boxes_with_scores, iou_threshold):
    if not boxes_with_scores: return []
    boxes = np.array([b[:4] for b in boxes_with_scores]); scores = np.array([b[4] for b in boxes_with_scores])
    x1, y1, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x2, y2 = x1 + w, y1 + h; areas = w * h
    order = scores.argsort()[::-1]; keep = []
    while order.size > 0:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        w_inter = np.maximum(0.0, xx2 - xx1); h_inter = np.maximum(0.0, yy2 - yy1)
        intersection = w_inter * h_inter; iou = intersection / (areas[i] + areas[order[1:]] - intersection)
        inds = np.where(iou <= iou_threshold)[0]; order = order[inds + 1]
    return [boxes_with_scores[i] for i in keep]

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

def calculate_ecocup_sizes():
    all_h, all_w = [], []
    for af in train_annot_folders:
        if not os.path.exists(af): continue
        for cf in os.listdir(af):
            if not cf.endswith(".csv"): continue
            try:
                b = np.loadtxt(os.path.join(af, cf), delimiter=",")
                if b.ndim == 1: b = np.array([b])
                for bb in b: all_h.append(bb[2]); all_w.append(bb[3])
            except Exception: continue
    if not all_h: return (64, 64)
    ah, aw = int(np.mean(all_h)), int(np.mean(all_w))
    pph, ppw = hog_params["pixels_per_cell"]
    ah = max(pph, int(round(ah/pph)*pph)); aw = max(ppw, int(round(aw/ppw)*ppw))
    return (ah, aw)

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

class EcocupDetector:
    def __init__(self):
        self.model, self.scaler, self.window_size = None, None, calculate_ecocup_sizes()
        print(f"Taille de fenêtre calculée pour l'entraînement : {self.window_size}")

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

    def train(self, pos_folders, neg_folder, annot_folders, use_hnm=USE_HARD_NEGATIVE_MINING):
        pos_samples, neg_patches = self._load_and_prepare_data(pos_folders, neg_folder, annot_folders)
        print(f"Données initiales: {len(pos_samples)} positifs, {len(neg_patches)} négatifs.")
        if not pos_samples or not neg_patches: print("ERREUR: Données insuffisantes."); return

        all_samples = pos_samples + neg_patches
        labels = [1] * len(pos_samples) + [0] * len(neg_patches)
        
        print("Extraction des caractéristiques initiales...")
        features = np.array([self.extract_features(s) for s in tqdm(all_samples, desc="Extraction Caractéristiques") if self.extract_features(s).size > 0])
        labels = np.array([labels[i] for i, s in enumerate(all_samples) if self.extract_features(s).size > 0])
        
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(features, labels, test_size=0.25, random_state=42, stratify=labels)
        print("Mise à l'échelle des caractéristiques...")
        self.scaler = StandardScaler().fit(X_train_raw)
        X_train_scaled = self.scaler.transform(X_train_raw)
        X_test_scaled = self.scaler.transform(X_test_raw)

        ### NOUVEAU BLOC : Sauvegarde de tous les ensembles de données ###
        splits_folder = "data_splits"
        os.makedirs(splits_folder, exist_ok=True)
        print(f"\nSauvegarde des ensembles de données dans le dossier '{splits_folder}'...")

        # On sauvegarde les données brutes (non-scalées) pour une flexibilité maximale
        np.save(os.path.join(splits_folder, "X_train.npy"), X_train_scaled)
        np.save(os.path.join(splits_folder, "y_train.npy"), y_train)
        np.save(os.path.join(splits_folder, "X_test.npy"), X_test_scaled)
        np.save(os.path.join(splits_folder, "y_test.npy"), y_test)

        print("✅ Ensembles d'entraînement et de validation sauvegardés avec succès.")
        
        print("\nEntraînement du modèle de base...")
        self.model = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42, class_weight='balanced')
        self.model.fit(X_train_scaled, y_train)
        print("\n--- Évaluation du modèle sur l'ensemble de validation ---")
        
        # 1. Prédire les probabilités sur les données de validation
        # On s'intéresse à la probabilité de la classe positive (classe 1)
        y_scores = self.model.predict_proba(X_test_scaled)[:, 1]
        
        # 2. Calculer la précision, le rappel et l'AP
        precision, recall, _ = precision_recall_curve(y_test, y_scores)
        average_precision = auc(recall, precision)
        
        print(f"Précision (accuracy) sur la validation : {self.model.score(X_test_scaled, y_test):.4f}")
        print(f"Précision Moyenne (Average Precision - AP) : {average_precision:.4f}")

        if use_hnm:
            print("\n--- Lancement du cycle de Hard Negative Mining ---")
            hard_negatives = self._mine_hard_negatives(neg_folder)
            if hard_negatives:
                print(f"{len(hard_negatives)} 'hard negatives' trouvés. Ré-entraînement...")
                hn_features = np.array([self.extract_features(h) for h in tqdm(hard_negatives, desc="Extraction HN")])
                hn_features_scaled = self.scaler.transform(hn_features)
                X_train_combined = np.vstack((X_train_scaled, hn_features_scaled))
                y_train_combined = np.hstack((y_train, np.zeros(len(hard_negatives))))
                self.model.fit(X_train_combined, y_train_combined)
                print(f"Précision après HNM sur la validation : {self.model.score(X_test_scaled, y_test):.4f}")
                y_scores = self.model.predict_proba(X_test_scaled)[:, 1]
                # 2. Calculer la précision, le rappel et l'AP
                precision, recall, _ = precision_recall_curve(y_test, y_scores)
                average_precision = auc(recall, precision)
                print(f"Précision Moyenne après HNM (Average Precision - AP) : {average_precision:.4f}")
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

    def _load_and_prepare_data(self, pos_folders, neg_folder, annot_folders):
        pos_samples = []
        total_annotations = 0
        for img_folder, annot_folder in zip(pos_folders, annot_folders):
            if not os.path.exists(annot_folder): continue
            print(f"Chargement et filtrage depuis : {annot_folder}")
            for filename in os.listdir(annot_folder):
                if not filename.endswith('.csv'): continue
                image_path = next((os.path.join(img_folder, filename.replace('.csv', ext)) for ext in ['.jpg', '.png', '.jpeg'] if os.path.exists(os.path.join(img_folder, filename.replace('.csv', ext)))), None)
                if not image_path: continue
                
                image = cv2.imread(image_path)
                if image is None: continue
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                try:
                    annotations = pd.read_csv(os.path.join(annot_folder, filename), header=None)
                    for _, row in annotations.iterrows():
                        total_annotations += 1
                        # --- FILTRAGE PAR DIFFICULTÉ ---
                        # Si la 5ème colonne existe et n'est pas égale à 0, on ignore cet exemple
                        if len(row) > 4 and row[4] != 0:
                            continue # On passe au suivant
                        
                        x, y, w, h = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                        patch = crop_patch_with_margin(image, x, y, w, h)
                        if patch.size > 0: pos_samples.append(patch)
                except Exception: continue
        
        print(f"{total_annotations} annotations totales lues, {len(pos_samples)} conservées (difficulté=0).")
        
        neg_patches = []
        if os.path.exists(neg_folder):
            print(f"Création de patchs négatifs depuis : {neg_folder}")
            win_h, win_w = self.window_size
            for filename in tqdm(os.listdir(neg_folder), desc="Création patchs négatifs"):
                if not filename.lower().endswith(('.jpg', '.png', '.jpeg')): continue
                img = cv2.imread(os.path.join(neg_folder, filename))
                if img is None: continue
                for _ in range(10): # 10 patch par image négative pour l'équilibre
                    h_img, w_img, _ = img.shape
                    if h_img > win_h and w_img > win_w:
                        x, y = np.random.randint(0, w_img-win_w), np.random.randint(0, h_img-win_h)
                        neg_patches.append(img[y:y+win_h, x:x+win_w])
        return pos_samples, neg_patches
    
     ### NOUVEAU : Méthode principale pour le HNM ###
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

# --- EXÉCUTION DU SCRIPT D'ENTRAÎNEMENT ---
if __name__ == '__main__':
    start_time = time.time()
    
    if FORCE_RETRAIN:
        print("Initialisation du détecteur...")
        detector = EcocupDetector()
        
        print("\nLancement de l'entraînement...")
        detector.train(
            pos_folders=train_pos_folders,
            annot_folders=train_annot_folders,
            neg_folder=train_neg_folder,
            use_hnm=USE_HARD_NEGATIVE_MINING
        )
        
        if detector.model:
            print(f"\nEntraînement terminé. Sauvegarde du modèle dans : {model_path}")
            joblib.dump(detector, model_path)
            print("✅ Modèle sauvegardé avec succès.")
        else:
            print("❌ L'entraînement a échoué. Aucun modèle à sauvegarder.")
    else:
        print("FORCE_RETRAIN est à False. Aucune action effectuée.")
        
    end_time = time.time()
    print(f"\nTemps total de l'entraînement : {end_time - start_time:.2f} secondes.")

    