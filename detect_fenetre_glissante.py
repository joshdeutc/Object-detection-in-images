# evaluate_detector.py (Version Corrigée et Épurée)

import cv2
import numpy as np
import os
import joblib
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, auc

# --- Importations nécessaires pour que joblib puisse charger les objets du modèle ---
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from skimage.feature import hog, local_binary_pattern

## evaluate_detector.py (Version corrigée et synchronisée)

import cv2, numpy as np, os, joblib, matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import precision_recall_curve, auc
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from skimage.feature import hog, local_binary_pattern
import matplotlib.patches as patches
from PIL import Image
from matplotlib.patches import Rectangle

USE_ADVANCED_PREPROCESSING = True
train_annot_folders = ["train/labels_csv_aug"]

### Paramètres de prétraitement et de détection
GAMMA = 0.7  # gamma > 1 éclaircit l'image, < 1 l'assombrit
BILA_D = 75   # Diamètre du filtre bilatéral
BILA_SIGMA_COLOR = 75
BILA_SIGMA_SPACE = 75
ALPHA = 1.3  # Coefficient d'ajustement du contraste
BETA = 0

scale_factors = [1.5, 1, 0.85, 0.75, 0.5]
overlap = 0.75
threshold = 0.7  # Seuil de confiance pour une détection positive
iou_nms_threshold = 0.5 # Seuil pour fusionner les boîtes qui se chevauchent

# --- PARAMÈTRES HOG ---
hog_params = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": 'L2-Hys',
    "feature_vector": True
}

### Pré traitement ####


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

def show_preprocessing_steps(image_path, gamma=GAMMA, bila_d=BILA_D, 
                           bila_sigma_color=BILA_SIGMA_COLOR, 
                           bila_sigma_space=BILA_SIGMA_SPACE, 
                           alpha=ALPHA, beta=BETA):   
    # Chargement de l'image
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Application du filtre bilatéral
    bila_img = cv2.bilateralFilter(image_rgb, bila_d, bila_sigma_color, bila_sigma_space)
    # Application du gamma sur l'image bilatérale
    gamma_img = adjust_gamma(bila_img, gamma=gamma)
    # Ajustement du contraste sur l'image gamma
    final_img = adjust_contrast(gamma_img, alpha=alpha, beta=beta)

    # Affichage
    plt.figure(figsize=(20, 5))
    plt.subplot(1, 4, 1)
    plt.imshow(image_rgb)
    plt.title("Image originale")
    plt.axis("off")

    plt.subplot(1, 4, 2)
    plt.imshow(bila_img)
    plt.title("Après filtre bilatéral")
    plt.axis("off")

    plt.subplot(1, 4, 3)
    plt.imshow(gamma_img)
    plt.title(f"Après gamma (γ={gamma})")
    plt.axis("off")

    plt.subplot(1, 4, 4)
    plt.imshow(final_img)
    plt.title("Après tous les prétraitements")
    plt.axis("off")

    plt.suptitle("Étapes de prétraitement : Bilatéral, Gamma, Contraste")
    plt.tight_layout()
    plt.savefig("preprocessing_steps.png", bbox_inches='tight')
    plt.show()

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


class EcocupDetector:
    def __init__(self):
        self.model, self.scaler, self.window_size = None, None, (64, 64)
    
    ### CETTE MÉTHODE EST MAINTENANT IDENTIQUE À CELLE DE L'ENTRAÎNEMENT ###
    def extract_features(self, image):
        h, w = self.window_size
        try:
            resized_color_image = cv2.resize(image, (w, h))
            gray_image = cv2.cvtColor(resized_color_image, cv2.COLOR_RGB2GRAY)
        except (cv2.error, AttributeError):
            return np.array([])
        preprocessed_image = resized_color_image

        if USE_ADVANCED_PREPROCESSING:
            preprocessed_image = adjust_gamma(preprocessed_image, gamma=GAMMA)
            preprocessed_image = cv2.bilateralFilter(preprocessed_image, BILA_D, BILA_SIGMA_COLOR, BILA_SIGMA_SPACE)
            preprocessed_image = adjust_contrast(preprocessed_image, alpha=ALPHA, beta=BETA)
        

        gray_image = cv2.cvtColor(preprocessed_image, cv2.COLOR_RGB2GRAY)
        hsv_image = cv2.cvtColor(preprocessed_image, cv2.COLOR_RGB2HSV)
        hog_features = hog(gray_image, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm='L2-Hys', feature_vector=True)
        lbp = local_binary_pattern(gray_image, 24, 3, 'uniform')
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=26, range=(0, 26), density=True)
        hsv_image = cv2.cvtColor(resized_color_image, cv2.COLOR_RGB2HSV)
        hist_h = cv2.calcHist([hsv_image], [0], None, [16], [0, 180])
        hist_s = cv2.calcHist([hsv_image], [1], None, [8], [0, 256])
        hist_v = cv2.calcHist([hsv_image], [2], None, [8], [0, 256])
        cv2.normalize(hist_h, hist_h); cv2.normalize(hist_s, hist_s); cv2.normalize(hist_v, hist_v)
        color_hist = np.concatenate([hist_h.flatten(), hist_s.flatten(), hist_v.flatten()])
        
        return np.hstack((hog_features, lbp_hist, color_hist))

    def predict_patch(self, patch):
        if not self.model or not self.scaler:
            raise AttributeError("Le modèle chargé est obsolète ou n'a pas de 'scaler'. Veuillez ré-entraîner.")
        features = self.extract_features(patch)
        if features.size == 0: return 0.0
        scaled_features = self.scaler.transform([features])
        return self.model.predict_proba(scaled_features)[0][1]

# --- FONCTIONS UTILITAIRES POUR L'ÉVALUATION ---
def sliding_window(image, window_size, overlap):
    h, w = image.shape[:2]
    step_x = int(window_size[1] * (1 - overlap)); step_y = int(window_size[0] * (1 - overlap))
    for y in range(0, h - window_size[0] + 1, step_y):
        for x in range(0, w - window_size[1] + 1, step_x):
            yield (x, y, image[y:y + window_size[0], x:x + window_size[1]])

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

def detect_on_image(image_path, detector, scale_factors = scale_factors, overlap= overlap, threshold = threshold, iou_nms_threshold = iou_nms_threshold):
    image = cv2.imread(image_path)
    if image is None: return []
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    detections = []
    win_h, win_w = detector.window_size
    for scale in scale_factors:
        h_orig, w_orig, _ = image.shape
        resized_image = cv2.resize(image, (int(w_orig * scale), int(h_orig * scale)))
        h_res, w_res, _ = resized_image.shape
        if h_res < win_h or w_res < win_w: break
        for (x, y, window) in sliding_window(resized_image, (win_h, win_w), overlap):
            score = detector.predict_patch(window)
            if score > threshold:
                inv_scale = 1 / scale
                detections.append((int(x*inv_scale), int(y*inv_scale), int(win_w*inv_scale), int(win_h*inv_scale), score))
    return non_max_suppression(detections, iou_nms_threshold)

def load_ground_truth_boxes(annot_path):
    # ... (fonction identique)
    boxes = []
    if not os.path.exists(annot_path): return boxes
    try:
        annotations = np.loadtxt(annot_path, delimiter=",")
        if annotations.ndim == 1: annotations = np.array([annotations])
        for row in annotations: boxes.append([int(v) for v in row[:4]])
    except Exception: pass
    return boxes

def show_detections(image_path, detections):
    img = Image.open(image_path)
    fig, ax = plt.subplots(1, figsize=(12, 12))
    ax.imshow(img)
    for (x, y, w, h, score) in detections:
        ax.add_patch(Rectangle((x, y), w, h, edgecolor='lime', linewidth=2, facecolor='none'))
        ax.text(x, y - 10, f"{score:.2f}", color='lime', fontsize=10, bbox=dict(facecolor='black', alpha=0.5))
    ax.set_title(f"{len(detections)} détection(s) finale(s)")
    plt.axis("off")
    plt.show()
    fig.canvas.draw()
    plt.close(fig)

# --- EXÉCUTION DU SCRIPT D'ÉVALUATION ---
if __name__ == '__main__':
    model_path = "ecocup_withouthnm_2.pkl" # Assurez-vous que ce nom correspond à celui du modèle entraîné
    test_folder = "test"
    
    if not os.path.exists(model_path):
        print(f"ERREUR: Fichier modèle '{model_path}' non trouvé. Lancez d'abord le script d'entraînement.")
    else:
        print("Chargement du détecteur...")
        detector = joblib.load(model_path)
        print("✅ Détecteur prêt.")

        img_path = "test/0030.jpg"

        # detections = detect_on_image(img_path, detector)
        # show_detections(img_path, detections)

        show_preprocessing_steps(img_path)

