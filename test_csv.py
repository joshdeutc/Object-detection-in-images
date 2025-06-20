import os
import csv
from detect_recherche_selective import *
import joblib
test_dir = "test/"
output_csv = "result_detection/detection.csv"
model_path = "ecocup_refine_seuil_0.5&0.7&0.8.pkl"
clf = joblib.load(model_path)
DETECTION_THRESHOLD = 0.7

# Liste des fichiers images dans le dossier test/
image_files = sorted([f for f in os.listdir(test_dir) if f.endswith('.jpg')])

with open(output_csv, "w", newline="") as csvfile:
    writer = csv.writer(csvfile)
    for img_file in image_files:
        n = int(os.path.splitext(img_file)[0])  # numéro de l'image
        img_path = os.path.join(test_dir, img_file)
        detections = detect(img_path, clf)
        detections_filtrees = filter_detections_by_size(detections)
        for (x, y, w, h, s) in detections_filtrees:
            writer.writerow([n, y, x, h, w, s])