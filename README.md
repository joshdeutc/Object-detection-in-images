# Projet_SY32

## Description des fichiers Python

Ce projet contient plusieurs fichiers Python. Voici un résumé de leur fonctionnement :

### Variables configurables

Dans chaque fichier, vous trouverez des variables que vous pouvez modifier :
- les paramètres de prétraitement,
- les chemins vers les dossiers à utiliser,
- d'autres paramètres spécifiques comme le seuil du Hard Negative Mining (HNM) ou de l’IoU.

### Scripts disponibles

- `detect_fenetre_glissante.py`  
  Permet d'exécuter une détection à l’aide d’une fenêtre glissante sur une image spécifiée.

- `detect_recherche_selective.py`  
  Permet d'exécuter une détection en utilisant la méthode de recherche sélective sur une image spécifiée.

- `test_csv.py`  
  Génère les annotations au format CSV pour l’ensemble des images.

- `fenetre_glissante_avec_random_forest.py`  
  Entraîne un modèle en utilisant une fenêtre glissante et un classifieur Random Forest.

- `recherche_selective_avec_random_forest.py`  
  Entraîne un modèle en utilisant la recherche sélective et un Random Forest.

- `tracer_label.py`  
  Permet de :
  - tracer les histogrammes des échantillons positifs et négatifs ;
  - ou de tracer l'aire sous la courbe (AUC) pour les données de validation, afin de choisir un seuil optimal.

- `finetuning.py`  
  Réalise une passe de Hard Negative Mining, entraîne un modèle de départ, et produit un modèle affiné basé sur les faux positifs difficiles à éliminer.
