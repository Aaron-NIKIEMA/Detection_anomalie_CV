# Inspection visuelle industrielle par détection d'anomalies non supervisée

Projet de Computer Vision, 2iE, filière IIAA, Master 1 S7.

On entraîne des modèles uniquement sur des images de pièces **saines** du dataset MVTec AD, puis on détecte (score par image) et on localise (carte par pixel) des défauts jamais vus.

## Contenu

| Fichier | Rôle |
|---|---|
| `mvtec.py` | Code commun à tous les notebooks : catégories, découpage train / validation / test, lecture des images et des masques, augmentations sans risque, enregistrement et relecture des prédictions. |
| `notebooks/01_exploration.ipynb` | Section 3.1 : exploration du dataset, objets alignés et textures, chargement des données et augmentations. |
| `notebooks/02_autoencodeur.ipynb` | Section 3.2 : autoencodeur convolutionnel (baseline) et documentation de ses échecs. GPU conseillé. |
| `notebooks/03_padim.ipynb` | Section 3.3 : PaDiM (une loi gaussienne par position sur des caractéristiques pré-entraînées). GPU conseillé. |
| `notebooks/04_patchcore.ipynb` | Section 3.3 : PatchCore (plus proche patch sain dans une banque de mémoire réduite par coreset). GPU conseillé. |
| `notebooks/05_stfpm.ipynb` | Section 3.3 : STFPM (un élève apprend à imiter un professeur pré-entraîné ; l'écart signale les anomalies). GPU conseillé. |
| `notebooks/06_anomalib.ipynb` | Section 3.3 : vérification des trois méthodes avec anomalib (mêmes données et réglages, code d'anomalib), comparaison avec nos implémentations. GPU conseillé. |
| `notebooks/07_evaluation.ipynb` | Section 3.4 : AUROC image (avec intervalle de confiance), AUROC pixel et score PRO (algorithme du script de MVTec), par catégorie et par type de défaut ; choix et justification du seuil (validation seule, ou coût). Relit les prédictions versionnées : CPU, environ 10 minutes, sans le dataset. |
| `notebooks/08_analyse.ipynb` | Section 3.5 : cartes de chaleur des quatre méthodes superposées aux images, analyse qualitative des faux positifs et des faux négatifs de PatchCore au seuil A, difficulté des catégories (textures et objets). Relit les prédictions versionnées et les images : CPU, quelques minutes. |
| `notebooks/09_ablations.ipynb` | Section 3.5 : ablations de PatchCore sur les 15 catégories (couche du backbone, taille du coreset, résolution). GPU nécessaire : 2 h 45 environ sur un T4. Les résultats sont sauvegardés après chaque catégorie ; relancé après une coupure, le notebook reprend où il s'était arrêté. |
| `results/` | Petits tableaux de résultats versionnés (scores d'alignement, AUROC par méthode, `evaluation.csv`, `types_defauts.csv`, `seuils.csv`, `ablations.csv`, `ablations_types.csv`), relus par les notebooks suivants. |
| `JOURNAL.md` | Démarche, résultats et interprétations, section par section. |
| `docs/figures/` | Figures citées dans le journal et le rapport. |

**Prédictions pour l'évaluation.** Chaque notebook de méthode enregistre, pour chaque catégorie, un fichier `predictions/<méthode>/<catégorie>.npz` : scores et cartes d'anomalie du test, labels, masques, types de défauts, et scores de la validation (pour choisir un seuil sans regarder le test). On les relit avec `mvtec.load_predictions(méthode, catégorie)`. Les prédictions des quatre méthodes et les poids des élèves de STFPM sont versionnés dans `outputs/` (environ 760 Mo) : voir [`outputs/predictions/README.md`](outputs/predictions/README.md).

**Découpage des données.** Une image saine du train sur cinq est gardée pour la validation. La validation sert à régler les méthodes ; le test ne sert qu'à la mesure finale.

## Lancer sur Kaggle

1. Importer le notebook (*File → Import Notebook*).
2. *Settings → Internet* : activé. Le notebook clone ce dépôt pour importer `mvtec.py`, puis récupère le dataset.
3. *Run All*. Les figures sont écrites dans `/kaggle/working/figures`.

Sur Google Colab, la démarche est la même (*Exécution → Tout exécuter*, avec un GPU pour les notebooks qui en demandent) : `mvtec.download()` y trouve le dataset en cache. Les notebooks 08 et 09 ont été exécutés ainsi (GPU T4 pour le 09).

Les données sont récupérées par `mvtec.download()`, depuis une copie de MVTec AD publiée sur Kaggle (`ipythonx/mvtec-ad`), qui reprend les dossiers, le readme et la licence de la version de MVTec. Sur Kaggle, le dataset est rattaché au notebook sans copie ; ailleurs, il est téléchargé une fois (environ 5 Go) puis gardé en cache.

## Lancer en local

```bash
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
```

Ouvrir ensuite les notebooks depuis le dossier `notebooks/`. Le premier lancement télécharge le dataset. Les résultats sont écrits dans `outputs/`.

## Données et citation

MVTec AD est distribué sous licence CC BY-NC-SA 4.0 (usage non commercial). Il n'est pas inclus dans ce dépôt. Les figures de `docs/figures/` et les sorties des notebooks montrent des images de MVTec AD, et les fichiers de `outputs/predictions/` contiennent ses masques : ils restent sous cette même licence.

> P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, C. Steger. *The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.* International Journal of Computer Vision, 129(4):1038–1059, 2021. DOI [10.1007/s11263-020-01400-4](https://doi.org/10.1007/s11263-020-01400-4).
>
> P. Bergmann, M. Fauser, D. Sattlegger, C. Steger. *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.* IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2019.
