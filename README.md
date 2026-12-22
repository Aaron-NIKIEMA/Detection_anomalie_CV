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
| `notebooks/10_few_shot.ipynb` | Section 3.6 : few-shot, PatchCore (avec et sans augmentations) et PaDiM appris sur 1, 5, 10 ou 50 images saines, trois tirages chacun. GPU : 30 minutes environ sur un T4. |
| `notebooks/11_robustesse.ipynb` | Section 3.6 : robustesse de PatchCore, PaDiM et STFPM au bruit, à l'éclairage et à un léger décalage de pose ; tenue du seuil A et seuil recalibré. GPU : 55 minutes environ sur un T4. |
| `notebooks/12_deploiement.ipynb` | Section 3.6 : export ONNX de PatchCore, quantification INT8, précision sur les 15 catégories, temps d'inférence sur CPU et GPU, faisabilité sur un appareil embarqué. Mode `"complet"` (GPU, 1 h environ sur un T4) ou `"temps"` (n'importe quel ordinateur, sans télécharger le dataset). |
| `notebooks/13_loco.ipynb` | Section 3.6 : anomalies logiques sur MVTec LOCO AD (5 catégories) ; PatchCore, PaDiM, STFPM, un descripteur global et leur combinaison ; AUROC séparées pour les anomalies logiques et structurelles, sPRO. GPU : 45 minutes environ sur un T4, téléchargement compris. |
| `demo/app.py` | Démo (Gradio) : une image → score d'anomalie, décision au seuil de la catégorie et carte d'anomalie. En plus : perturbations du notebook 11, recalibration du seuil sur quelques pièces saines, nouvelle pièce apprise sur quelques images (few-shot). CPU, sans le dataset. |
| `demo/inspection.py` | Cœur de la démo : PatchCore (ResNet-18, coreset de 1 %) exécuté par ONNX Runtime, sans PyTorch ; perturbations et banques few-shot. |
| `demo/preparer.py` | Prépare la démo : export ONNX, banque et seuil A de chaque catégorie, mesures de contrôle et images d'exemple. Demande le dataset (environ 15 minutes sur le CPU de Colab). |
| `demo/modele/`, `demo/exemples/` | Ce que la démo charge : `config.json` (seuils, mesures, scores), les 15 banques (`banques/*.npz`, réels de 16 bits) et des images de test de MVTec AD en 256 x 256. Les deux modèles ONNX ne sont pas versionnés : la démo les refait au premier lancement. |
| `results/` | Petits tableaux de résultats versionnés (scores d'alignement, AUROC par méthode, `evaluation.csv`, `types_defauts.csv`, `seuils.csv`, `ablations.csv`, `ablations_types.csv`), relus par les notebooks suivants, et ceux de la section 3.6 (`few_shot.csv`, `robustesse.csv`, `deploiement_precision.csv`, `deploiement_temps.csv` pour le CPU et le GPU de Colab, `deploiement_temps_pc.csv` pour un ordinateur portable, `deploiement_tailles.csv`, `loco.csv`, `loco_scores.csv`). |
| `JOURNAL.md` | Démarche, résultats et interprétations, section par section. |
| `rapport/` | Rapport au format article (9 pages) : `rapport.pdf` et sa source `rapport.tex`. Ses figures sont dans `rapport/figures/` (capture de la démo, recadrages) et `docs/figures/`. Pour le recompiler : `pdflatex rapport.tex` deux fois, depuis `rapport/`. |
| `docs/figures/` | Figures citées dans le journal et le rapport. |

**Prédictions pour l'évaluation.** Chaque notebook de méthode enregistre, pour chaque catégorie, un fichier `predictions/<méthode>/<catégorie>.npz` : scores et cartes d'anomalie du test, labels, masques, types de défauts, et scores de la validation (pour choisir un seuil sans regarder le test). On les relit avec `mvtec.load_predictions(méthode, catégorie)`. Les prédictions des quatre méthodes et les poids des élèves de STFPM sont versionnés dans `outputs/` (environ 760 Mo) : voir [`outputs/predictions/README.md`](outputs/predictions/README.md).

**Découpage des données.** Une image saine du train sur cinq est gardée pour la validation. La validation sert à régler les méthodes ; le test ne sert qu'à la mesure finale.

## Lancer sur Kaggle

1. Importer le notebook (*File → Import Notebook*).
2. *Settings → Internet* : activé. Le notebook clone ce dépôt pour importer `mvtec.py`, puis récupère le dataset.
3. *Run All*. Les figures sont écrites dans `/kaggle/working/figures`.

Sur Google Colab, la démarche est la même (*Exécution → Tout exécuter*, avec un GPU pour les notebooks qui en demandent) : `mvtec.download()` y trouve le dataset en cache. Les notebooks 08 à 13 ont été exécutés ainsi (GPU T4 pour les notebooks 09 à 13). Les temps mesurés sur un ordinateur portable (`results/deploiement_temps_pc.csv`) viennent du notebook 12 en mode `"temps"`.

Les données sont récupérées par `mvtec.download()`, depuis une copie de MVTec AD publiée sur Kaggle (`ipythonx/mvtec-ad`), qui reprend les dossiers, le readme et la licence de la version de MVTec. Sur Kaggle, le dataset est rattaché au notebook sans copie ; ailleurs, il est téléchargé une fois (environ 5 Go) puis gardé en cache.

## Lancer en local

```bash
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
```

Ouvrir ensuite les notebooks depuis le dossier `notebooks/`. Le premier lancement télécharge le dataset. Les résultats sont écrits dans `outputs/`. Pour mesurer le temps d'inférence d'une machine sans télécharger le dataset, lancer le notebook 12 avec `MODE = "temps"`.

## Démo

Après l'installation ci-dessus (`gradio` est dans `requirements.txt`), depuis la racine du dépôt :

```bash
python demo/app.py
```

puis ouvrir http://127.0.0.1:7860. Pas besoin du dataset ni de GPU : les banques, les seuils et les images d'exemple sont dans `demo/`. Au premier lancement, la démo exporte les deux modèles ONNX avec PyTorch (poids du ResNet-18 téléchargés par torchvision, 45 Mo), puis n'utilise plus qu'ONNX Runtime.

- `python demo/app.py --verifier` : sans interface, recalcule le score des images d'exemple et le compare à celui de la préparation.
- `python demo/app.py --partager` : lien public temporaire créé par Gradio (pour une démonstration à distance).
- `python demo/preparer.py` : refait les banques, les seuils et les exemples à partir de MVTec AD (téléchargé par `mvtec.download()`, ou `--data <dossier>`). Les fichiers versionnés ont été faits ainsi sur le CPU de Colab, en 19 min.

## Données et citation

MVTec AD est distribué sous licence CC BY-NC-SA 4.0 (usage non commercial). Il n'est pas inclus dans ce dépôt. Les figures de `docs/figures/` et les sorties des notebooks montrent des images de MVTec AD, et les fichiers de `outputs/predictions/` contiennent ses masques : ils restent sous cette même licence. Il en va de même pour les images de `demo/exemples/` (images de MVTec AD réduites en 256 x 256) et les banques de `demo/modele/banques/` (caractéristiques extraites de ses images).

> P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, C. Steger. *The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.* International Journal of Computer Vision, 129(4):1038–1059, 2021. DOI [10.1007/s11263-020-01400-4](https://doi.org/10.1007/s11263-020-01400-4).
>
> P. Bergmann, M. Fauser, D. Sattlegger, C. Steger. *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.* IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2019.

Le notebook 13 télécharge MVTec LOCO AD depuis le site de MVTec (5,7 Go). LOCO est distribué sous la même licence CC BY-NC-SA 4.0 et n'est pas inclus dans ce dépôt ; les figures `docs/figures/loco_*` montrent ses images.

> P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, C. Steger. *Beyond Dents and Scratches: Logical Constraints in Unsupervised Anomaly Detection and Localization.* International Journal of Computer Vision, 130(4):947–969, 2022. DOI [10.1007/s11263-022-01578-9](https://doi.org/10.1007/s11263-022-01578-9).
