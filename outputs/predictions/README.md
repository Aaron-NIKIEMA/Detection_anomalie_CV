# Prédictions des quatre méthodes (sections 3.2 et 3.3)

Un fichier par méthode et par catégorie : `<méthode>/<catégorie>.npz`, pour `autoencodeur`, `padim`, `patchcore` et `stfpm`. Ils sont écrits par `mvtec.save_predictions` lors des exécutions sur Kaggle décrites dans `JOURNAL.md`. Ils permettent de calculer les métriques et les seuils de la section 3.4 sans relancer les méthodes.

| Clé | Forme | Contenu |
|---|---|---|
| `scores` | (N,) | score d'anomalie de chaque image de test (plus grand = plus anormal) |
| `maps` | (N, 256, 256) | carte d'anomalie de chaque image de test (float16) |
| `labels` | (N,) | 0 = saine, 1 = défectueuse |
| `masks` | (N, 256, 256) | vérité terrain au pixel (True sur le défaut) |
| `defects` | (N,) | type de défaut (`good` si saine) |
| `paths` | (N,) | chemin de l'image dans le dataset, par exemple `bottle/test/good/000.png` |
| `val_scores` | (M,) | scores des images de validation, toutes saines : pour choisir un seuil sans regarder le test |

## Relire

```python
import mvtec
pred = mvtec.load_predictions("patchcore", "bottle")   # en local, lit outputs/predictions/
```

Sur Kaggle, `output_dir()` pointe vers `/kaggle/working`. Pour lire les fichiers du dépôt cloné par le notebook, passer son dossier `outputs` :

```python
pred = mvtec.load_predictions("patchcore", "bottle", folder=f"{REPO_DIR}/outputs")
```

Les poids des élèves de STFPM sont dans `outputs/modeles/stfpm_<catégorie>.pt` (`state_dict` d'un ResNet-18 de torchvision, voir le notebook 05).

Les prédictions des versions d'anomalib (notebook 06) ne sont pas versionnées : elles ne servent qu'à la vérification, et `results/anomalib.csv` les résume.

## Licence

Les masques sont tirés de MVTec AD. Ces fichiers restent donc sous la licence du dataset, CC BY-NC-SA 4.0 (usage non commercial, même licence en cas de partage), avec la citation donnée dans le `README.md` du dépôt.
