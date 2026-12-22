# Journal du projet : démarche, résultats et interprétations

Ce fichier garde la trace de ce que nous faisons, des résultats obtenus et de leur interprétation, section par section de l'énoncé. Il sert de base au rapport et à la soutenance.

Notre partie couvre les sections 3.1 (exploration et préparation), 3.2 (autoencodeur) et 3.3 (PaDiM, PatchCore, STFPM). Les sections 3.4 à 3.6 (évaluation, analyse, extensions) sont faites par le binôme.

Les figures citées sont dans [`docs/figures/`](docs/figures/). Les notebooks les régénèrent dans `outputs/figures/` (en local) ou `/kaggle/working/figures/` (sur Kaggle).

---

## Décisions générales

| Sujet | Décision | Raison |
|---|---|---|
| Organisation du code | Un notebook par étape (01 exploration, 02 autoencodeur, 03 PaDiM, 04 PatchCore, 05 STFPM, 06 vérification avec anomalib) et un seul fichier commun, `mvtec.py`. | Code simple et lisible ; ce qui doit être identique partout (données, découpage, augmentations) n'est écrit qu'une fois. |
| Exécution | Kaggle (GPU) pour les entraînements, PC local (CPU) pour les tests, la démo et la mesure du temps d'inférence. | Le PC n'a pas de GPU. |
| Données | MVTec AD, récupéré par `mvtec.download()` depuis une copie publiée sur Kaggle (`ipythonx/mvtec-ad`), qui reprend les dossiers, le readme et la licence de la version de MVTec. | Sur Kaggle, le dataset est rattaché au notebook sans téléchargement ; ailleurs, il est téléchargé une fois (environ 5 Go) puis gardé en cache. |
| Découpage | `train` : 4 images saines sur 5 du dossier train. `val` : la 5e, toujours la même (indices 0, 5, 10…). `test` : tout le dossier test. | Le test ne sert jamais à régler quoi que ce soit (règle « fuite de données » de l'énoncé). La validation sert à régler les méthodes et le seuil. |
| Prétraitement | Passage en couleur, redimensionnement en 256 x 256, valeurs entre 0 et 1. Pas de recadrage. | Voir 3.1 : un recadrage central couperait 18 % des défauts. |
| Augmentations | Choisies catégorie par catégorie (`mvtec.AUGMENTATIONS`), seulement pour les méthodes qui entraînent un réseau. | Voir 3.1 : un miroir ou une rotation peut fabriquer un faux défaut. |

---

## 3.1 Exploration et préparation (notebook `01_exploration.ipynb`)

### Ce que nous avons fait

1. Compté les images et les types de défauts par catégorie.
2. Regardé les formats d'image (taille, couleur).
3. Affiché une image saine par catégorie, puis un exemple de chaque type de défaut avec son masque.
4. Mesuré la surface de chaque défaut.
5. Comparé objets et textures avec l'image moyenne des images saines et un score d'alignement.
6. Choisi les augmentations permises pour chaque catégorie et montré deux augmentations dangereuses.
7. Écrit et testé le chargement des données (`mvtec.MVTecDataset`, compatible avec un `DataLoader` PyTorch).

### Résultats

**Le dataset.** On retrouve les 5 354 images et les 73 types de défauts annoncés par MVTec.

| catégorie | type | train | val | test sain | test défaut | types de défauts | alignement | surface médiane d'un défaut |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bottle | objet | 167 | 42 | 20 | 63 | 3 | 0,86 | 5,72 % |
| cable | objet | 179 | 45 | 58 | 92 | 8 | 0,24 | 3,68 % |
| capsule | objet | 175 | 44 | 23 | 109 | 5 | 0,87 | 0,43 % |
| carpet | texture | 224 | 56 | 28 | 89 | 5 | 0,02 | 1,48 % |
| grid | texture | 211 | 53 | 21 | 57 | 5 | 0,02 | 0,60 % |
| hazelnut | objet | 312 | 79 | 40 | 70 | 4 | 0,16 | 1,62 % |
| leather | texture | 196 | 49 | 32 | 92 | 5 | 0,02 | 0,46 % |
| metal_nut | objet | 176 | 44 | 22 | 93 | 4 | 0,27 | 3,67 % |
| pill | objet | 213 | 54 | 26 | 141 | 7 | 0,93 | 1,03 % |
| screw | objet | 256 | 64 | 41 | 119 | 5 | 0,05 | 0,29 % |
| tile | texture | 184 | 46 | 33 | 84 | 5 | 0,02 | 7,93 % |
| toothbrush | objet | 48 | 12 | 12 | 30 | 1 | 0,85 | 1,08 % |
| transistor | objet | 170 | 43 | 60 | 40 | 4 | 0,39 | 2,03 % |
| wood | texture | 197 | 50 | 19 | 60 | 5 | 0,02 | 2,90 % |
| zipper | objet | 192 | 48 | 32 | 119 | 7 | 0,57 | 2,35 % |
| **total** | | **2 900** | **729** | **467** | **1 258** | **73** | | |

**Formats.** Toutes les images sont carrées, de 700 x 700 (metal_nut) à 1024 x 1024. grid, screw et zipper sont en niveaux de gris.

**Recadrage.** Un recadrage central (224 x 224 pixels gardés sur 256 x 256, comme dans les articles de PaDiM et PatchCore) couperait en partie 227 défauts sur 1 258 (18 %), surtout pour tile, zipper, metal_nut, wood et grid. Un défaut de grid sortirait entièrement de l'image.

**Taille des défauts** ([figure](docs/figures/taille_defauts.png)). 40 % des défauts couvrent moins de 1 % de l'image, et 17 défauts moins de 0,1 %. Les défauts les plus petits sont ceux de screw (1 % au plus), capsule, leather et grid. À l'inverse, trois types de défauts ont des masques de 38 à 49 % de l'image : `metal_nut/flip` (23 images), `pill/pill_type` (9) et `transistor/misplaced` (10).

**Alignement** ([images moyennes](docs/figures/images_moyennes.jpg), [scores](docs/figures/alignement.png)). Le score d'alignement est l'énergie des contours de l'image moyenne (60 images saines par catégorie, en 128 x 128), divisée par l'énergie moyenne des contours des images. Il vaut 1 si toutes les images sont identiques, et environ 1 / N pour N images sans aucune structure commune.

### Interprétations

**Un cadre « one-class », et un test peu réaliste.** L'entraînement ne contient que des images saines. Le test contient presque trois fois plus d'images défectueuses que saines (1 258 contre 467) ; seul transistor fait exception. En usine, c'est l'inverse : les défauts sont rares. L'AUROC ne dépend pas de cette proportion, mais la précision en dépend. Il faudra en tenir compte pour choisir le seuil (section 3.4).

**Deux familles de défauts** ([exemples par catégorie](docs/figures/)).
- *Défauts d'aspect* (rayure, trou, fissure, tache, contamination…) : une petite zone ne ressemble à rien de ce qu'on voit sur les pièces saines. Les méthodes par patchs sont faites pour eux.
- *Défauts d'agencement* : chaque morceau de l'image a l'air normal, c'est leur disposition qui est fausse. Exemples vérifiés sur les images :
  - `cable_swap` : un fil est remplacé par un fil d'une autre couleur, si bien que deux fils ont la même couleur ;
  - `misplaced` : le transistor est décalé, tourné (y compris de 90° ou de 180°) ou absent ;
  - `flip` : l'écrou est retourné ;
  - `pill_type` : une pilule d'un autre type, avec des mouchetures différentes.

  On s'attend à ce que ces défauts soient plus difficiles pour des méthodes qui regardent des patchs isolés. C'est aussi le sujet de MVTec LOCO AD (extension 3.6).

**Taille des défauts et métriques.**
- L'AUROC pixel compte chaque pixel : les grands défauts y pèsent beaucoup plus que les petits. Le score PRO donne le même poids à chaque zone défectueuse, quelle que soit sa taille. C'est pourquoi l'énoncé demande les deux.
- Les défauts d'agencement ont des masques qui couvrent tout l'objet. Pour bien les localiser, une méthode doit marquer l'objet entier, alors que chaque patch, pris seul, a l'air normal.
- Un défaut de 0,1 % d'une image de 1024 x 1024 fait environ 1 000 pixels. En 256 x 256, il n'en reste qu'une soixantaine (un carré de 8 x 8), soit une seule case d'une carte de caractéristiques de 32 x 32. La résolution d'entrée compte donc pour les petits défauts (ablation 3.5).

**Objets et textures : une gradation plutôt que trois groupes.**

| score | catégories | ce que montre l'image moyenne |
|---|---|---|
| 0,85 à 0,93 | pill, capsule, bottle, toothbrush | Nette : les textes « FF » et « 500 » restent lisibles. La pose est fixe. |
| 0,24 à 0,57 | zipper, transistor, cable | Structure générale nette, détails flous : petits décalages (le boîtier du transistor) ou détails fins qui changent d'une pièce à l'autre (brins de cuivre, dents de la fermeture). |
| 0,16 à 0,27 | metal_nut, hazelnut | Objet centré mais tourné au hasard : seules les parties rondes (le trou de l'écrou) restent nettes. |
| 0,05 | screw | Orientation libre et position variable : presque aussi flou qu'une texture. |
| 0,02 | carpet, grid, leather, tile, wood | Aucune structure commune à une position donnée : exactement le plancher de 1 / 60 ≈ 0,017. |

*Limite du score :* il compte tous les contours, y compris les détails fins. Le câble a un score assez bas alors que ses trois fils sont toujours à peu près au même endroit. C'est un indicateur de superposition, pas une mesure directe de la pose.

*Conséquences attendues pour la section 3.3 :*
- **PaDiM** apprend une loi gaussienne par position de l'image. Son hypothèse tient pour les objets à pose fixe, et aussi pour les textures, où toutes les positions se ressemblent. Il devrait souffrir davantage sur screw, metal_nut et hazelnut.
- **PatchCore** compare chaque patch à une banque de patchs sains, quelle que soit leur position. Il devrait mieux supporter les objets tournés.

**Augmentations** ([figure](docs/figures/augmentations_dangereuses.jpg)). Règle : une transformation n'est permise que si l'image obtenue montre encore une pièce saine. Dans le doute, on n'augmente pas.

| catégories | augmentations | raison |
|---|---|---|
| carpet, grid, leather, tile | miroirs, rotations de 90° | Motif répétitif, sans haut ni bas. |
| wood | miroirs | Les veines du bois sont verticales : une rotation les mettrait à l'horizontale. |
| bottle, hazelnut | miroirs, rotations de 90° | Bouteille ronde vue de dessus ; noisettes déjà photographiées dans tous les sens. |
| metal_nut | rotations de 90° | Déjà photographié dans toutes les orientations. Mais l'écrou n'a pas de symétrie miroir (ses pattes tournent dans un sens) : le miroir d'un écrou sain a la silhouette d'un écrou retourné, c'est-à-dire du défaut `flip`. |
| screw | rotations de 90° | Déjà tournée au hasard, mais un miroir inverse le sens du filetage. |
| cable | aucune | Les couleurs sont toujours dans le même ordre (vert-jaune en haut, bleu à gauche, marron à droite). Le miroir donne un ordre qui n'existe sur aucun câble sain. Si le modèle apprend que le bleu et le marron peuvent être à gauche comme à droite, un câble à deux fils de la même couleur (`cable_swap`) risque de lui paraître normal. |
| capsule, pill | aucune | Texte imprimé (« 500 », « FF ») : un miroir l'inverse. |
| transistor | aucune | Une rotation ressemble au défaut `misplaced`. |
| toothbrush, zipper | aucune | Pose fixe, pas de raison de prendre un risque. |

Seuls l'autoencodeur (3.2) et l'élève de STFPM entraînent un réseau et utilisent donc ces augmentations. PaDiM et PatchCore n'entraînent rien.

### Hypothèses à vérifier dans la suite

1. PaDiM est moins bon que PatchCore sur screw, metal_nut et hazelnut. *(Vrai pour screw (0,837 contre 0,968 en image) et hazelnut (0,928 contre 1,000). Pour metal_nut, les deux sont presque parfaits (0,994 et 0,999). Voir PatchCore.)*
2. Les défauts d'agencement (`cable_swap`, `misplaced`, `flip`, `pill_type`) sont mal détectés ou mal localisés par les méthodes par patchs. *(Vrai pour STFPM sur `cable_swap` et `misplaced` (0,73 et 0,84 en image) ; faux pour PatchCore (0,98 et 1,00). `flip` et `pill_type` sont bien détectés par les trois méthodes. Voir la section 3.3.)*
3. Les catégories à petits défauts (screw, capsule, leather, grid) profitent d'une résolution d'entrée plus grande. *(Non testé dans nos sections : c'est une ablation de la section 3.5.)*

---

## 3.2 Autoencodeur convolutionnel (notebook `02_autoencodeur.ipynb`)

### Principe

Un autoencodeur compresse l'image dans un petit code (le goulot) puis la reconstruit. Entraîné à reconstruire les seules images saines, il ne devrait pas savoir reconstruire un défaut jamais vu. L'erreur de reconstruction par pixel sert donc de carte d'anomalie, et son maximum de score d'image.

Deux échecs sont attendus, et l'énoncé demande de les documenter :

1. **Flou général.** Avec l'erreur quadratique, le réseau répond par la moyenne des possibilités quand il ne peut pas prédire un détail : la reconstruction est floue. Les détails fins des images saines (bords, reflets, fibres) ressortent alors dans la carte d'erreur, ce qui produit des fausses alarmes.
2. **Reconstruction trop fidèle.** Les convolutions apprennent des motifs locaux généraux. Si le goulot laisse passer assez d'information, ou si le défaut ressemble à un motif connu, le réseau reconstruit le défaut, qui devient invisible dans la carte d'erreur.

Les deux échecs tirent en sens contraire : un goulot étroit augmente le flou, un goulot large laisse passer les défauts.

### Protocole

| Élément | Choix |
|---|---|
| Architecture | Encodeur : 5 convolutions de pas 2 (256 → 8 pixels de côté, 32 à 256 canaux), puis une convolution 1 x 1 vers le goulot. Décodeur symétrique en convolutions transposées, sortie sigmoïde. 3,5 millions de paramètres. |
| Goulot | 8 x 8 x 64 = 4 096 valeurs, soit 2 % de l'image. |
| Entraînement | Un modèle par catégorie, 100 époques, Adam (pas 10⁻³), lots de 16, erreur quadratique moyenne, augmentations permises de `mvtec.AUGMENTATIONS`. Graine fixée. |
| Carte d'anomalie | Erreur quadratique par pixel, moyennée sur les 3 couleurs, lissée par un filtre gaussien (σ = 4 pixels). |
| Score d'image | Maximum de la carte. |
| Contrôle | Erreur de validation suivie à chaque époque (sur-apprentissage). Paramètres fixés à l'avance, sans regarder le test. |
| Sorties | `predictions/autoencodeur/<catégorie>.npz` (format décrit dans `mvtec.save_predictions`), `resultats_autoencodeur.csv`. |

Les échecs sont mesurés par deux analyses :

- **Flou** : on compare les scores des images saines et défectueuses du test. On regarde aussi les images saines qui ont le plus haut score.
- **Reconstruction trop fidèle** : on calcule un *contraste* par image défectueuse, égal à l'erreur moyenne dans le masque divisée par l'erreur moyenne hors du masque. Un contraste proche de 1 signifie que le défaut est invisible.

On fait aussi varier la taille du goulot (4, 64 et 512 canaux) sur bottle et carpet.

### Résultats

Exécution sur Kaggle (GPU T4) : environ 2 minutes par catégorie, 38 minutes pour tout le notebook.

| catégorie | type | AUROC image | AUROC pixel | contraste médian des défauts | saines du test au-dessus du max. de validation |
|---|---|---:|---:|---:|---:|
| bottle | objet | 0,867 | 0,830 | 6,5 | 0 % |
| cable | objet | **0,535** | 0,774 | 1,6 | 2 % |
| capsule | objet | 0,678 | 0,959 | 9,4 | 0 % |
| carpet | texture | 0,829 | 0,926 | 1,9 | 0 % |
| grid | texture | 0,980 | 0,961 | 3,9 | 0 % |
| hazelnut | objet | 0,980 | 0,983 | 24,7 | 0 % |
| leather | texture | 0,885 | 0,949 | 4,9 | **38 %** |
| metal_nut | objet | 0,685 | 0,790 | 4,8 | 0 % |
| pill | objet | 0,757 | 0,940 | 8,6 | 0 % |
| screw | objet | 0,756 | 0,967 | 8,6 | 0 % |
| tile | texture | 0,741 | **0,585** | 1,4 | 0 % |
| toothbrush | objet | **0,997** | 0,959 | 11,8 | 0 % |
| transistor | objet | 0,661 | 0,760 | 3,9 | 5 % |
| wood | texture | 0,978 | 0,858 | 3,4 | 0 % |
| zipper | objet | 0,816 | 0,874 | 4,2 | 3 % |
| **moyenne** | | **0,810** | **0,874** | | |

Moyennes par type : objets 0,773 (image) et 0,884 (pixel) ; textures 0,883 et 0,856.

Taille du goulot :

| catégorie | goulot | valeurs du code | erreur d'entraînement | AUROC image | AUROC pixel |
|---|---:|---:|---:|---:|---:|
| bottle | 4 | 256 | 0,0008 | 0,891 | 0,847 |
| bottle | 64 | 4 096 | 0,0007 | 0,867 | 0,830 |
| bottle | 512 | 32 768 | 0,0006 | 0,889 | 0,834 |
| carpet | 4 | 256 | 0,0066 | 0,785 | 0,935 |
| carpet | 64 | 4 096 | 0,0040 | 0,829 | 0,926 |
| carpet | 512 | 32 768 | 0,0046 | 0,850 | 0,933 |

Figures : [AUROC](docs/figures/ae_auroc.png), [courbes d'apprentissage](docs/figures/ae_apprentissage.png), [scores sain / défaut](docs/figures/ae_scores_sain_defaut.png), [contraste](docs/figures/ae_contraste.png), [goulot sur carpet](docs/figures/ae_goulot_carpet.jpg) et [sur bottle](docs/figures/ae_goulot_bottle.jpg), fausses alarmes ([bottle](docs/figures/ae_flou_bottle.jpg), [carpet](docs/figures/ae_flou_carpet.jpg), [screw](docs/figures/ae_flou_screw.jpg)), défauts les moins visibles ([bottle](docs/figures/ae_fidele_bottle.jpg), [carpet](docs/figures/ae_fidele_carpet.jpg), [screw](docs/figures/ae_fidele_screw.jpg)).

### Interprétations

**Une baseline très inégale.** La moyenne (0,81 en image) cache des catégories au niveau du hasard (cable, 0,53) et d'autres presque parfaites (toothbrush, 0,997). Les catégories faciles ont un fond uniforme et un objet bien reproduit (hazelnut, toothbrush) ; les difficiles ont des détails fins qui changent d'une pièce à l'autre (les brins de cuivre de cable).

**Échec n° 1, le flou, et ses conséquences.**
- Les reconstructions sont floues. L'erreur de reconstruction est 10 à 25 fois plus forte sur les textures à détails fins (carpet, grid, tile) que sur les objets lisses (pill, capsule).
- Sur les pièces saines, les fausses alarmes viennent de ce que le réseau ne sait pas reproduire :
  - le tissage irrégulier de carpet ;
  - un reflet brillant sur le bord de bottle ;
  - les coins de l'image pour screw (le maximum est hors de la vis) ;
  - l'extrémité des brins de cuivre de cable, image saine comprise.
- Conséquence : **capsule, screw et pill localisent bien leurs défauts** (AUROC pixel de 0,94 à 0,97, contraste médian de 8,6 à 9,4), mais **les détectent mal** (AUROC image de 0,68 à 0,76). Le score d'une image est le maximum de sa carte. Les petits défauts produisent un maximum comparable à celui que le flou produit sur une image saine.

**Échec n° 2, la reconstruction trop fidèle.**
- Elle ne touche qu'une minorité de défauts : 12 % ont un contraste inférieur à 1,5, et 6 % inférieur à 1.
- Elle est concentrée sur quelques types : `tile/glue_strip` (contraste 0,67), `cable/cut_outer_insulation` (0,83), `cable/missing_cable` (0,84), `zipper/fabric_interior` (0,88) et `tile/gray_stroke` (0,93).
- On observe deux mécanismes :
  - **le défaut est reproduit** : la tache sombre de carpet avec un goulot de 64 ou 512 ; le trou noir de `missing_cable`, qui ne produit aucune erreur ;
  - **le défaut diffère peu en intensité** du fond : les contaminations sombres sur le fond sombre de bottle.
- Plus un défaut est grand, moins il ressort (corrélation de Spearman de −0,37 entre contraste et surface). Cela explique la mauvaise localisation de tile, dont les défauts sont grands (AUROC pixel 0,585).

**Le goulot règle le compromis, mais ne résout rien.** Visuellement, l'effet attendu est là. Un goulot de 4 donne un tissage générique sans la tache, et la tache ressort nettement. Avec 64 et 512, la tache est en partie reconstruite. Pourtant, les AUROC varient peu (±0,03 pour bottle, de 0,78 à 0,85 en image pour carpet). La limite vient de l'erreur calculée **sur les pixels** : elle ne distingue pas un détail imprévisible d'une pièce saine d'un vrai défaut. Ces AUROC sont mesurées sur le test, mais seulement pour décrire l'effet du goulot ; le goulot du modèle principal était fixé avant.

**Apprentissage.** Les courbes d'entraînement et de validation restent proches, mais l'entraînement n'est pas tout à fait convergé à 100 époques. Les catégories sans augmentation montrent un écart plus net entre les deux erreurs : cable (× 2), transistor (× 1,5), pill (× 1,35). C'est le signe probable d'un léger apprentissage par cœur.

**Un changement de distribution dans MVTec (leather).** Les images saines du test de leather sont plus claires et plus contrastées que celles du train et de la validation (luminosité moyenne 0,335 contre 0,291). Le modèle les juge donc plus anormales : leur score médian est 2,2 fois celui de la validation. Avec un seuil fixé au maximum des scores de validation, 38 % des cuirs sains du test seraient rejetés, contre 5 % au plus ailleurs. C'est à prendre en compte pour le choix du seuil (section 3.4), et c'est un exemple concret de la remarque « distance au réel » de l'énoncé. *(Le notebook 06 montre que leather n'est pas un cas isolé : la luminosité seule sépare la validation des images saines du test avec une AUROC de 0,97 pour leather, et de plus de 0,9 pour screw, carpet et hazelnut.)*

### Ce que cela annonce pour la section 3.3

1. Comparer des **caractéristiques** de réseaux pré-entraînés plutôt que des pixels devrait réduire les fausses alarmes dues aux détails imprévisibles (tissage, reflets, brins de cuivre).
2. cable, transistor et metal_nut restent des catégories à surveiller : leurs défauts d'agencement ne sont pas des anomalies de pixels.
3. Pour leather, le décalage de luminosité entre le train et le test touchera aussi les autres méthodes : à vérifier. *(Démenti pour les trois méthodes de la section 3.3 : aucune image saine du test de leather ne dépasse le maximum de la validation avec PaDiM, PatchCore ou STFPM.)*

---

## 3.3 Méthodes sur caractéristiques pré-entraînées (notebooks 03 à 06)

### PaDiM (notebook `03_padim.ipynb`)

**Principe.**
- Chaque position de l'image est décrite par le vecteur de caractéristiques d'un réseau pré-entraîné sur ImageNet, à plusieurs échelles. On concatène `layer1`, `layer2` et `layer3` d'un Wide-ResNet-50, en agrandissant les cartes profondes à la taille de `layer1`.
- Pour chaque position, on estime sur les images saines une loi gaussienne : moyenne et covariance des vecteurs.
- Le score d'un patch est sa distance de Mahalanobis à la loi de sa position. Elle tient compte de la variabilité normale : un écart compte peu dans une direction où les patchs sains varient beaucoup, et beaucoup dans une direction où ils ne varient jamais.
- Aucun réseau n'est entraîné.

**Protocole** (réglages de l'article, fixés à l'avance) :

| Élément | Choix |
|---|---|
| Réseau | Wide-ResNet-50-2 pré-entraîné sur ImageNet (torchvision), non réentraîné. |
| Caractéristiques | `layer1` (64 x 64), `layer2` et `layer3` agrandies à 64 x 64 (plus proche voisin), concaténées : 1 792 canaux, dont 550 tirés au hasard (graine fixée). |
| Loi par position | Moyenne et covariance sur les images de `train`, plus 0,01 x l'identité, puis inversion. 4 096 positions, chacune avec une covariance de 550 x 550 (5 Go en float32). |
| Carte d'anomalie | Distance de Mahalanobis à chaque position, agrandie en 256 x 256 (bilinéaire), puis lissée (σ = 4). |
| Score d'image | Maximum de la carte. |
| Sorties | `predictions/padim/<catégorie>.npz`, `resultats_padim.csv`. |

**Écart à l'article.** L'article redimensionne en 256 puis recadre en 224 ; nous gardons l'image entière en 256 (voir la section 3.1).

**Ce qu'on vérifie.**
- Le gain par rapport à l'autoencodeur.
- L'hypothèse de la section 3.1 : une loi *par position* devrait coûter cher aux objets mal alignés (screw, metal_nut, hazelnut). On trace l'AUROC en fonction du score d'alignement, et une carte de variabilité (trace de la covariance) par position.
- Le décalage de luminosité de leather : se retrouve-t-il ?

### Résultats

Exécution sur Kaggle (GPU), environ 15 minutes au total, de 37 s (toothbrush) à 80 s (hazelnut) par catégorie. Tableau : [`results/padim.csv`](results/padim.csv).

| Catégorie | Alignement (3.1) | AUROC image AE | AUROC image PaDiM | AUROC pixel AE | AUROC pixel PaDiM | Saines > max val (PaDiM) |
|---|---:|---:|---:|---:|---:|---:|
| bottle | 0,86 | 0,867 | **1,000** | 0,830 | **0,985** | 0 % |
| cable | 0,24 | 0,535 | **0,921** | 0,774 | **0,971** | 2 % |
| capsule | 0,87 | 0,678 | **0,934** | 0,959 | **0,983** | 0 % |
| carpet | 0,02 | 0,829 | **0,993** | 0,926 | **0,989** | 0 % |
| grid | 0,02 | **0,980** | 0,962 | 0,961 | **0,971** | 5 % |
| hazelnut | 0,16 | **0,980** | 0,928 | 0,983 | **0,984** | 12,5 % |
| leather | 0,02 | 0,885 | **0,999** | 0,949 | **0,992** | 0 % |
| metal_nut | 0,27 | 0,685 | **0,994** | 0,790 | **0,970** | 0 % |
| pill | 0,93 | 0,757 | **0,911** | 0,940 | **0,952** | 4 % |
| screw | 0,05 | 0,756 | **0,837** | 0,967 | **0,985** | 2 % |
| tile | 0,02 | 0,741 | **0,986** | 0,585 | **0,937** | 0 % |
| toothbrush | 0,85 | **0,997** | 0,900 | 0,959 | **0,989** | 25 % |
| transistor | 0,39 | 0,661 | **0,972** | 0,760 | **0,974** | 0 % |
| wood | 0,02 | 0,978 | **0,996** | 0,858 | **0,941** | 0 % |
| zipper | 0,57 | 0,816 | **0,838** | 0,874 | **0,975** | 6 % |
| **moyenne** |  | 0,810 | **0,945** | 0,874 | **0,973** |  |

Les moyennes rapportées par l'article pour ce réglage sont 0,953 en image et 0,975 en pixel. Nous en sommes proches, malgré l'écart de protocole (image entière en 256 au lieu d'un recadrage en 224).

AUROC image par type de défaut (chaque type contre toutes les images saines), pour les catégories les plus faibles :
- **screw** : `thread_side` 0,70, `thread_top` 0,82, `scratch_head` 0,84 ;
- **zipper** : `split_teeth` 0,77, `fabric_interior`, `rough` et `broken_teeth` de 0,79 à 0,80 ;
- **pill** : `crack` 0,82, `faulty_imprint` 0,88 ;
- **cable** : `cable_swap` 0,80 ;
- **capsule** : `faulty_imprint` 0,88.

Figures : [comparaison avec l'autoencodeur](docs/figures/padim_vs_autoencodeur.png), [AUROC selon l'alignement](docs/figures/padim_alignement.png), [cartes de variabilité](docs/figures/padim_variabilite.jpg), [fausses alarmes](docs/figures/padim_fausses_alarmes.jpg), cartes d'anomalie ([bottle](docs/figures/padim_cartes_bottle.jpg), [carpet](docs/figures/padim_cartes_carpet.jpg), [screw](docs/figures/padim_cartes_screw.jpg), [metal_nut](docs/figures/padim_cartes_metal_nut.jpg)).

### Interprétations

**Un saut net par rapport à l'autoencodeur.**
- La moyenne gagne 0,135 en AUROC image et 0,099 en pixel, sans entraîner aucun réseau.
- Les plus gros gains sont sur les catégories où l'autoencodeur échouait : cable (0,535 → 0,921), metal_nut (0,685 → 0,994), transistor (0,661 → 0,972), capsule (0,678 → 0,934), et tile en pixel (0,585 → 0,937).
- Les caractéristiques pré-entraînées ne réagissent pas à ce qui trompait l'autoencodeur : reflets, brins de cuivre, tissage. Le point n° 1 de « Ce que cela annonce » (section 3.2) est confirmé.
- En pixel, PaDiM fait mieux sur toutes les catégories. En image, il recule sur trois : toothbrush (0,997 → 0,900), hazelnut (0,980 → 0,928) et grid (0,980 → 0,962, non analysé).

**Le décalage de leather ne touche pas PaDiM.** Le point n° 3 de la section 3.2 est démenti.
- Aucune image saine du test ne dépasse le maximum de la validation (38 % avec l'autoencodeur).
- Les scores sont comparables : 66 ± 19 en validation, 69 ± 17 pour les images saines du test.
- Le changement de luminosité, qui gênait une erreur calculée sur les pixels, ne change presque pas les caractéristiques d'ImageNet.

**L'hypothèse d'alignement (section 3.1) ne se vérifie qu'en partie.**
- screw, la catégorie la moins alignée, a bien la plus basse AUROC image (0,837).
- Mais metal_nut (alignement 0,27) atteint 0,994, et des objets très bien alignés restent sous 0,94 : toothbrush, pill, capsule.
- Sur les 10 objets, la corrélation de rang entre alignement et AUROC est de 0,21 en image (p = 0,56, non significative) et de −0,09 en pixel.
- Les cartes de variabilité (trace de la covariance) montrent le mécanisme. Pour metal_nut, centré mais tourné, la variabilité forme un anneau : à une distance donnée du centre, une position voit tantôt une dent, tantôt le vide entre deux dents. Pour screw, qui se déplace et tourne, elle couvre une large zone diffuse. Le manque d'alignement **élargit** la loi de chaque position, mais ne la rend pas inutile.
- Un défaut qui ne ressemble à aucun état normal de la pièce reste loin de la loi : dent tordue, écrou retourné, toute la famille de metal_nut. Un défaut qui ressemble à une partie saine pouvant se trouver à la même position est noyé : un filet abîmé (`thread_side`, 0,70).
- Le score d'alignement de la 3.1 mesure seulement si les pièces se superposent. Il ne prédit donc pas bien la difficulté pour PaDiM.

**Les fausses alarmes viennent de vraies particules sur des images étiquetées saines.**
- Pour toothbrush, hazelnut, zipper et screw, l'image saine au score le plus haut a toujours son maximum sur une particule étrangère :
  - une fibre sur le fond noir (toothbrush 005) ;
  - des points lumineux en haut du fond (hazelnut 002) ;
  - une peluche blanche (zipper 021) ;
  - une tache sombre au bord (screw 003).
- Le fond est très uniforme à l'entraînement, donc sa covariance est petite : la moindre particule y donne une grande distance.
- **toothbrush** : les 3 images saines au-dessus du maximum de la validation (005, 006 et 007) portent la même fibre, légèrement déplacée. Sans elles, l'AUROC image passe de 0,900 à **1,000**. Avec seulement 12 images saines dans le test, 3 fausses alarmes pèsent lourd.
- **hazelnut** : on a compté les images qui ont un point lumineux (luminosité > 0,2) dans la bande du haut (lignes 0 à 11, colonnes 110 à 209, en 256 x 256). C'est le cas de 12 des 40 images saines du test, contre 5 des 312 images d'entraînement. Le score moyen de ces images saines est de 126, contre 94 sans les points ; le maximum de la validation est de 138. Ces points apparaissent aussi sur 9 des 70 images défectueuses.
- L'autoencodeur n'y réagissait pas assez pour perdre des points. Ce n'est pas une erreur de PaDiM au sens strict : la particule est bien inhabituelle. Mais MVTec ne la compte pas comme un défaut. Il faudra en tenir compte pour le seuil (section 3.4).
- **Prédiction à vérifier** : toute méthode qui modélise finement le fond devrait signaler ces mêmes particules, PatchCore compris.

**Le bruit des cartes de screw.**
- Les défauts sont trouvés, mais la carte a d'autres points chauds : sur la tête de la vis, et dans le fond, image saine comprise.
- Sur les vis saines posées à l'horizontale, la carte est chaude au bout du filetage. C'est une zone occupée par la vis dans seulement 19 % des images d'entraînement (zone 30 x 30 testée à part). Ce n'est qu'un indice : la même zone est occupée dans 32 % des images saines du test.
- Ce bruit explique que screw localise bien (AUROC pixel 0,985) mais détecte moins bien (AUROC image 0,837). On retrouve le même décalage qu'avec l'autoencodeur, en moins marqué.

**Note technique.** Sur Kaggle, l'inversion des 4 096 covariances 550 x 550 par paquets sur GPU (`torch.linalg.inv`) a provoqué une erreur CUDA (« illegal memory access »). L'inversion a été déplacée sur le CPU, et l'exécution est passée, avec `CUDA_LAUNCH_BLOCKING=1` et un seul GPU. La cause exacte n'est pas établie : la seconde erreur, au premier transfert vers le GPU, venait d'une session déjà corrompue.

### Ce que cela annonce pour PatchCore

1. PatchCore compare chaque patch à une banque de patchs sains **sans tenir compte de leur position**. Il devrait mieux faire sur screw, et peut-être sur zipper. *(Confirmé : screw +0,13, zipper +0,145.)*
2. Il ne stocke pas de covariance par position : pas de matrice de 5 Go à inverser.
3. Les particules sur fond uniforme devraient rester des fausses alarmes. *(Vrai pour toothbrush et zipper, faux pour hazelnut : voir PatchCore.)*

Les tableaux de résultats versionnés (scores d'alignement, AUROC de chaque méthode) sont dans [`results/`](results/).


### PatchCore (notebook `04_patchcore.ipynb`)

**Principe.**
- Comme PaDiM, chaque patch est décrit par un réseau pré-entraîné, mais **sans loi par position**.
- Tous les patchs de toutes les images saines vont dans une seule **banque de mémoire**.
- Le score d'un patch de test est sa distance euclidienne au **plus proche patch sain**, quelle que soit la position d'où vient ce patch.
- Pour que la recherche reste rapide, on ne garde que 10 % de la banque, choisis par **k-centres glouton** (le coreset). À chaque étape, on ajoute le patch le plus éloigné de ceux déjà gardés. On couvre ainsi toute la diversité des patchs sains, y compris les patchs rares.

**Protocole** (réglages de l'article et d'anomalib, fixés à l'avance) :

| Élément | Choix |
|---|---|
| Réseau | Wide-ResNet-50-2 pré-entraîné sur ImageNet, non réentraîné. |
| Caractéristiques | `layer2` (32 x 32) et `layer3` ; chaque carte est moyennée sur un voisinage 3 x 3, puis `layer3` est agrandie (bilinéaire) à 32 x 32 et les deux sont concaténées : 1 536 dimensions, 1 024 patchs par image. |
| Banque | Tous les patchs des images de `train`, de 49 000 (toothbrush) à 319 000 (hazelnut). |
| Coreset | 10 % de la banque, par k-centres glouton sur une projection aléatoire en 128 dimensions (graine fixée). |
| Carte d'anomalie | Distance au plus proche voisin dans le coreset, agrandie en 256 x 256 (bilinéaire), puis lissée (σ = 4). |
| Score d'image | Maximum de la carte. |
| Sorties | `predictions/patchcore/<catégorie>.npz`, `resultats_patchcore.csv`. |

**Écarts à l'article.**
- Image entière en 256, sans recadrage en 224.
- L'article repondère le score de l'image selon la densité de la banque autour du patch le plus anormal. Nous gardons le maximum de la carte, comme pour les autres méthodes.

**Ce qu'on vérifie.**
- Le gain par rapport à PaDiM, en particulier sur les objets mal alignés : on trace le gain en fonction du score d'alignement.
- La couverture de la banque, coreset contre tirage au hasard. On la mesure sur les seules images d'entraînement de screw.
- La prédiction de la section PaDiM : les particules sur les images saines restent-elles des fausses alarmes ?

### Résultats

Exécution sur Kaggle (GPU), environ 17 minutes au total, de 17 s (toothbrush) à 106 s (hazelnut) par catégorie. Banques de 49 152 à 319 488 patchs, coresets de 4 915 à 31 948. Tableau : [`results/patchcore.csv`](results/patchcore.csv).

| Catégorie | Image AE | Image PaDiM | Image PatchCore | Pixel AE | Pixel PaDiM | Pixel PatchCore | Saines > max val (PatchCore) |
|---|---:|---:|---:|---:|---:|---:|---:|
| bottle | 0,867 | **1,000** | **1,000** | 0,830 | 0,985 | **0,987** | 0 % |
| cable | 0,535 | 0,921 | **0,996** | 0,774 | 0,971 | **0,986** | 0 % |
| capsule | 0,678 | 0,934 | **0,986** | 0,959 | 0,983 | **0,989** | 4,3 % |
| carpet | 0,829 | **0,993** | 0,984 | 0,926 | **0,989** | **0,989** | 14,3 % |
| grid | 0,980 | 0,962 | **0,988** | 0,961 | 0,971 | **0,977** | 9,5 % |
| hazelnut | 0,980 | 0,928 | **1,000** | 0,983 | 0,984 | **0,988** | 0 % |
| leather | 0,885 | 0,999 | **1,000** | 0,949 | **0,992** | **0,992** | 0 % |
| metal_nut | 0,685 | 0,994 | **0,999** | 0,790 | 0,970 | **0,988** | 4,5 % |
| pill | 0,757 | 0,911 | **0,954** | 0,940 | 0,952 | **0,983** | 0 % |
| screw | 0,756 | 0,837 | **0,968** | 0,967 | 0,985 | **0,991** | 0 % |
| tile | 0,741 | 0,986 | **1,000** | 0,585 | 0,937 | **0,960** | 3 % |
| toothbrush | **0,997** | 0,900 | 0,908 | 0,959 | **0,989** | **0,989** | 25 % |
| transistor | 0,661 | 0,972 | **0,999** | 0,760 | **0,974** | 0,973 | 1,7 % |
| wood | 0,978 | **0,996** | 0,988 | 0,858 | **0,941** | 0,937 | 10,5 % |
| zipper | 0,816 | 0,838 | **0,983** | 0,874 | 0,975 | **0,982** | 6,2 % |
| **moyenne** | 0,810 | 0,945 | **0,984** | 0,874 | 0,973 | **0,981** | |

En gras, la meilleure des trois méthodes. L'article rapporte environ 0,99 en image et 0,98 en pixel pour ce réglage (coreset de 10 %), avec un recadrage en 224 et un score d'image repondéré.

AUROC image par type de défaut (PaDiM → PatchCore) :
- **screw** : `thread_side` 0,70 → 0,92, `thread_top` 0,82 → 0,99, `scratch_head` 0,84 → 0,98 ;
- **zipper** : `split_teeth` 0,77 → 0,99, `rough` 0,79 → 0,99, `broken_teeth` 0,80 → 0,98 ;
- **pill** : `faulty_imprint` 0,88 → 1,00, `crack` 0,82 → 0,87 (le plus difficile restant) ;
- **capsule** : `faulty_imprint` 0,88 → 0,98 ;
- **carpet** et **wood**, les deux reculs : `metal_contamination` de carpet 1,00 → 0,96, `hole` et `scratch` de wood 1,00 et 0,99 → 0,98 et 0,97.

Couverture de la banque de screw par 10 % des patchs (images d'entraînement seulement) :

| | coreset | hasard |
|---|---:|---:|
| distance moyenne au patch gardé le plus proche | 6,64 | 6,34 |
| 99e centile | **9,22** | 11,79 |
| maximum | **10,41** | 16,00 |

Figures : [comparaison des trois méthodes](docs/figures/patchcore_comparaison.png), [gain sur PaDiM selon l'alignement](docs/figures/patchcore_gain_alignement.png), [couverture coreset / hasard](docs/figures/patchcore_couverture.png), [fausses alarmes](docs/figures/patchcore_fausses_alarmes.jpg), cartes d'anomalie ([bottle](docs/figures/patchcore_cartes_bottle.jpg), [carpet](docs/figures/patchcore_cartes_carpet.jpg), [screw](docs/figures/patchcore_cartes_screw.jpg), [metal_nut](docs/figures/patchcore_cartes_metal_nut.jpg)).

### Interprétations

**La meilleure des trois méthodes.**
- PatchCore gagne 0,039 sur PaDiM en AUROC image moyenne et 0,008 en pixel.
- Il atteint 1,000 en image sur bottle, hazelnut, leather et tile.
- Il fait un peu moins bien que PaDiM sur carpet et wood (−0,009 en image chacune).

**L'absence de position paie surtout en détection.**
- Les plus gros gains en image vont à zipper (+0,145), screw (+0,13), cable (+0,075) et hazelnut (+0,07). Sur screw et zipper, tous les types de défauts progressent.
- La tendance attendue est là, sans être nette : sur les 10 objets, la corrélation de rang entre alignement et gain vaut −0,42 (p = 0,23). Les objets très bien alignés gagnent peu (bottle 0, toothbrush +0,01). metal_nut gagne peu, mais PaDiM y était déjà à 0,994.
- zipper (alignement 0,57) gagne le plus. Hypothèse, non vérifiée : ses dents se répètent avec un léger décalage vertical d'une image à l'autre. Une loi par position mélange alors dents et intervalles, alors que PatchCore trouve toujours une dent saine quelque part.
- En pixel, les gains sont faibles (au plus +0,03, pour pill) : PaDiM localisait déjà bien. La loi par position coûtait donc surtout en score d'image.
- Sur les cartes de screw, la tête de la vis n'est plus chaude pour `manipulated_front`, contrairement à PaDiM. Le bruit dans le fond reste, mais les défauts le dépassent.

**Le coreset couvre les patchs rares.**
- Un tirage au hasard de 10 % a une distance moyenne un peu meilleure : il garde surtout le fond, très fréquent.
- Mais il laisse des patchs sains jusqu'à une distance de 16 de tout patch gardé, contre 10,4 au plus avec le coreset (99e centile : 11,8 contre 9,2).
- Ces patchs sains mais rares deviendraient des fausses alarmes.

**Les particules : la prédiction de la section PaDiM n'est vraie qu'en partie.**
- **Confirmée pour toothbrush et zipper.**
  - toothbrush : les trois images saines au-dessus du maximum de la validation sont encore 005, 006 et 007, avec la même fibre. Sans elles, l'AUROC image passe de 0,908 à **1,000**.
  - zipper : les images 021 et 022, avec la même peluche, restent au-dessus.
- **Démentie pour hazelnut**, qui passe à 1,000 sans aucune fausse alarme. Les 12 images saines avec des points lumineux ont un score moyen de 16,1, contre 15,8 pour les autres (maximum de la validation : 19,1).
- **Vérification.** On a extrait les patchs de l'image saine `002` sur CPU, avec le même réseau. Le patch du point est à une distance de 12,9 du plus proche patch des 5 images d'entraînement qui ont des points (177, 183, 284, 286 et 292). Il est à 15,0 du plus proche patch de 20 images d'entraînement sans points.
- **Explication.** PatchCore trouve ce voisin où qu'il soit dans l'image, alors que dans PaDiM ces 5 images se noyaient dans la gaussienne de chaque position.
- **Règle qui en ressort.** Une particule reste une fausse alarme quand rien de semblable n'existe dans le train (fibre orange, peluche blanche). Elle ne l'est plus quand le train en contient quelques exemples. Les images saines au plus haut score de hazelnut (013, une tache sur la coque) et de screw (004, une fibre fine à côté de la vis) montrent encore de petites particules, mais sous le maximum de la validation.

**Un point d'attention pour le seuil : des scores très resserrés.**
- Sur les textures, beaucoup d'images saines du test dépassent le maximum de la validation : carpet 14,3 %, wood 10,5 %, grid 9,5 %. Avec PaDiM, carpet et wood étaient à 0 %.
- On a vérifié deux effets :
  1. **L'écart-type des scores de validation est petit.** Il vaut 6 à 11 % de leur médiane avec PatchCore, contre 12 à 55 % avec PaDiM, sur carpet, wood, grid, leather, zipper et bottle. Un même décalage relatif pèse donc beaucoup plus. Pour wood, les images saines du test ont une médiane supérieure de 7 % à celle de la validation avec les deux méthodes, mais cela fait 0,86 écart-type avec PatchCore contre 0,28 avec PaDiM.
  2. **Pour carpet, le décalage lui-même est plus fort** : +12 % avec PatchCore, contre +3 % avec PaDiM, soit 2 écarts-types.
- La cause n'est pas établie. Les images saines au plus haut score ne montrent rien de visible : des maxima sur des irrégularités du tissage. La luminosité et le contraste moyens sont ceux du train (carpet 0,371 contre 0,358, contraste 0,083 pour les deux). *(Corrigé avec le notebook 06 : cet écart de luminosité, petit, est systématique. Il sépare la validation des images saines du test avec une AUROC de 0,94.)* Les images de validation ne sont pas plus proches du train que celles du test : distance en pixels à l'image d'entraînement la plus proche 0,051 contre 0,052.
- Un seuil fixé au maximum de la validation rejetterait donc jusqu'à 14 % des images saines de carpet. **C'est le point principal à transmettre pour la section 3.4.** *(Approfondi avec STFPM : c'est un écart général entre la série du train et celle du test, voir « Le décalage de carpet ».)*


### STFPM (notebook `05_stfpm.ipynb`)

**Principe.**
- Un **professeur**, un ResNet-18 pré-entraîné sur ImageNet et figé, décrit chaque patch à trois échelles (`layer1`, `layer2`, `layer3`).
- Un **élève** de même architecture, initialisé au hasard, apprend sur les images saines à reproduire ces caractéristiques, position par position.
- La perte est l'écart ½‖t̂ − ŝ‖² entre vecteurs normalisés, moyenné sur les positions et sommé sur les couches.
- Sur un défaut, que l'élève n'a jamais appris à imiter, l'écart grandit. Les cartes des trois couches, agrandies à la taille de l'image, sont **multipliées** : un pixel n'est très anormal que s'il l'est aux trois échelles.
- C'est la seule des trois méthodes de la section 3.3 qui entraîne un réseau.

**Écart au plan initial.** STFPM devait passer par anomalib. Nous l'avons codé nous-mêmes, comme PaDiM et PatchCore, pour qu'il utilise exactement notre découpage, nos augmentations et notre format de prédictions. anomalib sert de vérification dans le notebook 06.

**Protocole** (réglages de l'article, fixés à l'avance) :

| Élément | Choix |
|---|---|
| Professeur | ResNet-18 pré-entraîné sur ImageNet (torchvision), figé ; `layer1` (64 x 64), `layer2` (32 x 32), `layer3` (16 x 16). |
| Élève | Même architecture, poids aléatoires (graine fixée). |
| Entraînement | SGD, taux 0,4, momentum 0,9, *weight decay* 10⁻⁴, 100 époques, lots de 32, sur `train` avec les augmentations sûres de la catégorie. Pas d'arrêt anticipé : on garde la 100e époque. La perte sur `val` est seulement suivie. |
| Carte d'anomalie | Produit des cartes ½‖t̂ − ŝ‖² des trois couches, agrandies en 256 x 256 (bilinéaire), puis lissage (σ = 4). |
| Score d'image | Maximum de la carte. |
| Sorties | `predictions/stfpm/<catégorie>.npz`, `resultats_stfpm.csv`, poids des élèves dans `modeles/stfpm_<catégorie>.pt` (pour les extensions, dont l'export ONNX). |

**Écarts au code officiel de l'article** (`main.py` du dépôt gdwang08/STFPM, lu le 2026-12-18) :
- **Choix de l'époque.** Le code officiel ne choisit pas l'époque sur le test. Il garde l'époque où la carte d'anomalie moyenne est la plus basse sur sa validation (20 % des images saines du train). C'est une règle sans fuite, que nous n'avons pas reprise : nous gardons la 100e époque. *(Nos premières versions affirmaient à tort que l'article choisissait l'époque sur le test.)*
- **Facteur ½.** Notre perte garde le ½ de la formule de l'article ; le code officiel ne l'a pas. Ses gradients sont donc deux fois plus grands, pour le même taux d'apprentissage.
- **Carte.** Le code officiel calcule la carte en 64 x 64, puis l'agrandit, sans lissage dans `main.py`. Nous la calculons en 256 x 256, avec un lissage (σ = 4), comme pour les autres méthodes.
- Comme nous : image entière en 256 sans recadrage, `layer1` à `layer3`, produit des couches, SGD (0,4, momentum 0,9, *weight decay* 10⁻⁴), 100 époques, lots de 32.

**Ce qu'on vérifie.**
- La convergence et l'écart entre la perte de validation et celle d'entraînement.
- La place de STFPM parmi les quatre méthodes.
- Le rôle de chaque couche, et l'intérêt de leur produit.
- Les fausses alarmes dues aux particules.

### Résultats

Exécution sur Kaggle (GPU), environ 35 minutes au total, de 38 s (toothbrush) à 227 s (hazelnut) par catégorie. Tableau : [`results/stfpm.csv`](results/stfpm.csv).

| Catégorie | Image PaDiM | Image PatchCore | Image STFPM | Pixel PaDiM | Pixel PatchCore | Pixel STFPM | Saines > max val (STFPM) |
|---|---:|---:|---:|---:|---:|---:|---:|
| bottle | **1,000** | **1,000** | 0,997 | 0,985 | **0,987** | 0,986 | 5 % |
| cable | 0,921 | **0,996** | 0,929 | 0,971 | **0,986** | 0,958 | 5,2 % |
| capsule | 0,934 | **0,986** | 0,683 | 0,983 | **0,989** | 0,943 | 0 % |
| carpet | **0,993** | 0,984 | 0,929 | 0,989 | 0,989 | **0,991** | 17,9 % |
| grid | 0,962 | **0,988** | 0,957 | 0,971 | 0,977 | **0,985** | 9,5 % |
| hazelnut | 0,928 | **1,000** | 0,978 | 0,984 | **0,988** | 0,983 | 0 % |
| leather | 0,999 | **1,000** | 0,987 | **0,992** | **0,992** | **0,992** | 0 % |
| metal_nut | 0,994 | **0,999** | 0,989 | 0,970 | **0,988** | 0,965 | 9,1 % |
| pill | 0,911 | 0,954 | **0,958** | 0,952 | **0,983** | 0,978 | 0 % |
| screw | 0,837 | **0,968** | 0,638 | 0,985 | **0,991** | 0,970 | 0 % |
| tile | 0,986 | **1,000** | 0,986 | 0,937 | 0,960 | **0,968** | 0 % |
| toothbrush | 0,900 | **0,908** | 0,858 | **0,989** | **0,989** | 0,988 | 41,7 % |
| transistor | 0,972 | **0,999** | 0,921 | **0,974** | 0,973 | 0,816 | 0 % |
| wood | **0,996** | 0,988 | **0,996** | 0,941 | 0,937 | **0,957** | 0 % |
| zipper | 0,838 | **0,983** | 0,880 | 0,975 | 0,982 | **0,983** | 0 % |
| **moyenne** | 0,945 | **0,984** | 0,912 | 0,973 | **0,981** | 0,964 | |

En gras, la meilleure des trois méthodes sur caractéristiques (l'autoencodeur fait moins bien partout, sauf toothbrush en image). L'article rapporte environ 0,955 en image et 0,970 en pixel.

Pertes finales : le rapport entre la perte de validation et celle d'entraînement va de 0,94 (grid) à 1,38 (capsule), avec une médiane de 1,04.

AUROC image par type de défaut (PatchCore → STFPM), pour les cas les plus faibles :
- **screw** : `manipulated_front` 0,96 → 0,44, `thread_side` 0,92 → 0,53, `thread_top` 0,99 → 0,64 ;
- **capsule** : `scratch` 0,97 → 0,44, `faulty_imprint` 0,98 → 0,62, `poke` 0,99 → 0,71 ;
- **agencement** : `cable_swap` 0,98 → 0,73, `misplaced` de transistor 1,00 → 0,84. `flip` (metal_nut) et `pill_type` (pill) restent à 1,00.

Chaque couche seule contre leur produit. Les 4 premières lignes viennent du notebook ; les 3 dernières ont été calculées à part, sur CPU, avec les élèves enregistrés, et les cartes produit ainsi recalculées sont identiques à celles de Kaggle à 0,05 % près.

| Catégorie | Image layer1 | Image layer2 | Image layer3 | Image produit | Pixel layer3 | Pixel produit |
|---|---:|---:|---:|---:|---:|---:|
| bottle | 0,956 | 0,996 | 0,991 | **0,997** | 0,975 | **0,986** |
| carpet | 0,771 | 0,940 | **0,943** | 0,929 | 0,987 | **0,991** |
| metal_nut | 0,832 | 0,960 | 0,988 | **0,989** | 0,952 | **0,965** |
| screw | 0,386 | 0,641 | **0,678** | 0,638 | 0,937 | **0,970** |
| cable | 0,508 | 0,876 | **0,974** | 0,929 | **0,971** | 0,958 |
| transistor | 0,523 | 0,890 | **0,970** | 0,921 | **0,883** | 0,814 |
| capsule | 0,572 | **0,754** | 0,639 | 0,683 | 0,905 | **0,943** |

Figures : [comparaison des quatre méthodes](docs/figures/stfpm_comparaison.png), [courbes d'apprentissage](docs/figures/stfpm_apprentissage.png), [cartes par couche](docs/figures/stfpm_couches.jpg), [fausses alarmes](docs/figures/stfpm_fausses_alarmes.jpg), cartes d'anomalie ([bottle](docs/figures/stfpm_cartes_bottle.jpg), [carpet](docs/figures/stfpm_cartes_carpet.jpg), [screw](docs/figures/stfpm_cartes_screw.jpg), [metal_nut](docs/figures/stfpm_cartes_metal_nut.jpg)).

### Interprétations

**L'élève apprend bien, mais la perte ne dit rien de la détection.**
- La perte de validation suit celle d'entraînement : l'élève imite le professeur sur des patchs sains qu'il n'a jamais vus. Elle baisse encore lentement à 100 époques, avec des pics isolés dus au taux d'apprentissage élevé.
- Une perte basse ne promet pas une bonne détection : metal_nut (perte de validation 0,173) atteint 0,989, capsule (0,159) seulement 0,683. La perte mesure l'imitation sur des patchs sains ; la détection dépend de l'échec de l'imitation sur les défauts, que rien ne mesure sans images défectueuses. La validation, sans défauts, permet de choisir l'époque où l'élève imite le mieux (c'est la règle du code officiel), mais pas celle où il détecte le mieux.

**3e des quatre méthodes, mais la meilleure localisation sur les textures.**
- AUROC image 0,912 et pixel 0,964 : derrière PatchCore et PaDiM, devant l'autoencodeur.
- Sur les 5 textures, l'AUROC pixel moyenne vaut 0,979, contre 0,971 pour PatchCore et 0,966 pour PaDiM. Le produit des couches éteint le tissage, chaud à une seule échelle : le fond est froid.

**Échec 1 : l'élève imite trop bien les petits défauts (screw, capsule).**
- screw (0,638) passe sous l'autoencodeur, capsule (0,683) est à son niveau, alors que leur AUROC pixel reste haute (0,970 et 0,943).
- Vérification : le maximum de la carte dans le défaut (masque élargi de 8 pixels) ne dépasse le score médian des images saines que pour 43 % des défauts de screw et 39 % de ceux de capsule, contre 98 % avec PatchCore. Le défaut est un peu plus chaud que son voisinage, d'où l'AUROC pixel, mais moins chaud que le point le plus chaud d'une image saine. Le réseau convolutif de l'élève généralise à ces petits motifs, alors que PatchCore n'a dans sa banque aucun patch qui leur ressemble.
- Sur capsule, ce point le plus chaud est souvent une poussière sur le fond (voir les particules). Les défauts les moins bien notés sont des rayures sur la moitié rouge, où la carte reste presque froide.
- Sur screw, il dépend de l'orientation de la vis. On a estimé la direction de la tête de chaque vis (axe principal des pixels sombres, la tête étant le bout le plus large). Les 11 images saines tête en haut (entre 45° et 135°) ont un rang moyen de 11,8 sur 41 avec STFPM, contre 24,5 avec PaDiM et 22,5 avec PatchCore ; leur maximum est sur la tête. Le train contient toutes les orientations à peu près autant (31 à 53 images par tranche de 45°). La cause n'est pas établie ; l'entraînement sans rotation de 90° est une piste à tester.

**Échec 2 : le produit des couches efface les défauts d'absence et d'agencement.**
- `layer3` seule fait mieux que le produit en image sur 4 des 7 catégories mesurées (de 0,014 à 0,049) ; le produit ne la bat, de peu, que sur bottle et metal_nut. En pixel, en revanche, le produit est la meilleure carte sur 5 des 7.
- Le produit est un « ET ». Sur transistor, l'AUROC pixel de `cut_lead` vaut 0,54 avec `layer1`, 0,49 avec `layer2`, 0,85 avec `layer3` et 0,66 avec le produit. Là où le fil manque, on ne voit que du fond, normal de près ; seule `layer3`, qui voit un large contexte, remarque l'absence.
- Cela confirme l'hypothèse 2 de la section 3.1 pour STFPM : `cable_swap` 0,73 et `misplaced` 0,84 en image, alors que PatchCore les détecte (0,98 et 1,00).
- Ces chiffres par couche viennent du test : ils décrivent la méthode mais ne permettent pas de choisir les couches. C'est une piste d'ablation pour la section 3.5.

**Les particules.**
- toothbrush : la même fibre (005, 006 et 007) donne encore les trois images saines les plus hautes, au-dessus du maximum de la validation. Deux autres images le dépassent aussi (009 et 011). Sans 005 à 007, l'AUROC image ne passerait qu'à 0,911.
- zipper : 021 et 022, avec la même peluche, restent les deux images saines les plus hautes (0,0207 et 0,0187). Elles ne passent sous le maximum de la validation que grâce à une seule image de validation à 0,0246 ; la deuxième n'est qu'à 0,0081.
- hazelnut et screw : plus de particule parmi les plus hauts scores. 003, la tache de screw qui gênait PaDiM, a même le score sain le plus bas.
- capsule : les quatre images saines les plus hautes (006, 021, 013 et 014) ont leur maximum sur une poussière du fond. PaDiM et PatchCore classent aussi 006 parmi leurs deux images saines les plus hautes, mais leurs défauts ont des scores plus hauts. Avec STFPM, la poussière de 006 (0,023) est trois fois plus chaude que les rayures les moins bien notées (0,0074).
- La fibre de toothbrush et la peluche de zipper sont donc des fausses alarmes communes aux trois méthodes.

**Pour le seuil (section 3.4).**
- Les scores de STFPM sont très étalés, car le produit de trois cartes amplifie les écarts. Sur tile, deux images de validation ont un score environ 38 fois plus haut que la médiane.
- carpet confirme le décalage vu avec PatchCore. Les images saines du test ont une médiane 1,9 fois plus haute que la validation (1,5 écart-type), et 17,9 % dépassent le maximum de la validation. Deux des cinq dépassent aussi avec PatchCore (014 et 022).

**Le décalage de carpet : un écart général entre deux séries d'images (vérifié à part).** On a recalculé sur CPU, avec l'élève enregistré, les cartes de 56 images du train, des 56 images de validation et des 28 images saines du test. Le maximum de validation recalculé est celui de Kaggle à 10⁻⁹ près.

| Mesure (médiane) | train | val | test sain | test / val | p (val contre test, Mann-Whitney) |
|---|---:|---:|---:|---:|---:|
| `layer1`, moyenne de la carte | 0,0269 | 0,0270 | 0,0287 | ×1,07 | 7·10⁻⁸ |
| `layer2`, moyenne de la carte | 0,0764 | 0,0760 | 0,0813 | ×1,07 | 6·10⁻⁸ |
| `layer3`, moyenne de la carte | 0,0384 | 0,0377 | 0,0415 | ×1,10 | 5·10⁻⁶ |
| `layer1` / `layer2` / `layer3`, maximum de la carte | | | | ×1,16 / ×1,13 / ×1,34 | |
| score (maximum du produit lissé) | 0,00055 | 0,00054 | 0,00102 | ×1,90 | 9·10⁻⁷ |

- **La validation se comporte comme le train** sur toutes les mesures : l'élève n'a pas sur-appris, il généralise aux images saines non vues *de la même série*.
- **Les images saines du test s'écartent partout et aux trois échelles**, même en moyenne sur toute l'image (+7 à 10 %). Quelques particules ou défauts cachés feraient monter le maximum, presque pas la moyenne : c'est donc un écart général entre les deux séries.
- **Le ×1,9 est une amplification.** Le score prend le point le plus extrême et multiplie trois couches : 1,16 × 1,13 × 1,34 ≈ 1,8. PatchCore ne monte que de 12 %, mais cela fait 2 écarts-types, autant que STFPM (1,5).
- **Hypothèse la plus probable, non prouvée** : les images saines du test ont été prises dans d'autres conditions, ou sur un autre morceau de tapis, que le train, dont la validation est tirée. Les mesures simples sur les pixels ne diffèrent pas : la netteté (variance du laplacien, 30,1 pour les deux), la part des hautes fréquences (0,470 contre 0,472) et le contraste (0,113 pour les deux). L'écart est donc subtil (teinte, éclairage, tissage), visible pour des caractéristiques pré-entraînées mais pas pour ces statistiques. *(Complété avec le notebook 06 : la luminosité, elle, diffère. Les images saines du test sont plus claires, 0,371 contre 0,356 pour la validation, et la luminosité seule les sépare de la validation avec une AUROC de 0,94. C'est la différence de conditions de prise de vue la plus probable.)* Piste faible : la fréquence dominante du tissage est 4 % plus haute au test (0,171 contre 0,164), ce qui pourrait indiquer un léger changement d'échelle, mais l'écart est à la limite du bruit.
- **PaDiM y échappe presque** (0,2 écart-type). Sa gaussienne par position, avec une covariance, est large et absorbe un petit décalage. PatchCore (distance au patch sain le plus proche) et STFPM (écart d'imitation) réagissent dès qu'un patch est un peu différent de tout ce qui a été vu.

**Pourquoi c'est un problème.**
1. **Le seuil fixé sur la validation devient faux.** Elle prévoit 0 % de fausses alarmes, alors qu'au test 18 % des tapis sains dépassent son maximum : environ un tapis sain sur six serait rejeté. L'hypothèse de base du protocole, « les images saines de validation ressemblent aux images saines à venir », est fausse ici.
2. **L'AUROC en souffre aussi**, sans aucun seuil : les tapis sains remontent vers les défauts. C'est une des raisons de l'AUROC image de STFPM sur carpet (0,929, contre 0,993 pour PaDiM).
3. **C'est la limite de fond de la détection non supervisée.** Ces méthodes détectent « différent de l'apprentissage », pas « défectueux » : un changement d'éclairage, de caméra ou de lot de matière donne le même signal qu'un défaut. C'est ce que l'extension « robustesse » (3.6) doit mesurer.

**À transmettre pour la section 3.4.**
- Rapporter, à côté du seuil choisi sur la validation, le taux de fausses alarmes mesuré sur les images saines du test, pour montrer l'écart entre la prévision et la réalité.
- Ne pas régler le seuil sur ces images : ce serait une fuite de données.
- En pratique, on recalibrerait le seuil avec quelques images saines prises dans les nouvelles conditions, par exemple au début de chaque série de production.

**Bilan.**
- STFPM localise bien (textures) et produit un petit modèle (2,8 millions de paramètres, sans banque ni covariance), utile pour l'export ONNX et l'inférence sur CPU.
- Il détecte mal les petits défauts d'objets et les défauts d'absence.
- PatchCore reste la méthode de référence de la section 3.3.


### Vérification avec anomalib (notebook `06_anomalib.ipynb`)

**But.** Un bug discret (masque décalé, normalisation oubliée, mauvaise couche) donnerait des chiffres plausibles. On relance donc les trois méthodes avec anomalib (version 2.9.1), la bibliothèque de référence, et on compare aux nôtres.

**Principe : nos données, le code d'anomalib.**
- On utilise les modèles PyTorch d'anomalib (`PadimModel`, `PatchcoreModel`, `STFPMModel` et `STFPMLoss`), qui contiennent le cœur de chaque méthode : caractéristiques, modèle des patchs sains, carte d'anomalie.
- On leur donne nos données : même découpage, images en 256 sans recadrage, normalisation ImageNet, mêmes augmentations pour STFPM.
- On n'utilise pas le moteur d'entraînement d'anomalib (`Engine`). Il prend sa propre validation, souvent tirée du test, pour normaliser les scores et fixer un seuil : c'est une fuite de données.
- Mêmes poids pré-entraînés. anomalib passe par `timm`, dont les poids par défaut diffèrent de ceux de torchvision. On prend donc les copies `timm` des poids torchvision (`wide_resnet50_2.tv2_in1k`, `resnet18.tv_in1k`), et le notebook vérifie qu'ils sont identiques.

**Écarts connus, propres au code d'anomalib, gardés tels quels :**

| Méthode | Nous | anomalib |
|---|---|---|
| PaDiM | 550 dimensions tirées avec notre graine | 550 dimensions, autre tirage |
| PatchCore | coreset sur une projection gaussienne en 128 dimensions | projection aléatoire creuse (environ 300 dimensions) |
| PatchCore | carte agrandie en bilinéaire ; score = maximum de la carte lissée | agrandissement au plus proche voisin ; score repondéré (article, k = 9) |
| STFPM | perte moyennée sur les images du lot, avec le facteur ½ | perte sommée sur les images du lot (gradients 32 fois plus grands avec des lots de 32) |
| STFPM | *weight decay* 10⁻⁴ | 10⁻³ |
| STFPM | carte lissée (σ = 4) | carte non lissée |
| STFPM | élève initialisé par torchvision | élève initialisé par `timm` |

**Une adaptation.** anomalib inverse les covariances de PaDiM sur le GPU : avec 550 dimensions et 4 096 positions, cela dépasse la mémoire d'un GPU de Kaggle. On appelle la même fonction d'anomalib, sur le CPU.

**Ce qu'on compare.**
1. Les AUROC image et pixel, par catégorie et par méthode.
2. La corrélation de rang (Spearman) entre nos scores et ceux d'anomalib, image par image, et la corrélation entre les cartes, pixel par pixel. Cette partie lit aussi nos prédictions : elle est exécutée en local.
3. Les cartes côte à côte sur quatre catégories.

**Ce qu'on attend.** PaDiM et PatchCore n'entraînent rien : leurs résultats devraient être très proches des nôtres. STFPM entraîne un réseau avec une perte et un *weight decay* différents : un écart plus grand dirait que ces réglages comptent, en particulier pour screw et capsule.

### Résultats

Exécution sur Kaggle (GPU), environ 1 h 30 : PaDiM 31 minutes (inversion des covariances sur le CPU), PatchCore 23 minutes, STFPM 29 minutes, plus l'installation et les téléchargements. Les parties 6 et 7, qui lisent aussi nos prédictions et les images, ont été exécutées en local. Tableau : [`results/anomalib.csv`](results/anomalib.csv).

Les poids `timm` choisis sont identiques à ceux de torchvision, tenseur par tenseur (320 sur 320 pour le Wide-ResNet-50, 122 sur 122 pour le ResNet-18).

| Méthode | Image nous | Image anomalib | Pixel nous | Pixel anomalib | Corrélation des scores (médiane) | Corrélation des cartes (médiane) |
|---|---:|---:|---:|---:|---:|---:|
| PaDiM | 0,945 | 0,946 | 0,973 | 0,973 | 0,938 | 0,979 |
| PatchCore | 0,984 | 0,981 | 0,981 | 0,981 | 0,991 | 0,985 |
| STFPM | 0,912 | 0,892 | 0,964 | 0,891 | 0,846 | 0,801 |

Écarts de plus de 0,02 (anomalib − nous) :
- **PaDiM** : cable seulement (−0,032 en image).
- **PatchCore** : aucun.
- **STFPM** : écarts dans les deux sens.
  - screw : +0,276 en image, −0,331 en pixel ;
  - zipper : +0,098 en image ;
  - carpet : +0,054 en image ;
  - capsule : −0,292 en image, −0,494 en pixel ;
  - hazelnut : −0,272 en image, −0,157 en pixel ;
  - pill : −0,116 en image ;
  - cable : −0,049 en image ;
  - metal_nut et wood : −0,027 en pixel.

Les deux STFPM, là où ils divergent :

| Catégorie | Version | AUROC image | AUROC pixel | Maximum dans le défaut |
|---|---|---:|---:|---:|
| capsule | nous | 0,683 | 0,943 | 38 % |
| capsule | anomalib | 0,391 | 0,449 | 15 % |
| hazelnut | nous | 0,978 | 0,983 | 97 % |
| hazelnut | anomalib | 0,706 | 0,826 | 40 % |
| screw | nous | 0,638 | 0,970 | 48 % |
| screw | anomalib | 0,915 | 0,639 | 2 % |
| zipper | nous | 0,880 | 0,983 | 82 % |
| zipper | anomalib | 0,978 | 0,958 | 88 % |

Luminosité moyenne des images. La « séparation » est l'AUROC de la luminosité seule (0,5 = indiscernables, 1 = séparées). Ce sont les 5 catégories où la séparation entre la validation et les images saines du test dépasse 0,71 :

| Catégorie | val | test sain | test défaut | Séparation val / test sain | Séparation test sain / défaut |
|---|---:|---:|---:|---:|---:|
| screw | 0,721 | 0,668 | 0,732 | 0,99 | **1,00** |
| leather | 0,292 | 0,335 | 0,320 | 0,97 | 0,66 |
| carpet | 0,356 | 0,371 | 0,360 | 0,94 | 0,83 |
| hazelnut | 0,196 | 0,215 | 0,207 | 0,90 | 0,76 |
| grid | 0,445 | 0,408 | 0,461 | 0,78 | 0,94 |

Figures : [AUROC, nous contre anomalib](docs/figures/anomalib_comparaison.png), [cartes des trois méthodes](docs/figures/anomalib_cartes.jpg), [divergences de STFPM](docs/figures/anomalib_stfpm_divergences.jpg).

### Interprétations

**PaDiM et PatchCore sont confirmés.**
- Les AUROC moyennes sont les mêmes à 0,003 près, et image par image, anomalib classe les images presque comme nous (corrélation de rang de 0,94 et 0,99). Les cartes se superposent (corrélation de 0,98).
- Le seul écart notable, cable avec PaDiM (−0,032), s'explique probablement par le seul écart connu entre les deux versions : le tirage des 550 dimensions.
- PatchCore donne les mêmes AUROC malgré le score repondéré et l'agrandissement au plus proche voisin d'anomalib.

**STFPM n'est pas confirmé à l'identique : sa recette d'entraînement compte.**
- **capsule : l'élève d'anomalib n'a pas appris.** Sa carte est chaude partout, même sur les images saines (AUROC pixel 0,449). Ramenée à une image, sa perte finale vaut environ 0,61, contre 0,11 pour la nôtre, alors qu'elle est plus basse que la nôtre sur 13 des 15 catégories.
- **screw : la bonne AUROC image d'anomalib est un faux succès.** Sa carte est chaude sur le fond, et non sur la vis. Le maximum tombe dans le défaut pour 2 % des défauts, et l'AUROC pixel tombe à 0,639. En ne gardant que le maximum hors du défaut (masque élargi de 16 pixels), l'AUROC image reste à 0,914. L'élève distingue donc les images par leur fond (voir le biais de luminosité).
- **hazelnut : la même dérive vers le fond** (maximum dans le défaut pour 40 % des défauts, contre 97 %).
- **zipper et carpet : de vrais progrès.** Le maximum tombe dans le défaut pour 88 % et 98 % des défauts. Sur carpet, les images saines du test sont aussi moins décalées : 4 % dépassent le maximum de la validation, contre 18 % chez nous.
- **Plusieurs différences de recette se cumulent** : la perte sommée sur le lot (des pas 32 fois plus grands), un *weight decay* 10 fois plus fort, l'initialisation de `timm` et une carte non lissée. On ne peut pas dire laquelle compte. Pour trancher, il faut relancer le STFPM d'anomalib avec notre recette.
- Là où les deux élèves apprennent, les deux versions concordent : scores corrélés à 0,93 (bottle), 0,95 (toothbrush) et 0,96 (grid). Notre code n'est donc pas en cause, mais nos chiffres STFPM dépendent de notre recette.

**Un biais du dataset : la luminosité des images saines du test.**
- Dans 5 catégories, les images saines du test n'ont pas la même luminosité que la validation, tirée du train. La luminosité seule les sépare : séparation de 0,99 pour screw, 0,97 pour leather, 0,94 pour carpet, 0,90 pour hazelnut et 0,78 pour grid.
- Les images défectueuses ressemblent plutôt à la validation. Ainsi, sur screw, la luminosité seule sépare les images saines des défectueuses à 1,00, et sur grid à 0,94, sans regarder aucun défaut. Les images saines du test semblent avoir été prises à part.
- **Une méthode qui réagit au fond peut donc obtenir une bonne AUROC image sans voir les défauts.** C'est le cas du STFPM d'anomalib sur screw.
- **Nos méthodes ne semblent pas en profiter sur screw.** Les scores médians des images saines du test n'y sont pas plus bas que ceux de la validation : rapport de 1,07 pour PaDiM, 1,03 pour PatchCore et 1,19 pour notre STFPM, contre 0,67 pour le STFPM d'anomalib.
- **Sur carpet, c'est l'explication la plus probable du décalage des scores** vu avec PatchCore et STFPM : les images saines du test sont plus claires (+4 % en moyenne, deux écarts-types).
- **Pour le binôme.**
  - 3.4 : un seuil fixé sur la validation hérite de ce décalage.
  - 3.5 : mesurer la part des AUROC de screw et grid qui vient de ce biais, par exemple en normalisant la luminosité de chaque image.
  - 3.6 : c'est exactement un problème de robustesse à l'éclairage.

---

## Bilan de nos sections (3.1 à 3.3)

**Les quatre méthodes** (AUROC moyennes sur les 15 catégories ; tableaux dans [`results/`](results/)) :

| Méthode | Image | Image objets | Image textures | Pixel | Pixel objets | Pixel textures | Catégorie la plus faible (image) |
|---|---:|---:|---:|---:|---:|---:|---|
| Autoencodeur | 0,810 | 0,773 | 0,883 | 0,874 | 0,884 | 0,856 | cable 0,535 |
| PaDiM | 0,945 | 0,924 | 0,987 | 0,973 | 0,977 | 0,966 | screw 0,837 |
| PatchCore | **0,984** | **0,979** | **0,992** | **0,981** | **0,986** | 0,971 | toothbrush 0,908 |
| STFPM | 0,912 | 0,883 | 0,971 | 0,964 | 0,957 | **0,979** | screw 0,638 |

**Ce qu'il faut retenir.**
1. **Comparer des caractéristiques pré-entraînées plutôt que des pixels** est le gain principal : +0,10 à +0,17 en AUROC image sur l'autoencodeur, sans entraîner de réseau pour PaDiM et PatchCore.
2. **PatchCore est la méthode de référence.** Ne pas tenir compte de la position (une seule banque de patchs) paie surtout sur les objets mal alignés ou à détails répétés : screw, zipper, cable, hazelnut.
3. **STFPM localise le mieux sur les textures**, mais détecte mal les petits défauts d'objets (screw, capsule) et les défauts d'absence (`cut_lead`, `misplaced`), effacés par le produit des couches. Ses chiffres dépendent de sa recette d'entraînement (notebook 06).
4. **Nos implémentations sont vérifiées** par anomalib pour PaDiM et PatchCore (mêmes AUROC à 0,003 près, cartes corrélées à 0,98). Pour STFPM, les deux versions concordent là où les deux élèves apprennent.
5. **Les objets sont plus difficiles que les textures** pour toutes les méthodes sur caractéristiques, en image.

**Les limites trouvées dans le dataset.**
- **Des particules sur des images étiquetées saines** (fibre de toothbrush 005 à 007, peluche de zipper 021 et 022) sont des fausses alarmes communes aux trois méthodes. Sans les trois images de toothbrush, PaDiM et PatchCore passent à 1,000 en image.
- **Les images saines du test n'ont pas toujours les conditions de prise de vue du train** : leur luminosité les sépare de la validation à 0,99 (screw), 0,97 (leather), 0,94 (carpet), 0,90 (hazelnut) et 0,78 (grid). Sur screw, la luminosité seule sépare les images saines des défectueuses à 1,00.

**À transmettre au binôme.**
- **3.4 (évaluation, seuil)** : un seuil fixé sur la validation ne prévoit pas les fausses alarmes du test pour carpet (18 % des images saines du test au-dessus du maximum de la validation avec STFPM, 14 % avec PatchCore), toothbrush (25 à 42 %), wood (10,5 % avec PatchCore) et grid (9,5 % avec PatchCore et STFPM). Rapporter les deux taux, prévu et mesuré, sans régler le seuil sur le test.
- **3.5 (analyse, ablations)** :
  - la résolution d'entrée pour les petits défauts (hypothèse 3 de la section 3.1) ;
  - les couches de STFPM (`layer3` seule contre le produit) ;
  - la part du biais de luminosité dans les AUROC de screw et grid, par exemple en normalisant la luminosité de chaque image ;
  - les rotations de 90° pour l'élève de STFPM sur screw (piste pour sa sensibilité à l'orientation).
- **3.6 (extensions)** : le biais de luminosité est un cas réel de robustesse à l'éclairage ; les défauts d'agencement (`cable_swap`, `misplaced`) relèvent de MVTec LOCO AD ; l'élève de STFPM (2,8 millions de paramètres, poids dans `outputs/modeles/`) est le plus simple à exporter en ONNX.
- **Fichiers** : les prédictions des quatre méthodes sont dans `outputs/predictions/<méthode>/<catégorie>.npz`, au format de `mvtec.save_predictions` (scores, cartes, étiquettes, masques, types de défauts, chemins, scores de validation). Elles suffisent pour calculer le PRO et les seuils sans rien relancer. Elles sont versionnées dans le dépôt, avec les poids des élèves de STFPM (`outputs/modeles/`) ; les prédictions d'anomalib ne le sont pas. Voir [`outputs/predictions/README.md`](outputs/predictions/README.md).

**Reste ouvert, facultatif.** Relancer le STFPM d'anomalib avec notre recette (perte moyennée sur le lot, *weight decay* 10⁻⁴), environ 30 minutes sur Kaggle, pour attribuer les écarts de STFPM à la recette seule.

---

## 3.4 Évaluation rigoureuse (notebook `07_evaluation.ipynb`)

### Ce que nous avons fait

1. Calculé, pour les quatre méthodes et les 15 catégories, l'AUROC image (avec un intervalle de confiance à 95 % par bootstrap), l'AUROC pixel et le score PRO.
2. Refait les mêmes mesures par type de défaut (images saines du test + images du type), et regardé le lien avec la taille des défauts.
3. Comparé deux seuils de décision : **A**, fixé sur la validation seule ; **B**, qui minimise un coût et se règle sur une moitié du test, puis se mesure sur l'autre.

Le notebook relit les prédictions de `outputs/predictions/` : pas de GPU, pas de dataset, une dizaine de minutes sur CPU.

### Protocole

| Sujet | Décision | Raison |
|---|---|---|
| PRO | Algorithme du script officiel de MVTec (`compute_pro`, `trapezoid`) : un seul tri de tous les pixels, ex aequo regroupés, régions connexes en 8-voisinage, intégration jusqu'à 30 % de faux positifs, divisée par 0,3. | C'est la mesure demandée. Vérifiée contre la définition (calcul seuil par seuil) sur des cartes aléatoires : courbes identiques. Une cellule compare au script officiel s'il est décompressé dans `mvtec_ad_evaluation/` (non fait : script non téléchargé). |
| Résolution | Cartes et masques en 256 x 256, et non à la résolution d'origine comme le script officiel. | Ce sont les prédictions enregistrées ; c'est aussi l'usage d'anomalib et des articles. Aucun masque ne disparaît (le plus petit garde 28 pixels). |
| Incertitude | Bootstrap de l'AUROC image (1 000 tirages, images saines et défectueuses tirées séparément). | Les tests sont petits : 12 images saines pour toothbrush. |
| Seuil A | $k$-ième plus haut score de validation, $k = \max(1, \lfloor 0{,}05\,(M+1) \rfloor)$ : taux de fausses alarmes prévu $k/(M+1)$ (prédiction conforme). Écart au taux mesuré testé par un test binomial. | Le seul seuil possible sans aucune image défectueuse. Il ne regarde pas le test. |
| Seuil B | Minimise $10 \cdot \pi \cdot (1 - \text{rappel}) + (1 - \pi) \cdot \text{fausses alarmes}$, avec $\pi$ = 5 % de défauts en production. Choisi sur une moitié du test (la moitié de chaque type de défaut et des images saines), mesuré sur l'autre, 20 découpages, les mêmes pour toutes les méthodes. | Un coût demande des défauts, qui ne sont que dans le test. Aucune image ne sert à la fois à choisir et à mesurer. Un défaut manqué part chez le client, une fausse alarme coûte un contrôle manuel. |
| Précision | Donnée au taux de défauts du test (73 %) et recalculée pour 5 %. | Le test de MVTec a presque trois fois plus de défauts que d'images saines, l'inverse d'une usine. |

### Résultats

**Moyennes sur les 15 catégories** ([figure par catégorie](docs/figures/eval_par_categorie.png), tableau complet dans [`results/evaluation.csv`](results/evaluation.csv)) :

| Méthode | AUROC image | AUROC pixel | PRO | PRO textures | PRO objets | Pire PRO | Catégories < 0,9 (image / pixel / PRO) |
|---|---:|---:|---:|---:|---:|---|---|
| Autoencodeur | 0,810 | 0,874 | 0,753 | 0,767 | 0,746 | tile 0,440 | 11 / 7 / 12 |
| PaDiM | 0,945 | 0,973 | 0,928 | 0,924 | 0,931 | tile 0,848 | 2 / 0 / 2 |
| PatchCore | **0,984** | **0,981** | **0,932** | 0,920 | **0,938** | tile 0,878 | **0 / 0 / 3** |
| STFPM | 0,912 | 0,964 | 0,909 | **0,945** | 0,891 | transistor 0,697 | 4 / 1 / 5 |

**PRO par catégorie** :

| | carpet | grid | leather | tile | wood | bottle | cable | capsule | hazelnut | metal_nut | pill | screw | toothbrush | transistor | zipper |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Autoencodeur | 0,789 | 0,928 | 0,883 | 0,440 | 0,792 | 0,627 | 0,538 | 0,856 | 0,945 | 0,579 | 0,908 | 0,875 | 0,895 | 0,615 | 0,624 |
| PaDiM | 0,957 | 0,920 | 0,980 | 0,848 | 0,914 | 0,957 | 0,891 | 0,915 | 0,937 | 0,937 | 0,947 | 0,942 | 0,926 | 0,931 | 0,925 |
| PatchCore | 0,944 | 0,912 | 0,977 | 0,878 | 0,888 | 0,948 | 0,938 | 0,926 | 0,945 | 0,946 | 0,946 | 0,960 | 0,886 | 0,946 | 0,938 |
| STFPM | 0,967 | 0,961 | 0,975 | 0,898 | 0,922 | 0,957 | 0,887 | 0,776 | 0,952 | 0,939 | 0,967 | 0,882 | 0,904 | 0,697 | 0,949 |

**Seuils** (moyennes sur les catégories ; [`results/seuils.csv`](results/seuils.csv)). Coût par pièce, en unités « une fausse alarme » ; tout accepter coûte 0,5.

| Méthode | Seuil A : fausses alarmes prévues / mesurées | Seuil A : rappel | Écarts significatifs | Coût A | Coût B (rappel / fausses alarmes) | Coût oracle |
|---|---|---:|---|---:|---|---:|
| Autoencodeur | 4,5 % / 5,5 % | 44,8 % | leather | 0,330 | 0,315 (58,4 % / 11,2 %) | 0,232 |
| PaDiM | 4,5 % / 6,7 % | 72,5 % | carpet, hazelnut | 0,201 | 0,176 (84,8 % / 10,6 %) | 0,109 |
| PatchCore | 4,5 % / 13,9 % | 95,6 % | carpet 46 %, wood 42 %, grid 19 %, leather 12 % | 0,150 | **0,090** (92,6 % / 5,6 %) | 0,042 |
| STFPM | 4,5 % / 9,4 % | 68,7 % | carpet, grid, toothbrush | 0,245 | 0,202 (77,6 % / 9,5 %) | 0,128 |

Figures : [PRO contre AUROC pixel](docs/figures/eval_pixel_vs_pro.png), [mesures par type de défaut et surface](docs/figures/eval_types_surface.png), [fausses alarmes du seuil A](docs/figures/seuil_validation.png), [courbes précision-rappel](docs/figures/seuil_precision_rappel.png), [coût des seuils A, B et oracle](docs/figures/seuil_cout.png).

### Interprétations

**Les mesures.**
- **PatchCore est la meilleure méthode pour les trois mesures, et la plus régulière** : aucune catégorie sous 0,9 en AUROC image ni pixel, et un écart-type entre catégories de 0,025 en image, contre 0,056 pour PaDiM et 0,111 pour STFPM.
- **Le PRO est plus exigeant que l'AUROC pixel** : il est plus bas pour toutes les méthodes, de 0,045 en moyenne pour PaDiM à 0,121 pour l'autoencodeur. Il départage mieux : les AUROC pixel des méthodes sur caractéristiques sont tassées entre 0,94 et 0,99. L'autoencodeur s'effondre en PRO sur les objets (cable 0,538, metal_nut 0,579) avec des AUROC pixel encore entre 0,76 et 0,87 : sa carte ne couvre qu'une petite partie de chaque défaut.
- **Textures et objets s'inversent entre image et pixel.** En image, les textures sont plus faciles pour toutes les méthodes sur caractéristiques. En PRO, PaDiM et PatchCore font mieux sur les objets : tile et wood ont de grands défauts (fissures, longues rayures) que les cartes ne couvrent qu'en partie. Seul STFPM garde l'avantage aux textures (0,945).
- **Les intervalles de confiance sont larges** quand le test est petit (toothbrush : de 0,79 à 1,00 pour PatchCore), mais les grands écarts sont établis (screw : PatchCore [0,939 ; 0,989], STFPM [0,549 ; 0,729]).

**Par type de défaut.**
- **Détecter un petit défaut est difficile**, comme prévu en section 3.1 : corrélation de rang de 0,43 entre surface et AUROC image pour PatchCore, 0,41 pour STFPM. Types les plus mal détectés par PatchCore : pill/crack (0,873), screw/thread_side et pill/color (0,915). STFPM tombe sous le hasard sur capsule/scratch (0,435) et screw/manipulated_front (0,441).
- **Le localiser, une fois détecté, est facile** : le PRO ne baisse pas avec la taille (corrélation de -0,16 pour PatchCore, -0,65 pour l'autoencodeur). La carte vient d'une grille grossière, agrandie et lissée : elle déborde d'un petit défaut, mais n'allume souvent qu'une partie d'un grand (transistor/misplaced, 40 % de l'image : PRO de 0,594 pour STFPM).
- **STFPM localise mal les défauts d'absence et d'agencement** : transistor/cut_lead (0,361), transistor/misplaced (0,594), cable/cable_swap (0,677).

**Le seuil A (validation seule) se trompe dans les deux sens.**
- **Trop de fausses alarmes sur les textures** : avec PatchCore, 46 % sur carpet, 42 % sur wood, 19 % sur grid et 12 % sur leather, pour 3,5 à 4 % prévus (test binomial : p < 0,05). Ce sont les catégories du décalage de prise de vue trouvé en 3.3. Sur les objets, aucun écart n'est significatif pour PatchCore.
- **PatchCore est le plus touché**, avec 4 catégories en écart, alors qu'il a la meilleure AUROC : ses scores d'images saines sont très resserrés, et un petit décalage suffit à passer le seuil.
- **Trop de défauts manqués ailleurs** : le seuil est fixé par les une à quatre images de validation au plus haut score. Quand la validation contient quelques images saines atypiques, il passe au-dessus des défauts : PaDiM ne détecte que 7 % des défauts de capsule (AUROC 0,934 ; plus haut score de validation 216, contre 148 au plus pour les images saines du test), STFPM 15 % de ceux de tile (AUROC 0,986).
- **À fausses alarmes prévues égales, le rappel sépare les méthodes bien plus que l'AUROC** : 95,6 % pour PatchCore, 72,5 % pour PaDiM, 68,7 % pour STFPM, 44,8 % pour l'autoencodeur.

**La précision mesurée sur MVTec est trompeuse.** Au taux de défauts du test, la précision de PatchCore au seuil A dépasse 0,87 partout. À 5 % de défauts, elle tombe à 0,10 sur carpet et 0,11 sur wood (9 alarmes sur 10 sont fausses). Sur ces deux catégories, un autre seuil donnerait une précision de 1,00 avec plus de 80 % de rappel : seul le seuil est en cause. En revanche, pour capsule, pill, screw, toothbrush et zipper, **aucun seuil** ne donne à la fois 80 % de rappel et plus de 60 % de précision à 5 % de défauts.

**Le seuil B (coût, recalibré sur la série de production) réduit le coût de 40 % pour PatchCore** (0,090 contre 0,150). Le gain vient des textures décalées : carpet passe de 0,448 à 0,033, wood de 0,418 à 0,139, leather de 0,134 à 0. Le seuil B perd quand la calibration est trop petite : toothbrush, avec 6 images saines et 15 défectueuses, passe de 0,239 à 0,305. B fait mieux que A en moyenne pour toutes les méthodes. L'écart à l'oracle (0,042) est le prix d'un seuil choisi sur 21 à 83 images par catégorie.

**Sensibilité.** Le seuil B ne dépend que du rapport des poids, $10 \cdot \pi / (1 - \pi)$ = 0,53 ici. Avec des défauts très rares ou peu coûteux (rapport de 0,1 ou moins), il se cale juste au-dessus des images saines de calibration : 89,3 % de rappel, 3,9 % de fausses alarmes. Avec des défauts manqués très coûteux (rapport de 5 à 25) : 98 % de rappel, 11 à 19 % de fausses alarmes. Le seuil A ne tient pas compte des coûts.

### Ce que nous recommandons, et ce que cela annonce pour la section 3.5

- **Méthode** : PatchCore. **Mesures à rapporter** : AUROC image avec son intervalle, AUROC pixel et PRO, par catégorie.
- **Seuil** : le seuil A comme point de départ quand on n'a que des pièces saines, en surveillant les fausses alarmes réelles. Dès que l'on a quelques pièces de la série de production, saines et défectueuses, on recalibre avec le seuil B, en documentant $\pi$ et le rapport de coût. La démo peut lire le seuil A de PatchCore dans `results/seuils.csv`.
- **Pour 3.5** :
  - regarder les cartes des fausses alarmes de carpet et wood au seuil A ;
  - regarder les défauts manqués de pill/crack et screw/thread_side ;
  - regarder les images de validation au score élevé de PaDiM capsule ;
  - faire les ablations (couche, coreset, résolution). La résolution est la piste principale pour les petits défauts, les plus mal détectés.

---

## 3.5 Analyse approfondie (notebooks `08_analyse.ipynb` et `09_ablations.ipynb`)

### Ce que nous avons fait

1. Superposé aux images les cartes d'anomalie des quatre méthodes, sur une image défectueuse « typique » par catégorie (notebook 08).
2. Analysé une à une les erreurs de PatchCore au seuil A : faux positifs (avec zoom et luminosité) et faux négatifs (le maximum de la carte tombe-t-il dans le défaut ?).
3. Cherché pourquoi le seuil A de PaDiM est si haut sur capsule.
4. Mis en regard la difficulté des catégories et leurs caractéristiques mesurables.
5. Fait les ablations de PatchCore : couche du backbone, taille du coreset, résolution (notebook 09).

Le notebook 08 relit les prédictions versionnées et les images du dataset : CPU, quelques minutes. Nous l'avons exécuté sur Colab, où le dataset est en cache. Le notebook 09 relance PatchCore 12 fois sur les 15 catégories, sur un GPU T4 de Colab.

### Cartes et erreurs (notebook 08)

**Lecture des cartes.** Chaque carte est divisée par le seuil A de sa méthode et de sa catégorie : bleu à la moitié du seuil, rouge à 1,5 fois, contour noir autour des pixels au-dessus du seuil, contour blanc pour la vérité terrain. Les quatre méthodes deviennent comparables, alors que leurs scores n'ont pas la même échelle. L'image montrée est celle dont le score PatchCore est médian parmi les images défectueuses.

**Issue de chaque image de test pour PatchCore au seuil A.** « Vu » : le maximum de la carte tombe dans le défaut (à 8 pixels près).

| | Vrais négatifs | Faux positifs | Détectés | Détectés ailleurs | Manqués, vus | Manqués, pas vus |
|---|---:|---:|---:|---:|---:|---:|
| Textures | 102 | 31 | 378 | 1 | 2 | 1 |
| Objets | 314 | 20 | 771 | 37 | 42 | 26 |
| Total | 416 | 51 | 1 149 | 38 | 44 | 27 |

**Défauts les plus manqués** : pill/crack (11 sur 26, surface médiane 0,42 % de l'image), pill/color (8 sur 25, 0,13 %), screw/thread_side (8 sur 23, 0,27 %), capsule/scratch (7 sur 23, 0,44 %), cable/cable_swap (6 sur 12, 5,75 %). Score médian des défauts manqués : 0,88 à 1,00 fois le seuil.

Figures : cartes des quatre méthodes ([textures](docs/figures/cartes_methodes_textures.jpg), [objets 1](docs/figures/cartes_methodes_objets_1.jpg), [objets 2](docs/figures/cartes_methodes_objets_2.jpg)), faux positifs ([textures](docs/figures/faux_positifs_textures.jpg), [objets](docs/figures/faux_positifs_objets.jpg)), [faux négatifs](docs/figures/faux_negatifs.jpg), [validation de PaDiM sur capsule](docs/figures/padim_capsule_validation.jpg), [difficulté des catégories](docs/figures/difficulte_categories.png).

**Les cartes.**
- **PatchCore rejette les 15 images typiques, mais localise grossièrement** : son contour déborde largement des défauts (grille de 32 x 32, agrandie puis lissée), et le fond sain est souvent entre 0,8 et 1 fois le seuil. Un petit décalage des images saines suffit alors à déclencher une alarme.
- **PaDiM colle mieux aux défauts**, mais en manque 2 sur 15 et allume des points hors de l'objet (bord de capsule, coin de hazelnut).
- **STFPM donne les cartes les plus nettes, mais ses scores varient énormément** : 10,9 fois le seuil sur carpet/cut, 0,31 fois sur tile/oil, une tache d'huile peu contrastée qu'il ne voit pas.
- **L'autoencodeur dépasse le seuil sur 9 images sur 15, mais n'allume souvent que quelques pixels** ; seuls les défauts très contrastés ressortent (trous de wood et de hazelnut).

**Les faux positifs.**
- **31 sur 51 sont sur les textures**, sans défaut visible au zoom : la carte est chaude sur une large zone, pas sur un point. C'est le décalage entre séries d'images de la section 3.3.
- **Sur les objets, plusieurs montrent une vraie anomalie non annotée** : fibre sur transistor 014, poil isolé sur toothbrush 006, point blanc sur zipper 022, petite fibre sur screw 004. Les étiquettes « good » de MVTec ne sont pas parfaites. Les autres sont des variations normales juste au-dessus du seuil (1,01 à 1,11 fois : reflets, logo, points rouges de pill).
- **La luminosité n'explique qu'une partie des fausses alarmes** : nettement sur wood (corrélation de rang luminosité-score de 0,69, p = 0,001), faiblement sur leather (0,36, p = 0,044), pas du tout sur carpet (−0,10, p = 0,61), qui a pourtant le plus de fausses alarmes.

**Les faux négatifs.**
- **64 des 71 défauts manqués sont sur pill, screw, capsule et cable**, et ce sont surtout de très petits défauts. Une tache de 0,13 % de l'image fait environ 9 x 9 pixels, soit une seule case de la grille de PatchCore : à 256 x 256, elle est à la limite de ce que la méthode peut voir.
- **cable/cable_swap est une anomalie logique** : deux fils intervertis, chaque patch pris seul est normal. Une méthode par patchs ne peut pas la voir (MVTec LOCO AD, extension 3.6).
- **Ce sont des quasi-détections** (0,88 à 1,00 fois le seuil). Quand le défaut n'est « pas vu », le maximum tombe sur une zone normale mais variable : bord de la pilule, points rouges de pill, poussières sur le fond de capsule.
- **38 défauts sont détectés « ailleurs », dont 21 sur screw** : sur screw, un rejet sur cinq ne repose pas sur le défaut lui-même.

**Le seuil de PaDiM sur capsule.** Avec 44 images de validation, $k = 2$ : le seuil A est le 2e plus haut score de validation (208). Les deux plus hauts (216 et 208) sont deux images saines avec de petites poussières sombres sur le fond blanc ; aucune image saine du test ne dépasse 148. PaDiM modélise chaque position par une gaussienne : sur un fond uniforme, la variance est minuscule, et une poussière y donne une distance énorme. PatchCore, qui compare à une banque de patchs, n'est pas faussé (rappel de 87 %). Deux images atypiques suffisent donc à faire tomber le rappel de PaDiM à 7 %.

**La difficulté des catégories.**
- **Aucune caractéristique seule ne l'explique.** Sur 15 catégories, une seule corrélation est nette : surface des défauts et AUROC image de STFPM (0,56).
- **Chaque cas difficile a ses raisons** : screw cumule les plus petits défauts (0,29 %) et une pose libre (alignement 0,053) ; capsule a des défauts minuscules (0,43 %) et les scores de validation les plus dispersés ; toothbrush n'a que 48 images d'entraînement et 12 images saines de test.
- **Textures et objets** : les textures sont faciles à détecter (PatchCore ≥ 0,984 sur les cinq), car n'importe quel patch ressemble aux autres, quelle que soit sa position. Mais elles sont plus sensibles au décalage d'acquisition (31 des 51 fausses alarmes). La difficulté des objets vient des petits défauts, de la pose, des anomalies logiques et du manque de données.

### Ablations de PatchCore (notebook 09)

**Protocole.** Un seul réglage change à la fois, autour du réglage de référence du notebook 04 : couches 2+3 d'un Wide-ResNet-50, coreset de 10 %, images en 256 x 256. Soit 12 réglages sur les 15 catégories, avec les mêmes données, les mêmes mesures et le même seuil A qu'au notebook 07. Les cartes sont toujours comparées aux masques en 256 x 256, quelle que soit la résolution d'entrée. Calcul : 2 h 43 sur un GPU T4 de Colab. **Contrôle** : le réglage de référence retrouve exactement l'AUROC image et le PRO du notebook 07 (écart de 0,000).

**Moyennes sur les 15 catégories** ([`results/ablations.csv`](results/ablations.csv) ; par type de défaut : [`results/ablations_types.csv`](results/ablations_types.csv)) :

| Réglage (couches \| coreset \| résolution) | AUROC image | AUROC pixel | PRO | Pire PRO | Rappel A | Fausses alarmes A | Mémoire (Mo) | Inférence (ms/image) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| 1+2 \| 10 % \| 256 | 0,985 | 0,978 | 0,942 | transistor 0,739 | 95,1 % | 11,2 % | 243 | 231 |
| 2 \| 10 % \| 256 | 0,985 | 0,976 | 0,938 | transistor 0,763 | 95,5 % | 11,1 % | 41 | 15 |
| **2+3 \| 10 % \| 256 (référence)** | 0,984 | 0,981 | 0,932 | tile 0,878 | 95,6 % | 13,9 % | 122 | 31 |
| 3 \| 10 % \| 256 | 0,973 | 0,973 | 0,892 | grid 0,818 | 91,3 % | 12,6 % | 20 | 10 |
| 3+4 \| 10 % \| 256 | 0,946 | 0,954 | 0,806 | wood 0,692 | 83,3 % | 12,0 % | 61 | 13 |
| 2+3 \| 1 % \| 256 | 0,983 | 0,979 | 0,927 | toothbrush 0,869 | 95,3 % | 13,1 % | 12 | 12 |
| 2+3 \| 25 % \| 256 | 0,985 | 0,980 | 0,931 | tile 0,877 | 95,4 % | 13,5 % | 304 | 65 |
| 2+3 \| 100 % \| 256 | 0,984 | 0,980 | 0,930 | tile 0,878 | 96,0 % | 13,1 % | 1 216 | 270 |
| 2+3 \| 10 % \| 128 | 0,954 | 0,960 | 0,813 | wood 0,667 | 80,9 % | 12,1 % | 30 | 5 |
| 2+3 \| 10 % \| 192 | 0,979 | 0,977 | 0,901 | toothbrush 0,822 | 91,0 % | 9,5 % | 68 | 13 |
| 2+3 \| 10 % \| 320 | 0,987 | 0,982 | 0,943 | tile 0,894 | 96,7 % | 9,1 % | 190 | 67 |
| 2+3 \| 10 % \| 384 | 0,987 | 0,981 | 0,947 | transistor 0,872 | 97,4 % | 11,7 % | 274 | 131 |

**AUROC image moyenne par taille de défaut, selon la résolution** (73 types de défauts) :

| Surface médiane du défaut | 128 | 192 | 256 | 320 | 384 |
|---|---:|---:|---:|---:|---:|
| < 0,5 % (14 types) | 0,874 | 0,950 | 0,975 | 0,984 | 0,987 |
| 0,5 à 2 % (27 types) | 0,952 | 0,978 | 0,982 | 0,985 | 0,985 |
| > 2 % (32 types) | 0,992 | 0,997 | 0,997 | 0,997 | 0,996 |

Figures : [moyennes par réglage](docs/figures/ablation_moyennes.jpg), [écart à la référence par catégorie](docs/figures/ablation_par_categorie.jpg), [coreset : qualité contre mémoire](docs/figures/ablation_coreset.jpg), [résolution et taille des défauts](docs/figures/ablation_resolution_taille.jpg).

**Les couches comptent le plus.**
- **Monter vers la couche 4 dégrade tout** (PRO de 0,806 ; cable −14 points d'AUROC image, screw −12, pill −10) : la couche 4 est très grossière (grille de 8 x 8) et spécialisée pour les classes d'ImageNet.
- **Descendre vers la couche 1 aide la localisation des défauts fins** (PRO +4 à +6 points sur grid, wood, toothbrush), mais **fait perdre les défauts globaux** : PRO de transistor −21 points, cable/cable_swap −0,29 d'AUROC image. Son champ réceptif est trop étroit pour voir un fil interverti ou une pièce absente. Elle coûte aussi cher : banque 4 fois plus grosse, 231 ms par image.
- **La couche 2 seule vaut presque la référence** pour un tiers de la mémoire, sauf sur transistor (PRO 0,763) : la couche 3 apporte le contexte nécessaire aux grands défauts.

**Le coreset compte peu.** 1 % de la banque suffit presque (PRO 0,927 contre 0,932) pour 10 fois moins de mémoire (12 Mo par catégorie) ; seule ombre, le rappel de screw au seuil A (71 % au lieu de 87 %). Garder 25 % ou tout n'apporte rien et coûte jusqu'à 1,2 Go et 270 ms par image. Les patchs sains sont très redondants : quelques milliers, bien choisis, couvrent tous les autres.

**La résolution est le levier des petits défauts, et seulement d'eux.**
- Les défauts de moins de 0,5 % de l'image passent de 0,975 (256) à 0,987 (384) d'AUROC image ; ceux de plus de 2 % ne bougent pas. Les gains se concentrent sur les défauts manqués du notebook 08 : screw/thread_side (0,915 → 0,944), carpet/metal_contamination (0,956 → 1,000), grid/glue (0,961 → 0,987). Au seuil A, le rappel monte à 97 % sur screw et 95 % sur capsule (87 % à 256).
- pill/color résiste (0,915 → 0,932) : une tache de couleur sans relief reste difficile.
- **En contrepartie**, trois types perdent : cable/cable_swap (0,977 → 0,935), transistor/misplaced (0,997 → 0,962, PRO de transistor −7 points) et carpet/color (1,000 → 0,930). L'inférence est 4 fois plus lente (131 ms par image).
- **À 128 x 128, tout s'effondre pour les petits défauts** : rappel de 15 % sur screw et 21 % sur capsule.

**Les fausses alarmes au seuil A ne suivent pas la qualité.** Elles varient d'un réglage à l'autre de façon peu prévisible (carpet : 46 % à 256, 7 % à 192, 25 % à 320), à cause du décalage des images saines du test (section 3.4). Ce n'est pas un critère pour choisir un réglage.

### Ce que nous retenons de la section 3.5

- **Un même compromis traverse les ablations : la finesse contre le contexte.** Voir plus fin (couches basses, haute résolution) aide les petits défauts, les plus manqués au notebook 08, mais fait perdre la vue d'ensemble nécessaire aux grands défauts et aux défauts logiques. Pistes : combiner deux échelles, ou choisir la résolution par catégorie (320 ou 384 pour screw, capsule et pill), sur des pièces de la série de production comme le seuil B, et non sur le test.
- **Le réglage de référence est un bon compromis** : seules les résolutions 320 et 384 le battent sur les trois mesures, pour 2 à 4 fois plus de temps d'inférence. Pour la démo, un coreset de 1 % divise la mémoire par 10 pour une perte négligeable.
- **Les erreurs restantes ne sont pas toutes des erreurs** : plusieurs faux positifs d'objets montrent une vraie contamination non annotée, et les fausses alarmes des textures viennent d'un changement de prise de vue, que seul un recalibrage du seuil corrige (seuil B).
- **Ce que PatchCore ne peut pas voir** : les anomalies logiques (cable_swap, pièce déplacée), où chaque patch pris seul est normal. C'est la piste de l'extension 3.6 (MVTec LOCO AD).

## 3.6 Extensions (notebooks `10_few_shot.ipynb` à `13_loco.ipynb`)

### Ce que nous avons fait

Les quatre extensions proposées par l'énoncé :
1. **Few-shot** : PatchCore (avec et sans augmentations) et PaDiM appris sur 1, 5, 10 ou 50 images saines (notebook 10).
2. **Robustesse** : bruit, changement d'éclairage et léger décalage de pose appliqués aux images de test ; le seuil tient-il ? (notebook 11).
3. **Déploiement** : export ONNX de PatchCore, quantification INT8, précision et temps d'inférence sur CPU et GPU, faisabilité sur un appareil embarqué (notebook 12).
4. **Anomalies logiques** sur MVTec LOCO AD, et un descripteur global simple pour les attraper (notebook 13).

Les quatre notebooks ont été exécutés sur un GPU T4 de Colab (30 min à 1 h chacun) ; les temps du notebook 12 ont aussi été mesurés sur un ordinateur portable. Les notebooks 11 et 12 contiennent un contrôle : sur les images propres (11) et avec le réglage de référence (12), ils retrouvent exactement les résultats du notebook 07.

### Few-shot (notebook 10)

**Protocole.** k images saines tirées au hasard parmi les images d'entraînement, pour k = 1, 5, 10 et 50, avec trois tirages par valeur de k (graines 0, 1 et 2) ; le test ne change pas. Trois méthodes, qui n'entraînent pas de réseau : **PatchCore** (sans coreset : la banque de k images est déjà petite), **PatchCore + augmentations** (on ajoute les copies des k images par les transformations sans risque de la section 3.1, pour k ≤ 10) et **PaDiM** (covariance inversée par la formule de Woodbury, exacte quand k est petit : écart de 2e-14 avec l'inversion directe). Pas de seuil : avec k images, il n'y a pas de validation pour le choisir. 26 min sur un T4.

**Moyennes sur les 15 catégories** ([`results/few_shot.csv`](results/few_shot.csv) ; entre parenthèses, la moitié de l'écart entre le meilleur et le pire des trois tirages) :

| Méthode | k | AUROC image | AUROC pixel | PRO | AUROC image, textures | AUROC image, objets |
|---|---:|---:|---:|---:|---:|---:|
| PatchCore | 1 | 0,851 (± 0,011) | 0,943 | 0,829 | 0,911 | 0,821 |
| | 5 | 0,914 (± 0,003) | 0,964 | 0,881 | 0,947 | 0,898 |
| | 10 | 0,929 (± 0,003) | 0,967 | 0,893 | 0,956 | 0,916 |
| | 50 | 0,972 (± 0,003) | 0,977 | 0,922 | 0,985 | 0,966 |
| | toutes (≈ 190) | 0,984 | 0,981 | 0,932 | 0,992 | 0,979 |
| PatchCore + augmentations | 1 | 0,869 (± 0,003) | 0,949 | 0,843 | 0,936 | 0,835 |
| | 5 | 0,929 (± 0,004) | 0,969 | 0,898 | 0,963 | 0,912 |
| | 10 | **0,944** (± 0,001) | 0,972 | 0,907 | 0,972 | 0,931 |
| PaDiM | 1 | 0,749 (± 0,002) | 0,897 | 0,751 | 0,862 | 0,692 |
| | 5 | 0,813 (± 0,012) | 0,938 | 0,853 | 0,927 | 0,756 |
| | 10 | 0,834 (± 0,004) | 0,946 | 0,873 | 0,936 | 0,783 |
| | 50 | 0,908 (± 0,002) | 0,967 | 0,918 | 0,974 | 0,875 |
| | toutes (≈ 190) | 0,945 | 0,973 | 0,928 | 0,987 | 0,924 |

Figures : [courbes](docs/figures/few_shot_courbes.png), [par catégorie](docs/figures/few_shot_categories.png), [cartes de screw et carpet](docs/figures/few_shot_exemples.jpg).

**PatchCore marche dès une image, PaDiM non.**
- **Avec une seule image saine, PatchCore atteint 0,851 d'AUROC image** ; avec 50, il est à 1,2 point de la référence. La localisation souffre moins (AUROC pixel de 0,943 avec une image). PatchCore n'a besoin que d'un voisin proche pour chaque patch sain ; PaDiM doit estimer une covariance par position, dont seules k − 1 directions sont estimées avec k images. Il reste à 0,908 avec 50 images.
- **Les textures sont faciles dès une image** : carpet, leather, tile et wood dépassent 0,98, comme bottle (0,99). Une texture se répète : une seule image contient des milliers de patchs sains.
- **Les objets dont la pose varie sont les plus durs** : screw (0,45 avec une image, sous le hasard ; 0,59 avec 10 ; 0,88 avec 50), grid (0,60), capsule (0,66). Une seule image de vis ne montre qu'une orientation, et toute autre orientation paraît anormale : sur la carte, la vis saine s'allume entière.
- **Le tirage compte pour certaines catégories** : avec une image, 0,20 d'écart entre le meilleur et le pire tirage sur transistor, 0,12 sur grid, 0,11 sur capsule ; presque rien sur les textures.

**Les augmentations aident là où la pose varie.** +1,5 à +1,8 point d'AUROC image en moyenne ; avec 10 images et leurs copies, PatchCore (0,944) égale PaDiM entraîné sur toutes les images (0,945). Le gain se concentre sur screw (+13 à +14 points avec 5 et 10 images), grid (+7 à +12) et hazelnut (+7 avec une image). Il est nul sur les six catégories où aucune transformation n'est sans risque.

### Robustesse (notebook 11)

**Protocole.** Les modèles appris sur les images propres ne changent pas (comme en usine, où l'on n'a pas prévu le changement) ; seules les images de test sont perturbées : **bruit** gaussien (σ = 0,02, 0,05 et 0,10, pixels entre 0 et 1), **éclairage** (luminosité × 0,8 ou × 1,2, éclairage latéral de 0,7 à 1,3), **pose** (translation de 4 ou 8 pixels, rotation de 3° ou 6°, bords complétés par symétrie, masques transformés de la même façon). Trois méthodes avec leurs réglages des notebooks 03 à 05 : PatchCore, PaDiM, STFPM (élèves enregistrés ; l'autoencodeur ne l'a pas été). Mesures du notebook 07, plus deux seuils : le **seuil A** du notebook 07, choisi sur la validation propre, et un **seuil B recalibré** par le même calcul sur la validation perturbée de la même façon. **Contrôle** : sur les images propres, écart de 0,000 avec le notebook 07 pour les trois méthodes. 50 min sur un T4.

**Moyennes sur les 15 catégories** ([`results/robustesse.csv`](results/robustesse.csv)) :

| Perturbation | AUROC image PatchCore | PaDiM | STFPM | PRO PatchCore | Fausses alarmes A PatchCore | Fausses alarmes B | Rappel B |
|---|---:|---:|---:|---:|---:|---:|---:|
| aucune | 0,984 | 0,945 | 0,912 | 0,932 | 13,9 % | 13,9 % | 95,6 % |
| bruit σ = 0,02 | 0,946 | 0,889 | 0,862 | 0,866 | 78,2 % | 12,3 % | 86,7 % |
| bruit σ = 0,05 | 0,878 | 0,835 | 0,750 | 0,801 | 99,8 % | 9,2 % | 69,7 % |
| bruit σ = 0,10 | 0,763 | 0,724 | 0,682 | 0,696 | 100 % | 7,6 % | 47,8 % |
| luminosité × 0,8 | 0,983 | 0,945 | 0,900 | 0,930 | 14,7 % | 13,9 % | 95,4 % |
| luminosité × 1,2 | 0,957 | 0,936 | 0,854 | 0,878 | 23,7 % | 13,5 % | 84,4 % |
| éclairage latéral | 0,957 | 0,936 | 0,799 | 0,872 | 40,2 % | 11,3 % | 84,1 % |
| translation 4 px | 0,975 | 0,922 | 0,886 | 0,925 | 28,7 % | 10,2 % | 90,6 % |
| translation 8 px | 0,946 | 0,826 | 0,875 | 0,911 | 47,7 % | 8,5 % | 80,9 % |
| rotation 3° | 0,966 | 0,895 | 0,888 | 0,922 | 35,6 % | 7,6 % | 88,0 % |
| rotation 6° | 0,952 | 0,842 | 0,875 | 0,907 | 54,1 % | 7,1 % | 85,2 % |

Figures : [les perturbations](docs/figures/robustesse_perturbations.jpg), [moyennes et seuils](docs/figures/robustesse_moyennes.png), [pose et alignement](docs/figures/robustesse_alignement.png), [cartes de transistor et carpet](docs/figures/robustesse_exemples.jpg).

**Le seuil casse bien avant le classement.**
- **Un bruit à peine visible (σ = 0,02) fait rejeter 78 % des pièces saines à PatchCore au seuil A**, alors que son AUROC image ne perd que 4 points. Les pièces saines restent moins anormales que les défectueuses, mais toutes les distances augmentent : le score médian des pièces saines dépasse le seuil dans 12 catégories sur 15. Même effet, plus faible, avec l'éclairage latéral (40 %) ou une translation de 8 pixels (48 %).
- **PatchCore est le plus touché au seuil A** (78 %, contre 22 % pour PaDiM et 40 % pour STFPM), parce que sa marge est la plus faible : sur les images propres, le score médian des pièces saines est déjà à 0,89 fois le seuil (0,68 pour PaDiM, 0,48 pour STFPM).
- **Recalibrer suffit** : le seuil B, recalculé sur quelques dizaines de pièces saines par catégorie prises dans les nouvelles conditions, ramène les fausses alarmes de PatchCore entre 7 et 14 % sous toutes les perturbations. Le rappel suit alors l'AUROC (86,7 % à σ = 0,02).

**Chaque méthode a sa faiblesse.**
- **Le bruit nuit à toutes**, surtout sur les objets à grandes surfaces lisses : bottle perd 0,20 d'AUROC image avec PatchCore et 0,47 avec PaDiM dès σ = 0,02 ; screw perd 0,41 avec PatchCore à σ = 0,05. Sur une surface lisse, le bruit crée une texture jamais vue ; sur carpet ou leather, il se perd dans la texture.
- **STFPM ne supporte pas un changement d'éclairage sur les textures** : 0,971 → 0,655 d'AUROC image sous l'éclairage latéral (carpet −0,53, wood −0,54, tile −0,46). L'élève n'a appris à imiter le professeur que sous l'éclairage de l'entraînement. PatchCore et PaDiM, qui comparent directement des caractéristiques figées d'ImageNet, ne bougent pas quand on assombrit (× 0,8 : ±0,001) ; seul capsule souffre quand on éclaircit (−0,40 pour PatchCore), probablement parce que son fond clair sature.
- **PaDiM ne supporte pas un décalage de pose sur les objets alignés** (une gaussienne par position) : −0,36 d'AUROC image sur transistor, −0,25 sur toothbrush après une rotation de 6° ; −12 points en moyenne après une translation de 8 pixels, contre −4 pour PatchCore, qui compare chaque patch à tous les patchs sains quelle que soit leur position.
- **Le score d'alignement de la section 3.1 prédit mal la perte** (Spearman 0,26 pour PaDiM, nul pour les autres) : ce qui compte est de savoir si la transformation crée une image jamais vue. Bottle, ronde et vue de dessus, est très alignée mais ne perd rien à la rotation ; grid est peu alignée, mais ses lignes ont toujours la même orientation, et toutes les méthodes s'effondrent quand on la tourne (−0,28 à −0,40).
- **PatchCore reste le meilleur sous chaque perturbation** en AUROC image.

**Limites** : perturbations synthétiques (un vrai changement d'éclairage crée aussi des ombres et des reflets), appliquées seulement au test ; les bords complétés par symétrie après un décalage de pose ajoutent des taches que le modèle n'a jamais vues (bas de la carte de transistor), ce qui rend nos pertes de pose plutôt pessimistes.

### Déploiement (notebook 12)

**Protocole.** PatchCore est coupé en deux modules exportés en ONNX : **le réseau** (image 256 x 256 → vecteurs des 1 024 patchs ; 99 Mo, le même pour toutes les catégories) et **la comparaison à la banque** (vecteurs + banque → carte lissée et score ; 6 ko, la banque est une entrée). Pistes testées : ONNX Runtime au lieu de PyTorch, **quantification INT8** statique du réseau (calibrée sur 150 images saines, 10 par catégorie ; la comparaison reste en réels), coreset de **1 %** au lieu de 10 %, **ResNet-18** au lieu du Wide-ResNet-50. Précision sur les 15 catégories (GPU T4 de Colab pour PyTorch, CPU pour ONNX Runtime : 53 min) ; temps sur le CPU de Colab (Xeon, 2 threads), sur le GPU T4 et sur un portable de 2017 (Intel Core i7-7600U, 2 cœurs, 4 threads, notebook en mode `"temps"`). Une image à la fois, médiane de 30 passages. **Contrôles** : ONNX Runtime redonne les sorties de PyTorch (écart relatif de 7 x 10⁻⁷) ; le Wide-ResNet-50 avec 10 % retrouve exactement le notebook 07.

**Précision, moyenne des 15 catégories** ([`results/deploiement_precision.csv`](results/deploiement_precision.csv)) :

| Variante | AUROC image | AUROC pixel | PRO | Pire catégorie (AUROC image) |
|---|---:|---:|---:|---|
| Wide-ResNet-50, PyTorch ou ONNX FP32, 10 % (référence) | 0,984 | 0,981 | 0,932 | toothbrush 0,908 |
| Wide-ResNet-50, ONNX FP32, 1 % | 0,983 | 0,979 | 0,927 | toothbrush 0,903 |
| Wide-ResNet-50, ONNX INT8, 10 % | 0,976 | 0,980 | 0,930 | screw 0,866 |
| Wide-ResNet-50, ONNX INT8, 1 % | 0,974 | 0,978 | 0,926 | screw 0,819 |
| ResNet-18, ONNX FP32, 10 % | 0,980 | 0,978 | 0,928 | pill 0,941 |
| ResNet-18, ONNX FP32, 1 % | 0,978 | 0,974 | 0,917 | toothbrush 0,936 |
| ResNet-18, ONNX INT8, 1 % | 0,972 | 0,976 | 0,917 | screw 0,877 |

**Temps total par image sur CPU** (réseau + banque, ms, 1 thread / tous les threads ; [`results/deploiement_temps.csv`](results/deploiement_temps.csv), [`results/deploiement_temps_pc.csv`](results/deploiement_temps_pc.csv)) :

| Variante | Colab (Xeon) | Portable (i7-7600U) | Images par seconde (meilleur cas) |
|---|---:|---:|---:|
| Wide-ResNet-50, PyTorch, 10 % (référence) | 944 / 896 | 1 918 / 917 | 1,1 |
| Wide-ResNet-50, ONNX FP32, 10 % | 880 / 833 | 1 543 / 798 | 1,3 |
| Wide-ResNet-50, ONNX FP32, 1 % | 273 / 270 | 715 / 266 | 3,8 |
| Wide-ResNet-50, ONNX INT8, 1 % | 253 / 248 | 567 / 243 | 4,1 |
| ResNet-18, ONNX FP32, 1 % | 48 / 50 | 78 / 51 | 20,6 |
| ResNet-18, ONNX INT8, 1 % | 79 / 56 | 85 / 57 | 17,8 |

Sur le GPU T4 : 25 ms (FP32) et 13 ms (FP16) pour la référence, 2,5 ms pour le ResNet-18 avec 1 %. Tailles : réseau Wide-ResNet-50 99 Mo (25 Mo en INT8), ResNet-18 11 Mo (3 Mo) ; banque d'une catégorie 122 Mo (10 %) ou 12 Mo (1 %) avec le Wide-ResNet-50, 30 ou 3 Mo avec le ResNet-18.

Figures : [précision et temps sur Colab](docs/figures/deploiement.png), [temps sur le portable](docs/figures/deploiement_temps_pc.png).

**Ce qui coûte, et ce qui fait gagner.**
- **L'export ONNX ne change aucune mesure.** ONNX Runtime accélère le réseau de 1,3 fois (Colab) à 1,6 fois (portable), près de 2 fois pour le ResNet-18.
- **Avec 10 % de la banque, c'est la comparaison à la banque qui coûte le plus** : 600 à 950 ms, contre 200 à 600 ms pour le réseau sous ONNX Runtime. Comparer 1 024 patchs à 19 800 patchs de 1 536 dimensions fait 31 milliards de multiplications, plus que le réseau (12 milliards). **Le coreset de 1 % est le levier le plus fort** : temps total divisé par 3,2 sur Colab, pour 0,001 d'AUROC image.
- **La quantification INT8 a un coût caché** : 0,8 point d'AUROC image en moyenne, mais presque tout sur screw (−0,10, et −0,15 avec 1 %), dont les défauts, les plus petits de MVTec AD, ne donnent que de petites distances que l'arrondi en 8 bits brouille. Elle n'accélère que le gros réseau (−10 à −25 %) ; le ResNet-18 devient même plus lent.
- **Le ResNet-18 est presque aussi bon** (0,980 contre 0,984) pour 6,5 fois moins de calculs, et sa pire catégorie (0,941) est meilleure que celle du Wide-ResNet-50 (0,908).

**Faisabilité.**
- **Sur CPU, c'est faisable** : un portable de 2017 sans GPU inspecte 4 pièces par seconde avec le Wide-ResNet-50 (1 % + INT8, 0,974) ou 20 avec le ResNet-18 (1 % + FP32, 0,978), contre une seule avec la configuration de référence.
- **Sur un appareil embarqué**, nous n'avons pas pu mesurer (le mode `"temps"` du notebook est prêt pour cela). Estimation : le ResNet-18 avec 1 % demande environ 2,6 milliards de multiplications par image, qu'un cœur du portable fait en 78 ms ; un appareil 10 fois plus lent suivrait encore une ligne d'une pièce par seconde.
- **Recommandation** : ResNet-18 + coreset de 1 % + ONNX Runtime en réels de 32 bits (14 Mo par catégorie). Ajouter une pièce, c'est ajouter une banque de 3 Mo, sans réentraîner. INT8 seulement sur un matériel qui calcule en entiers, et après vérification catégorie par catégorie.
- **Limites** : temps sans prise de vue ni redimensionnement ; deux CPU seulement, avec des temps qui variaient jusqu'à un facteur 2 d'une série à l'autre sur le portable.

### Anomalies logiques : MVTec LOCO AD (notebook 13)

**Protocole.** MVTec LOCO AD (Bergmann et al., IJCV 2022) a 5 catégories (breakfast_box, juice_bottle, pushpins, screw_bag, splicing_connectors) et deux familles d'anomalies : **structurelles** (rayure, contamination, pièce cassée) et **logiques** (objet manquant ou en trop, mauvaise association, mauvaise position ; chaque patch pris seul est normal). Le notebook télécharge les 5,7 Go depuis le site de MVTec (licence CC BY-NC-SA 4.0). On compare PatchCore, PaDiM et STFPM (réglages des notebooks 03 à 05 ; STFPM réentraîné 100 époques, sans augmentation) à un **descripteur global** très simple (moyenne spatiale des couches 2, 3 et 4 du Wide-ResNet-50, distance à l'image d'entraînement la plus proche), seul ou additionné à PatchCore (scores centrés-réduits sur la validation). Mesures de l'outil officiel de LOCO, recodées d'après son code : AUROC image séparée pour les anomalies logiques et structurelles, et **sPRO** jusqu'à 5 % de faux positifs (chaque défaut est « trouvé » dès qu'une surface donnée est couverte). Différence : cartes et masques comparés en 256 x 256, et non à la taille d'origine. 37 min sur un T4, plus 3 min de téléchargement.

**Moyennes sur les 5 catégories** ([`results/loco.csv`](results/loco.csv) ; scores par image : [`results/loco_scores.csv`](results/loco_scores.csv)) :

| Méthode | AUROC MVTec AD | AUROC logique | AUROC structurel | sPRO logique | sPRO structurel | Fausses alarmes A | Rappel A logique | Rappel A structurel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PatchCore | 0,984 | 0,780 | **0,896** | **0,560** | **0,719** | 4,2 % | 45,0 % | **62,9 %** |
| PaDiM | 0,945 | 0,688 | 0,770 | 0,559 | 0,613 | 6,7 % | 33,8 % | 34,1 % |
| STFPM | 0,912 | 0,678 | 0,814 | 0,506 | 0,686 | 6,0 % | 31,8 % | 48,5 % |
| Global | — | 0,776 | 0,739 | — | — | 8,1 % | 51,9 % | 32,3 % |
| PatchCore + global | — | **0,824** | 0,883 | — | — | 5,3 % | **52,6 %** | 58,5 % |

**AUROC logique par catégorie :**

| Catégorie | PatchCore | PaDiM | STFPM | Global | PatchCore + global |
|---|---:|---:|---:|---:|---:|
| breakfast_box | 0,873 | 0,734 | 0,659 | 0,912 | **0,931** |
| juice_bottle | 0,916 | 0,906 | 0,888 | 0,965 | **0,979** |
| pushpins | 0,692 | 0,534 | 0,624 | 0,604 | **0,705** |
| screw_bag | **0,598** | 0,553 | 0,554 | 0,552 | 0,597 |
| splicing_connectors | 0,821 | 0,712 | 0,667 | 0,847 | **0,907** |

Figures : [exemples](docs/figures/loco_exemples.jpg), [résultats](docs/figures/loco_resultats.png), [cartes de PatchCore](docs/figures/loco_cartes.jpg), [local contre global](docs/figures/loco_local_global.png).

**Les méthodes par patchs ne suffisent pas.**
- **Toutes perdent beaucoup par rapport à MVTec AD** : 20 à 26 points d'AUROC sur les anomalies logiques, 9 à 18 points sur les structurelles. LOCO est plus dur même pour les défauts « classiques » : grandes images (de 800 x 1 600 à 1 700 x 1 000 pixels) réduites en 256 x 256, scènes plus variées.
- **Ce qu'elles voient d'une anomalie logique dépend de sa trace locale.** Les étiquettes absentes de juice_bottle allument la carte exactement là où elles manquent (1,49 fois le seuil A) ; les compartiments échangés de breakfast_box sont vus (1,29), car les céréales touchent une paroi qu'elles ne touchent jamais. Une punaise en trop (0,92) ou une vis trop longue (0,85) ne le sont pas : chaque morceau est normal.
- **Les règles de comptage restent hors de portée** : sur screw_bag (une vis longue, une vis courte, deux écrous, deux rondelles, en vrac dans un sachet), toutes les méthodes sont proches du hasard (0,55 à 0,60).
- **Au seuil A**, PatchCore n'attrape que 45 % des anomalies logiques et 63 % des structurelles (96 % des défauts de MVTec AD).

**Un peu de contexte global aide beaucoup.**
- **Le descripteur global, quelques lignes de code, fait jeu égal avec PatchCore sur les anomalies logiques** (0,776 contre 0,780), mais il est faible sur les structurelles (0,739) : une moyenne sur toute l'image dilue un petit défaut.
- **Les deux ne ratent pas les mêmes images.** Au seuil A, sur 561 anomalies logiques, 99 ne sont vues que par le global et 55 que par PatchCore ; sur 432 structurelles, 149 ne sont vues que par PatchCore et 17 que par le global. Quelques anomalies logiques de pushpins et splicing_connectors ont un score global de 26 à 29 écarts-types et un score PatchCore normal.
- **Leur somme est la meilleure méthode** : 0,824 sur les logiques (+4,4 points), 0,883 sur les structurelles (−1,3), sans réglage sur le test. Elle rejette 292 anomalies logiques sur 561 pour 32 fausses alarmes sur 575 images saines ; rejeter dès que l'un des deux scores dépasse son seuil en attraperait 349, mais avec 67 fausses alarmes. C'est l'idée de la méthode proposée avec LOCO (GCAD : une branche locale et une branche globale), ici sous sa forme la plus simple.

### Ce que nous retenons de la section 3.6

- **PatchCore reste le bon choix, et il est déployable.** Il marche dès une image saine (0,851 d'AUROC image ; 0,944 avec 10 images et les augmentations, autant que PaDiM avec toutes les images), il reste le meilleur sous chaque perturbation, et il inspecte 4 pièces par seconde sur un portable sans GPU (20 avec un ResNet-18, pour 0,978).
- **En production, le point faible est le seuil, pas le modèle.** Un changement de prise de vue, même faible, décale tous les scores : un bruit à peine visible fait rejeter 78 % des pièces saines. Il faut recalibrer le seuil sur quelques dizaines de pièces saines après tout changement, et surveiller le score médian des pièces saines pour détecter une dérive.
- **Le coût de PatchCore est surtout dans la banque** : un coreset de 1 % divise le temps total par 2 à 3 pour une perte négligeable, bien plus que l'export ONNX ou la quantification.
- **screw est le point faible de toutes les extensions** : sous le hasard avec une seule image (0,45), −0,41 d'AUROC image avec du bruit, −0,10 avec la quantification INT8. Une pose libre et les plus petits défauts du dataset laissent très peu de marge.
- **Les anomalies logiques demandent une vue globale.** Sur LOCO, les méthodes par patchs perdent 20 à 26 points d'AUROC sur ces anomalies ; un simple descripteur global ajouté à PatchCore en regagne 4,4, mais les règles de comptage (screw_bag) restent hors de portée. Ce serait la prochaine étape, avec une vraie branche globale comme celle de la méthode GCAD.
- **Pour la démo**, ces résultats désignent PatchCore avec un coreset de 1 %, exécuté par ONNX Runtime sur CPU, avec un seuil par catégorie choisi sur la validation (seuil A) et recalibrable.

## Démo (dossier `demo/`)

### Ce que nous avons fait

L'énoncé demande un petit outil qui prend une image et affiche un score et une carte d'anomalie. Nous l'avons fait avec Gradio (`python demo/app.py`, puis http://127.0.0.1:7860), dans la configuration que la section 3.6 recommande pour un déploiement :

- **Modèle** : PatchCore avec un ResNet-18 (couches 2 et 3) et un coreset de 1 %, exécuté par ONNX Runtime sur CPU. La démo ne charge ni PyTorch ni le dataset : deux modèles ONNX (le réseau, puis la comparaison à la banque, comme au notebook 12), une banque par catégorie et un fichier de configuration.
- **Décision** : seuil A de chaque catégorie, choisi sur la validation seule (notebook 07). Le seuil est réglable à la main et se recalibre sur quelques pièces saines.
- **Affichage** : verdict (pièce saine ou défectueuse), score rapporté au seuil, carte d'anomalie superposée à l'image avec la même échelle de couleurs que les figures du notebook 08 (carte divisée par le seuil, de 0,5 en bleu à 1,5 en rouge), zones au-dessus du seuil, position du score parmi les scores sains de validation et les défauts du test, temps de calcul.
- **Exemples** : 34 images du test. Pour chaque catégorie, l'image saine et l'image défectueuse de **score médian** (des cas typiques, pas les plus faciles) ; en plus, les deux fausses alarmes les plus nettes et les deux défauts les plus manqués au seuil A, pris dans des catégories différentes.
- **Onglets en plus**, qui rejouent la section 3.6 :
  - perturbations du notebook 11 (bruit, luminosité, éclairage latéral, translation, rotation) appliquées à l'image inspectée ;
  - **recalibration** : seuil A recalculé sur des images saines prises dans de nouvelles conditions (ou perturbées pour simuler un changement), puis retour à l'inspection avec ce seuil et la même perturbation ;
  - **nouvelle pièce** apprise sur 2 à 10 images saines (few-shot, notebook 10) : banque sans coreset, miroirs et quarts de tour en option, seuil A tiré d'une validation croisée (chaque image comparée à la banque des autres).

**Préparation** (`demo/preparer.py`). Pour chaque catégorie :
- vecteurs des images d'entraînement calculés par le modèle ONNX lui-même (la banque est faite par le programme qui servira) ;
- coreset k-centres glouton de 1 %, avec le même code et la même graine qu'aux notebooks 04, 09 et 12 ;
- banque stockée en réels de 16 bits ;
- seuil A sur la validation, puis mesures sur le test.

Exécuté sur le CPU de Colab (2 cœurs, sans GPU) : 19 min pour les 15 catégories. Les fichiers versionnés pèsent 24,6 Mo :
- 15 banques (19,5 Mo), de 491 patchs pour toothbrush à 3 194 pour hazelnut ;
- la configuration (0,1 Mo) ;
- 54 images en 256 x 256 (5,0 Mo) : les 34 exemples, plus deux lots de 10 images saines de validation (bottle et carpet) pour les onglets de recalibration et few-shot.

Les modèles ONNX (11 Mo) ne sont pas versionnés : la démo les exporte au premier lancement, en quelques secondes.

### Contrôles

- **Même modèle qu'au notebook 12** : AUROC image identique à 10⁻⁴ près sur 14 catégories. Carpet donne 0,9819 contre 0,9823, sans doute parce que la banque est construite ici sur les vecteurs d'ONNX Runtime et non sur ceux de PyTorch : le coreset glouton peut alors garder d'autres patchs. AUROC pixel identique à 5·10⁻⁵ près.
- **Stockage en 16 bits** : les scores du test changent au plus de 8,7·10⁻⁵ en relatif (grid).
- **Sur le PC** : la démo réexporte les modèles ONNX avec la version locale de PyTorch (écart à PyTorch : 8,5·10⁻⁷ sur les vecteurs, 1,0·10⁻⁷ sur le score). `python demo/app.py --verifier` retrouve le score de préparation des 34 exemples à 3,7·10⁻⁶ près en relatif, avec les mêmes décisions.

### Résultats

Au seuil A, sur le test de MVTec AD ([`demo/modele/config.json`](demo/modele/config.json)) :

| Catégorie | Type | Banque (patchs) | Seuil A | Fausses alarmes prévues | Fausses alarmes mesurées (saines du test) | Rappel (défectueuses du test) | AUROC image | AUROC pixel |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bottle | objet | 1 710 | 1,567 | 4,7 % | 0,0 % (20) | 100,0 % (63) | 1,000 | 0,983 |
| cable | objet | 1 832 | 2,503 | 4,3 % | 3,4 % (58) | 93,5 % (92) | 0,993 | 0,982 |
| capsule | objet | 1 792 | 1,404 | 4,4 % | 0,0 % (23) | 82,6 % (109) | 0,981 | 0,987 |
| carpet | texture | 2 293 | 1,284 | 3,5 % | 39,3 % (28) | 97,8 % (89) | 0,982 | 0,989 |
| grid | texture | 2 160 | 1,690 | 3,7 % | 4,8 % (21) | 93,0 % (57) | 0,951 | 0,962 |
| hazelnut | objet | 3 194 | 2,349 | 5,0 % | 2,5 % (40) | 100,0 % (70) | 1,000 | 0,987 |
| leather | texture | 2 007 | 1,246 | 4,0 % | 15,6 % (32) | 100,0 % (92) | 1,000 | 0,992 |
| metal_nut | objet | 1 802 | 2,048 | 4,4 % | 13,6 % (22) | 100,0 % (93) | 0,998 | 0,982 |
| pill | objet | 2 181 | 1,998 | 3,6 % | 0,0 % (26) | 64,5 % (141) | 0,945 | 0,974 |
| screw | objet | 2 621 | 1,704 | 4,6 % | 4,9 % (41) | 80,7 % (119) | 0,938 | 0,987 |
| tile | texture | 1 884 | 1,733 | 4,3 % | 9,1 % (33) | 100,0 % (84) | 0,998 | 0,944 |
| toothbrush | objet | 491 | 1,877 | 7,7 % | 25,0 % (12) | 96,7 % (30) | 0,936 | 0,989 |
| transistor | objet | 1 740 | 2,097 | 4,5 % | 5,0 % (60) | 95,0 % (40) | 0,988 | 0,944 |
| wood | texture | 2 017 | 1,657 | 3,9 % | 26,3 % (19) | 100,0 % (60) | 0,993 | 0,928 |
| zipper | objet | 1 966 | 1,353 | 4,1 % | 6,2 % (32) | 98,3 % (119) | 0,964 | 0,986 |
| **Moyenne** | | | | 4,5 % | 10,4 % | 93,5 % | 0,978 | 0,974 |

- **Mêmes tendances que la configuration de référence** (Wide-ResNet-50, coreset de 10 %), qui donnait en 3.4 13,9 % de fausses alarmes et 95,6 % de rappel en moyenne :
  - le ResNet-18 rejette moins de textures saines (wood 26 % contre 42 %, grid 5 % contre 19 %) ;
  - il manque plus de petits défauts : pill 64,5 % de rappel contre 81,6 %, screw 80,7 % contre 87,4 %, capsule 82,6 % contre 87,2 %.
- **Le décalage des textures reste** : 39 % de fausses alarmes sur carpet, 26 % sur wood et 16 % sur leather, pour 3,5 à 4 % prévues.
- **Temps sur le portable** (CPU, ONNX Runtime) : 58 ms par image pour bottle (réseau 36 ms, comparaison à la banque 21 ms), soit 17 images par seconde. L'interface affiche 70 à 100 ms selon la catégorie et la charge du PC.

### Ce que montre la démo

**Cas typiques.** Les 15 images saines de score médian sont acceptées et les 15 images défectueuses de score médian sont rejetées. La marge est souvent faible :
- les pièces saines sont entre 0,80 fois le seuil (capsule) et 0,99 fois (carpet) ;
- les défauts sont entre 1,04 fois (pill, crack) et 2,04 fois (bottle).

**Erreurs.** Les quatre erreurs proposées s'expliquent avec la carte :
- **les deux fausses alarmes sont les particules déjà trouvées en 3.3.** Sur zipper 021 (1,37 fois le seuil), la carte ne s'allume que sur la peluche (2 % de l'image) ; sur toothbrush 006 (1,22 fois), que sur la fibre posée à côté de la brosse (0,8 %). Le modèle a raison localement ; c'est l'étiquette « saine » qui se discute.
- **les deux défauts manqués ne laissent presque rien sur la carte.** La rayure de capsule 017 (0,81 fois le seuil) ne ressort pas, et le maximum est dans le fond. La tache de couleur de pill 000 (0,84 fois) se perd parmi les points rouges que portent toutes les pilules saines.

**Recalibration** (lot de 10 images saines de validation, bruit gaussien ajouté ; scores des cas typiques du test, avant et après recalibration) :

| Catégorie | Bruit (écart-type) | Score sain médian du lot | Rejetées au seuil A | Seuil recalibré | Pièce saine typique | Défaut typique |
|---|---:|---:|---:|---:|---|---|
| bottle (seuil A 1,567) | 0 | 1,286 | 0 / 10 | 1,515 | 1,317 : acceptée, puis acceptée | 3,201 : rejeté |
| | 0,02 | 1,703 | 9 / 10 | 1,750 | 1,587 : **rejetée, puis acceptée** | 3,175 : rejeté |
| | 0,05 | 2,256 | 10 / 10 | 2,361 | 2,158 : **rejetée, puis acceptée** | 3,281 : rejeté |
| carpet (seuil A 1,284) | 0 | 1,144 | 0 / 10 | 1,196 | 1,274 : acceptée, puis **rejetée** | 1,965 : rejeté |
| | 0,02 | 1,150 | 0 / 10 | 1,214 | 1,260 : acceptée, puis **rejetée** | 2,019 : rejeté |
| | 0,05 | 1,287 | 5 / 10 | 1,334 | 1,324 : **rejetée, puis acceptée** | 2,021 : rejeté |

- **Sur bottle, un bruit à peine visible fait rejeter 9 pièces saines sur 10** (comme au notebook 11). Recalibrer sur 10 pièces saines bruitées remet la pièce saine typique sous le seuil, et le défaut typique reste rejeté avec une large marge (1,8 fois le nouveau seuil avec un écart-type de 0,02, 1,4 fois avec 0,05).
- **Carpet résiste mieux au bruit** : avec un écart-type de 0,02, le score médian ne bouge presque pas, car le tissage cache le bruit.
- **Avec 10 images, le seuil recalibré est le plus haut des 10 scores** (avec moins de 19 images, la règle du seuil A prend le maximum). Sur carpet sans bruit, il descend sous le seuil A (1,196 contre 1,284) et rejette la pièce saine typique du test, dont les images saines sont décalées (section 3.4). Il faut 20 images ou plus pour viser 5 % de fausses alarmes, et davantage pour un seuil stable.

**Nouvelle pièce (few-shot)**. Banque construite à partir du lot de validation, testée sur les cas typiques du test (A = acceptée, R = rejetée) :

| Pièce | Images | Miroirs et quarts de tour | Patchs | Seuil | Construction | Inspection | Saine typique | Défaut typique |
|---|---:|---|---:|---:|---:|---:|---|---|
| bottle | 2 | non | 2 048 | 1,729 | 0,1 s | 63 ms | 1,680 A | 3,506 R |
| | 2 | oui | 16 384 | 1,566 | 0,8 s | 207 ms | **1,596 R** | 3,307 R |
| | 5 | non | 5 120 | 2,767 | 0,7 s | 97 ms | 1,310 A | 3,267 R |
| | 5 | oui | 40 960 | 2,740 | 3,1 s | 431 ms | 1,291 A | 3,250 R |
| | 10 | non | 10 240 | 2,644 | 1,4 s | 156 ms | 1,303 A | 3,244 R |
| | 10 | oui | 81 920 | 2,558 | 10,4 s | 815 ms | 1,232 A | 3,179 R |
| carpet | 2 | non | 2 048 | 1,398 | 0,1 s | 64 ms | 1,375 A | 2,104 R |
| | 2 | oui | 16 384 | 1,145 | 0,8 s | 200 ms | 1,140 A | 2,027 R |
| | 5 | non | 5 120 | 1,289 | 0,5 s | 96 ms | 1,257 A | 2,066 R |
| | 5 | oui | 40 960 | 1,115 | 3,2 s | 446 ms | **1,120 R** | 1,987 R |
| | 10 | non | 10 240 | 1,235 | 1,4 s | 154 ms | 1,233 A | 2,005 R |
| | 10 | oui | 81 920 | 1,147 | 10,8 s | 863 ms | 1,083 A | 1,975 R |

- **La banque apprend vite** : dès 2 images, le défaut typique est rejeté avec une large marge (2,0 fois le seuil sur bottle, 1,5 fois sur carpet), en moins d'une seconde.
- **C'est le seuil qui est fragile.** Avec 10 images ou moins, le seuil est le plus haut des scores de validation croisée : une seule image atypique le fixe.
  - Sur bottle, la 5e image du lot obtient 2,77 contre la banque des 4 autres (1,52 contre la banque complète). Avec 5 ou 10 images, le seuil monte donc à 2,6-2,8, deux fois le score d'une pièce saine : les défauts typiques restent au-dessus, mais un défaut faible serait manqué.
  - À l'inverse, avec 2 images et les augmentations, le seuil est trop bas, et la pièce saine typique est rejetée de peu.
- **Sans coreset, les augmentations coûtent cher** : 8 versions de chaque image, donc une banque 8 fois plus grosse, et 0,8 s par inspection avec 10 images. Au-delà de quelques images, il faudrait remettre un coreset.

### Limites

- **La démo ne corrige pas le décalage des textures** (section 3.4) : au seuil A, elle rejette 39 % des tapis sains et 26 % des bois sains du test. Elle le montre, et l'onglet de recalibration permet de le corriger avec des images saines de la vraie ligne.
- **Le ResNet-18 manque plus de petits défauts** que la configuration de référence (pill, screw, capsule). Pour ces catégories, un Wide-ResNet-50 serait plus sûr, mais environ 5 fois plus lent (section 3.6).
- **L'image doit être prise comme celles de MVTec AD** : même cadrage, même pose, même fond. Elle est réduite en 256 x 256 sans recadrage. Une photo quelconque donne un score sans signification, puisque le modèle ne connaît que les pièces saines de la catégorie choisie.
- **Les seuils tirés de 10 images ou moins sont instables**, en recalibration comme en few-shot. La démo l'indique, et conseille de recalibrer sur 20 images ou plus.
- **Temps mesurés sur un seul portable**, sans la prise de vue.

---

## Références

- P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, C. Steger. *The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.* International Journal of Computer Vision, 129(4):1038–1059, 2021. DOI 10.1007/s11263-020-01400-4.
- P. Bergmann, M. Fauser, D. Sattlegger, C. Steger. *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.* CVPR 2019.
- P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, C. Steger. *Beyond Dents and Scratches: Logical Constraints in Unsupervised Anomaly Detection and Localization* (MVTec LOCO AD, méthode GCAD). International Journal of Computer Vision, 130(4):947–969, 2022. DOI 10.1007/s11263-022-01578-9.
- T. Defard, A. Setkaluri, A. Loesch, R. Audigier. *PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization.* ICPR Workshops, 2021.
- K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, P. Gehler. *Towards Total Recall in Industrial Anomaly Detection* (PatchCore). CVPR 2022.
- G. Wang, S. Han, E. Ding, D. Huang. *Student-Teacher Feature Pyramid Matching for Anomaly Detection.* BMVC 2021.
- S. Akcay, D. Ameln, A. Vaidya, B. Lakshmanan, N. Ahuja, U. Genc. *Anomalib: A Deep Learning Library for Anomaly Detection.* ICIP 2022.
- A. N. Angelopoulos, S. Bates. *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification.* arXiv:2107.07511, 2021. (Règle du seuil A.)
