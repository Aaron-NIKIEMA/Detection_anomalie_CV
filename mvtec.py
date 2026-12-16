"""Code commun à tous les notebooks du projet : chargement de MVTec AD.

On ne met ici que ce qui doit être identique dans tous les notebooks :
- la liste des catégories ;
- le découpage train / validation / test ;
- la lecture d'une image et de son masque ;
- les augmentations sans risque pour chaque catégorie.

Le code des méthodes (autoencodeur, PaDiM, PatchCore, STFPM) reste dans les notebooks.
"""
import random
from pathlib import Path

import numpy as np
from PIL import Image

TEXTURES = ["carpet", "grid", "leather", "tile", "wood"]
OBJECTS = ["bottle", "cable", "capsule", "hazelnut", "metal_nut",
           "pill", "screw", "toothbrush", "transistor", "zipper"]
CATEGORIES = sorted(TEXTURES + OBJECTS)

# Tableaux de résultats versionnés avec le code (scores d'alignement, AUROC de chaque méthode),
# pour que chaque notebook puisse comparer ses résultats aux précédents.
RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Copie de MVTec AD publiée sur Kaggle par un utilisateur : mêmes dossiers, même readme
# et même licence que la version de MVTec. Les 15 catégories sont à la racine.
KAGGLE_DATASET = "ipythonx/mvtec-ad"

# Une image saine du train sur cinq est gardée pour la validation.
# La validation sert à régler les méthodes ; le test ne sert qu'à la mesure finale.
VAL_EVERY = 5

# Augmentations sans risque, catégorie par catégorie.
# Règle : une transformation n'est permise que si l'image obtenue montre encore une pièce saine.
# Dans le doute, on n'augmente pas.
AUGMENTATIONS = {
    # Textures : motif répétitif, sans haut ni bas.
    "carpet": ["hflip", "vflip", "rot90"],
    "grid": ["hflip", "vflip", "rot90"],
    "leather": ["hflip", "vflip", "rot90"],
    "tile": ["hflip", "vflip", "rot90"],
    "wood": ["hflip", "vflip"],        # pas de rotation : les veines du bois sont verticales
    # Objets ronds vus de dessus, ou déjà photographiés dans tous les sens.
    "bottle": ["hflip", "vflip", "rot90"],
    "hazelnut": ["hflip", "vflip", "rot90"],
    # Objets déjà tournés au hasard, mais un miroir crée un défaut.
    "metal_nut": ["rot90"],    # miroir = silhouette d'un écrou retourné, c'est le défaut "flip"
    "screw": ["rot90"],        # miroir = filetage dans l'autre sens
    # Objets toujours posés de la même façon.
    "cable": [],         # miroir = ordre des couleurs jamais vu sur un câble sain (voir le défaut "cable_swap")
    "capsule": [],       # texte "500" imprimé
    "pill": [],          # texte "FF" imprimé
    "toothbrush": [],
    "transistor": [],    # une rotation crée le défaut "misplaced"
    "zipper": [],
}


def download():
    """Donne accès à MVTec AD et renvoie le dossier qui contient les 15 catégories.

    Le dataset vient de Kaggle (copie fidèle de la version de MVTec, voir KAGGLE_DATASET) :
    - sur Kaggle, il est rattaché au notebook sans rien copier : quelques secondes ;
    - ailleurs (Colab, PC), il est téléchargé une seule fois (environ 5 Go), puis gardé en cache.
    """
    import kagglehub
    return Path(kagglehub.dataset_download(KAGGLE_DATASET))


def output_dir(*parts):
    """Dossier où écrire les résultats (créé au besoin).

    Sur Kaggle : /kaggle/working, que Kaggle garde après l'exécution.
    En local : le dossier outputs/ du dépôt.
    """
    if Path("/kaggle/working").exists():
        base = Path("/kaggle/working")
    else:
        base = Path(__file__).resolve().parent / "outputs"
    folder = base.joinpath(*parts)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def list_samples(root, category, split):
    """Liste les images d'une catégorie pour split = "train", "val" ou "test".

    Chaque image est décrite par un dictionnaire :
    path (chemin de l'image), label (0 = saine, 1 = défectueuse),
    defect (type de défaut, "good" si saine), mask_path (None si saine).
    """
    folder = Path(root) / category

    if split in ("train", "val"):
        files = sorted((folder / "train" / "good").glob("*.png"))
        if split == "val":
            files = files[::VAL_EVERY]
        else:
            files = [f for i, f in enumerate(files) if i % VAL_EVERY != 0]
        return [{"path": str(f), "label": 0, "defect": "good", "mask_path": None} for f in files]

    if split == "test":
        samples = []
        for defect_folder in sorted((folder / "test").iterdir()):
            defect = defect_folder.name
            for f in sorted(defect_folder.glob("*.png")):
                if defect == "good":
                    samples.append({"path": str(f), "label": 0, "defect": "good", "mask_path": None})
                else:
                    mask = folder / "ground_truth" / defect / f"{f.stem}_mask.png"
                    samples.append({"path": str(f), "label": 1, "defect": defect, "mask_path": str(mask)})
        return samples

    raise ValueError(f'split doit valoir "train", "val" ou "test", pas "{split}"')


def load_image(path, size):
    """Lit une image, la passe en couleur et la met à la taille size x size.

    Renvoie un tableau size x size x 3 de valeurs entre 0 et 1.
    grid, screw et zipper sont en niveaux de gris : convert("RGB") recopie
    le canal trois fois, car les réseaux pré-entraînés attendent trois canaux.
    """
    image = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


def load_mask(mask_path, size):
    """Lit un masque de défaut (1 sur le défaut, 0 ailleurs) à la taille size x size.

    Une image saine n'a pas de masque : on renvoie un masque vide.
    """
    if mask_path is None:
        return np.zeros((size, size), dtype=np.float32)
    mask = Image.open(mask_path).convert("L").resize((size, size), Image.NEAREST)
    return (np.asarray(mask) > 127).astype(np.float32)


def augment(image, category):
    """Applique au hasard les augmentations permises pour la catégorie."""
    allowed = AUGMENTATIONS[category]
    if "hflip" in allowed and random.random() < 0.5:
        image = image[:, ::-1]                              # miroir gauche-droite
    if "vflip" in allowed and random.random() < 0.5:
        image = image[::-1, :]                              # miroir haut-bas
    if "rot90" in allowed:
        image = np.rot90(image, k=random.randint(0, 3))     # 0, 90, 180 ou 270 degrés
    return image


class MVTecDataset:
    """Les images d'une catégorie, prêtes pour un DataLoader PyTorch.

    Chaque élément est un dictionnaire :
    image  : tableau 3 x size x size, valeurs entre 0 et 1 ;
    mask   : tableau 1 x size x size, 1 sur le défaut ;
    label, defect, path : comme dans list_samples.

    Pas besoin d'hériter de torch.utils.data.Dataset : un DataLoader accepte tout
    objet qui a __len__ et __getitem__, et transforme les tableaux numpy en tenseurs.
    Pour entraîner sur moins d'images (few-shot), il suffit de raccourcir self.samples.

    Les images sont gardées en mémoire après leur première lecture : lire et réduire
    une image de 1024 x 1024 est lent, et un entraînement relit chaque image à chaque époque.
    """

    def __init__(self, root, category, split, size=256, augment=False):
        self.root = Path(root)
        self.category = category
        self.size = size
        self.augment = augment
        self.samples = list_samples(root, category, split)
        self.cache = {}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        sample = self.samples[i]
        if i not in self.cache:
            self.cache[i] = (load_image(sample["path"], self.size), load_mask(sample["mask_path"], self.size))
        image, mask = self.cache[i]
        if self.augment:
            image = augment(image, self.category)
        return {
            "image": image.transpose(2, 0, 1).copy(),   # H x W x 3 -> 3 x H x W, l'ordre de PyTorch
            "mask": mask[None],                         # ajoute l'axe du canal : 1 x H x W
            "label": sample["label"],
            "defect": sample["defect"],
            "path": sample["path"],
        }


def save_predictions(method, category, test_set, scores, maps, val_scores):
    """Enregistre les prédictions d'une méthode sur une catégorie, pour l'évaluation (section 3.4).

    Fichier écrit : predictions/<method>/<category>.npz, dans output_dir(). Il contient :
    scores     (N,)       score d'anomalie de chaque image de test (plus grand = plus anormal) ;
    maps       (N, H, W)  carte d'anomalie de chaque image de test ;
    labels     (N,)       0 = saine, 1 = défectueuse ;
    masks      (N, H, W)  vérité terrain au pixel (True sur le défaut) ;
    defects    (N,)       type de défaut ("good" si saine) ;
    paths      (N,)       chemin de l'image, relatif au dossier du dataset
                          (par exemple bottle/test/good/000.png) : mvtec.download() / path ;
    val_scores (M,)       scores des images de validation, toutes saines : ils permettent
                          de choisir un seuil sans regarder le test.
    """
    samples = test_set.samples
    path = output_dir("predictions", method) / f"{category}.npz"
    np.savez_compressed(
        path,
        scores=np.asarray(scores, dtype=np.float32),
        maps=np.asarray(maps, dtype=np.float16),   # float16 : fichier deux fois plus léger
        labels=np.array([s["label"] for s in samples]),
        masks=np.stack([load_mask(s["mask_path"], test_set.size) > 0 for s in samples]),
        defects=np.array([s["defect"] for s in samples]),
        paths=np.array([str(Path(s["path"]).relative_to(test_set.root)) for s in samples]),
        val_scores=np.asarray(val_scores, dtype=np.float32),
    )
    return path


def load_predictions(method, category, folder=None):
    """Relit les prédictions écrites par save_predictions, sous forme de dictionnaire.

    folder : dossier qui contient predictions/ ; par défaut, output_dir().
    Sur Kaggle, pour lire la sortie d'un autre notebook, passer son dossier dans /kaggle/input.
    """
    folder = Path(folder) / "predictions" if folder else output_dir("predictions")
    data = np.load(folder / method / f"{category}.npz")
    pred = {key: data[key] for key in data.files}
    # chemins relatifs au dossier du dataset (les premiers fichiers contenaient des chemins absolus)
    pred["paths"] = np.array([str(Path(*Path(str(path)).parts[-4:])) for path in pred["paths"]])
    return pred


def quick_auroc(pred):
    """AUROC image et AUROC pixel, pour un premier contrôle d'une méthode.

    L'évaluation complète (score PRO, choix du seuil) est faite en section 3.4.
    """
    from sklearn.metrics import roc_auc_score
    image = roc_auc_score(pred["labels"], pred["scores"])
    pixel = roc_auc_score(pred["masks"].ravel(), pred["maps"].astype(np.float32).ravel())
    return image, pixel
