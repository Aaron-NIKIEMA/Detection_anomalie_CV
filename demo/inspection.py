"""Cœur de la démo : PatchCore exécuté par ONNX Runtime, sans PyTorch.

Deux modèles ONNX, comme au notebook 12 :
- reseau.onnx : image 256 x 256 (valeurs entre 0 et 1) -> vecteurs des 1 024 patchs
  (couches 2 et 3 du ResNet-18, voisinage 3 x 3), le même pour toutes les catégories ;
- comparaison.onnx : vecteurs des patchs + banque d'une catégorie -> carte d'anomalie
  (distance au plus proche patch sain, agrandie en 256 x 256 puis lissée) et score (maximum de la carte).

Les banques (coreset de 1 % des patchs sains), les seuils et les mesures sont écrits par preparer.py.
Les deux fichiers ONNX ne sont pas versionnés : s'ils manquent, ils sont refaits avec PyTorch au premier lancement.
"""
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "modele"
EXAMPLES_DIR = HERE / "exemples"
SIZE = 256                 # taille des images vues par le modèle (notebooks 03 à 13)
ALPHA = 0.05               # seuil A : 5 % de fausses alarmes au plus (notebook 07)
ONNX_BATCH = 8             # images par passage dans le réseau


def load_image(source, size=SIZE):
    """Comme mvtec.load_image : image en couleur, size x size (bilinéaire), valeurs entre 0 et 1.

    source : chemin d'un fichier, image PIL ou tableau (H, W, 3) d'entiers de 0 à 255.
    """
    if isinstance(source, (str, Path)):
        image = Image.open(source)
    elif isinstance(source, np.ndarray):
        image = Image.fromarray(source)
    else:
        image = source
    image = image.convert("RGB").resize((size, size), Image.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


def threshold_a(scores, alpha=ALPHA):
    """Seuil A (notebook 07) : k-ième plus haut score de pièces saines, k = max(1, floor(alpha (M + 1))).

    Renvoie le seuil, k et le taux de fausses alarmes prévu k / (M + 1).
    """
    scores = np.asarray(scores, dtype=np.float64)
    k = max(1, int(np.floor(alpha * (len(scores) + 1))))
    return float(np.sort(scores)[::-1][k - 1]), k, k / (len(scores) + 1)


def session(path, threads=None):
    """Session ONNX Runtime sur CPU, toutes optimisations du graphe activées."""
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class PatchCoreONNX:
    """Les deux modèles ONNX de PatchCore : vecteurs des patchs, puis comparaison à une banque."""

    def __init__(self, model_dir=MODEL_DIR, backbone="resnet18", threads=None):
        self.model_dir = Path(model_dir)
        network_path, scorer_path = self.model_dir / "reseau.onnx", self.model_dir / "comparaison.onnx"
        if not (network_path.exists() and scorer_path.exists()):
            print("Modèles ONNX absents : export depuis PyTorch (une seule fois, quelques secondes)...")
            from preparer import export_onnx
            export_onnx(backbone, self.model_dir)
        self.network = session(network_path, threads)
        self.scorer = session(scorer_path, threads)

    def embed(self, images):
        """Images (N, SIZE, SIZE, 3) entre 0 et 1 -> vecteurs des patchs (N, 1 024, d)."""
        images = np.ascontiguousarray(np.asarray(images, dtype=np.float32).transpose(0, 3, 1, 2))
        return np.concatenate([self.network.run(None, {"image": images[s:s + ONNX_BATCH]})[0]
                               for s in range(0, len(images), ONNX_BATCH)])

    def score(self, patches, bank):
        """Vecteurs d'une image (1 024, d) et banque (m, d) -> carte SIZE x SIZE et score de l'image."""
        anomaly_map, score = self.scorer.run(None, {"patchs": patches[None].astype(np.float32), "banque": bank})
        return anomaly_map, float(score)

    def scores(self, images, bank):
        """Scores d'un lot d'images (N, SIZE, SIZE, 3) contre une banque."""
        return np.array([self.score(p, bank)[1] for p in self.embed(images)])

    def build_bank(self, images, mirrors=False, quarter_turns=False, progress=None):
        """Banque d'une nouvelle pièce à partir de quelques images saines (few-shot, notebook 10).

        Comme au notebook 10, on garde tous les patchs (pas de coreset) et, si on le demande, les copies
        de chaque image par miroirs et quarts de tour (seulement si la pièce saine reste saine ainsi : section 3.1).
        Le seuil vient d'une validation croisée « une image laissée de côté » : chaque image est comparée
        à la banque des autres, et le seuil A est calculé sur ces scores (il faut au moins 2 images).
        Renvoie la banque (n, d) et les scores des images laissées de côté.
        """
        options = distinct_transforms(mirrors, quarter_turns)
        per_image = []
        for i, image in enumerate(images):
            vectors = self.embed(np.stack([transform(image, *option) for option in options]))
            n_patches = vectors.shape[1]
            per_image.append(vectors.reshape(-1, vectors.shape[-1]))       # version d'origine en premier
            if progress:
                progress((i + 1) / (2 * len(images)), desc="Vecteurs des images saines")
        bank = np.concatenate(per_image)
        held_out = []
        if len(images) >= 2:
            for i in range(len(images)):
                others = np.concatenate([p for j, p in enumerate(per_image) if j != i])
                held_out.append(self.score(per_image[i][:n_patches], others)[1])   # version d'origine de l'image i
                if progress:
                    progress(0.5 + (i + 1) / (2 * len(images)), desc="Seuil : chaque image contre les autres")
        return bank, np.array(held_out)


class Inspector(PatchCoreONNX):
    """PatchCore de la démo : la configuration écrite par preparer.py, une banque et un seuil par catégorie."""

    def __init__(self, model_dir=MODEL_DIR, threads=None):
        self.config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        super().__init__(model_dir, self.config["reseau"], threads)
        self.banks = {}

    @property
    def categories(self):
        return list(self.config["categories"])

    def bank(self, category):
        """Banque de la catégorie, stockée en réels de 16 bits, calculée en réels de 32 bits."""
        if category not in self.banks:
            with np.load(self.model_dir / "banques" / f"{category}.npz") as data:
                self.banks[category] = data["banque"].astype(np.float32)
        return self.banks[category]

    def inspect(self, image, category=None, bank=None):
        """Inspecte une image (SIZE, SIZE, 3) entre 0 et 1, avec la banque de la catégorie ou une banque donnée."""
        bank = self.bank(category) if bank is None else bank
        start = time.perf_counter()
        patches = self.embed(image[None])[0]
        middle = time.perf_counter()
        anomaly_map, score = self.score(patches, bank)
        end = time.perf_counter()
        return {"carte": anomaly_map, "score": score,
                "ms réseau": 1000 * (middle - start), "ms comparaison": 1000 * (end - middle)}


def transform(image, hflip, vflip, quarter_turns):
    """Miroir gauche-droite, miroir haut-bas, puis quarts de tour (même ordre que mvtec.augment) ; image (H, W, 3)."""
    if hflip:
        image = image[:, ::-1]
    if vflip:
        image = image[::-1, :]
    return np.ascontiguousarray(np.rot90(image, k=quarter_turns))


def distinct_transforms(mirrors, quarter_turns):
    """Transformations qui donnent des images différentes, l'identité en premier (notebook 10)."""
    probe = np.arange(16).reshape(4, 4, 1)
    distinct = {}
    for hflip in ([False, True] if mirrors else [False]):
        for vflip in ([False, True] if mirrors else [False]):
            for k in (range(4) if quarter_turns else [0]):
                distinct.setdefault(transform(probe, hflip, vflip, k).tobytes(), (hflip, vflip, k))
    return list(distinct.values())


# Perturbations du notebook 11 (section 3.6), réécrites en numpy pour une seule image (H, W, 3) entre 0 et 1.
PERTURBATIONS = {
    "aucune": None,
    "bruit": ("écart-type du bruit", 0.0, 0.10, 0.02, 0.01),
    "luminosité": ("facteur de luminosité", 0.5, 1.5, 1.2, 0.05),
    "éclairage latéral": ("écart d'éclairage (gauche - / droite +)", 0.0, 0.5, 0.3, 0.05),
    "translation": ("décalage vers la droite (pixels)", -16, 16, 8, 1),
    "rotation": ("angle (degrés)", -10, 10, 6, 1),
}


def perturb(image, kind, level, seed=0):
    """Applique une perturbation du notebook 11 : bruit gaussien, gain de luminosité, éclairage latéral,
    translation ou rotation (bilinéaire, bords par réflexion, comme torch.nn.functional.grid_sample)."""
    if kind in (None, "aucune") or level is None:
        return image
    width = image.shape[1]
    if kind == "bruit":
        noise = np.random.default_rng(seed).standard_normal(image.shape).astype(np.float32)
        return np.clip(image + level * noise, 0, 1)
    if kind == "luminosité":
        return np.clip(image * level, 0, 1)
    if kind == "éclairage latéral":
        gain = np.linspace(1 - level, 1 + level, width, dtype=np.float32)        # sombre à gauche, clair à droite
        return np.clip(image * gain[None, :, None], 0, 1)
    if kind == "translation":
        return affine(image, angle=0.0, shift_x=float(level))
    if kind == "rotation":
        return affine(image, angle=np.deg2rad(level), shift_x=0.0)
    raise ValueError(f"perturbation inconnue : {kind}")


def _reflect(coord, size):
    """Coordonnées réfléchies sur [-0,5 ; size - 0,5] puis bornées (grid_sample, align_corners=False)."""
    span = float(size)
    c = np.abs(coord + 0.5)
    extra = np.fmod(c, span)
    flips = np.floor(c / span)
    out = np.where(flips % 2 == 0, extra - 0.5, span - extra - 0.5)
    return np.clip(out, 0, size - 1)


def affine(image, angle, shift_x):
    """Rotation de angle (radians) autour du centre et décalage de shift_x pixels vers la droite."""
    h, w = image.shape[:2]
    xs = (2 * np.arange(w) + 1) / w - 1            # coordonnées normalisées des pixels de sortie
    ys = (2 * np.arange(h) + 1) / h - 1
    gx, gy = np.meshgrid(xs, ys)
    c, s = np.cos(angle), np.sin(angle)
    ix = c * gx - s * gy - 2 * shift_x / w          # point de l'image d'origine lu pour chaque pixel de sortie
    iy = s * gx + c * gy
    px = _reflect(((ix + 1) * w - 1) / 2, w)
    py = _reflect(((iy + 1) * h - 1) / 2, h)
    x0, y0 = np.floor(px).astype(int), np.floor(py).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    wx, wy = (px - x0)[..., None], (py - y0)[..., None]
    top = image[y0, x0] * (1 - wx) + image[y0, x1] * wx
    bottom = image[y1, x0] * (1 - wx) + image[y1, x1] * wx
    return (top * (1 - wy) + bottom * wy).astype(np.float32)
