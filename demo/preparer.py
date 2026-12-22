"""Prépare la démo : export ONNX de PatchCore, banques de mémoire, seuils et images d'exemple.

On refait ici, pour la configuration recommandée en section 3.6 (ResNet-18, coreset de 1 %,
ONNX Runtime sur CPU), le calcul du notebook 12 : mêmes vecteurs (couches 2 et 3, voisinage 3 x 3),
même coreset k-centres glouton, même carte (agrandie en 256 x 256, lissée avec σ = 4),
même seuil A (notebook 07), choisi sur la validation seule. Les vecteurs des images sont calculés
par le modèle ONNX que la démo utilise : la banque est faite par le programme qui servira.

Usage, depuis la racine du dépôt :
    python demo/preparer.py --onnx-seulement    # export ONNX seul : quelques secondes, sans le dataset
    python demo/preparer.py                     # tout ; MVTec AD est récupéré par mvtec.download()
    python demo/preparer.py --data <dossier>    # dossier qui contient les 15 catégories

Écrit dans demo/modele/ : reseau.onnx et comparaison.onnx (non versionnés : l'application les refait
au besoin), config.json (seuils, mesures, scores de validation et de test) et banques/<catégorie>.npz ;
dans demo/exemples/ : les images d'exemple, en 256 x 256 (ce que voit le modèle).
Environ 15 minutes sur le CPU de Colab (2 cœurs), sans GPU, plus le téléchargement du dataset.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))           # mvtec.py est à la racine du dépôt
sys.path.insert(0, str(HERE))

from inspection import (ALPHA, EXAMPLES_DIR, MODEL_DIR, SIZE, PatchCoreONNX,  # noqa: E402
                        load_image, threshold_a)

BACKBONE = "resnet18"
CORESET = 0.01             # part des patchs sains gardés dans la banque
PROJ_DIM = 128             # projection aléatoire du coreset (notebooks 04 et 09)
BLUR_SIGMA = 4             # lissage de la carte (notebook 04)
OPSET = 17                 # version des opérateurs ONNX (notebook 12)
HEALTHY_SETS = {"bottle": 10, "carpet": 10}    # images saines de validation fournies pour la recalibration et le few-shot
N_ERRORS = 2               # fausses alarmes et défauts manqués (au seuil A) gardés comme exemples


def export_onnx(backbone=BACKBONE, folder=MODEL_DIR):
    """Exporte les deux modules de PatchCore du notebook 12 et vérifie ONNX Runtime contre PyTorch."""
    import onnx
    import onnxruntime as ort
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    class PatchEmbedder(nn.Module):
        """Image (lot, 3, SIZE, SIZE) entre 0 et 1 -> vecteurs des patchs (lot, positions, d) (notebooks 04 et 12)."""

        def __init__(self):
            super().__init__()
            net = torchvision.models.get_model(backbone, weights="DEFAULT")
            self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
            self.layer1, self.layer2, self.layer3 = net.layer1, net.layer2, net.layer3
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
            self.eval()

        def forward(self, x):
            x = self.layer1(self.stem((x - self.mean) / self.std))
            f2 = self.layer2(x)
            f3 = self.layer3(f2)
            p2, p3 = (F.avg_pool2d(f, kernel_size=3, stride=1, padding=1) for f in (f2, f3))
            p3 = F.interpolate(p3, size=p2.shape[-2:], mode="bilinear", align_corners=False)
            return torch.cat([p2, p3], dim=1).flatten(2).transpose(1, 2)

    class PatchScorer(nn.Module):
        """(vecteurs (1, positions, d), banque (m, d)) -> carte SIZE x SIZE lissée et score (notebook 12)."""

        def __init__(self, grid):
            super().__init__()
            self.grid = grid
            k = 8 * BLUR_SIGMA + 1
            x = torch.linspace(-(k - 1) / 2, (k - 1) / 2, k)
            kernel = torch.exp(-0.5 * (x / BLUR_SIGMA) ** 2)
            kernel = kernel / kernel.sum()           # noyau de torchvision.transforms.functional.gaussian_blur
            self.register_buffer("kx", kernel.view(1, 1, 1, k))
            self.register_buffer("ky", kernel.view(1, 1, k, 1))

        def forward(self, patches, bank):
            p = patches[0]
            d2 = (p * p).sum(dim=1, keepdim=True) - 2 * p @ bank.t() + (bank * bank).sum(dim=1)
            dist = d2.min(dim=1).values.clamp(min=0).sqrt()
            m = F.interpolate(dist.reshape(1, 1, *self.grid), size=(SIZE, SIZE), mode="bilinear", align_corners=False)
            pad = 4 * BLUR_SIGMA
            m = F.conv2d(F.pad(m, (pad, pad, 0, 0), mode="reflect"), self.kx)
            m = F.conv2d(F.pad(m, (0, 0, pad, pad), mode="reflect"), self.ky)
            return m[0, 0], m.max()

    def export(model, args, path, names_in, names_out, dynamic_axes):
        kwargs = dict(input_names=names_in, output_names=names_out, dynamic_axes=dynamic_axes, opset_version=OPSET)
        try:
            torch.onnx.export(model, args, str(path), dynamo=False, **kwargs)
        except TypeError:                            # versions de PyTorch sans l'argument dynamo
            torch.onnx.export(model, args, str(path), **kwargs)
        onnx.checker.check_model(str(path))

    embedder = PatchEmbedder()
    x = torch.rand(2, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        expected = embedder(x)
    positions, dim = expected.shape[1:]
    scorer = PatchScorer((SIZE // 8, SIZE // 8)).eval()
    export(embedder, (x[:1],), folder / "reseau.onnx", ["image"], ["patchs"],
           {"image": {0: "lot"}, "patchs": {0: "lot"}})
    export(scorer, (expected[:1], torch.rand(1000, dim)), folder / "comparaison.onnx",
           ["patchs", "banque"], ["carte", "score"], {"banque": {0: "m"}})

    # contrôle : ONNX Runtime redonne les sorties de PyTorch
    got = ort.InferenceSession(str(folder / "reseau.onnx"), providers=["CPUExecutionProvider"]).run(
        None, {"image": x.numpy()})[0]
    bank = torch.rand(3000, dim, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        _, s_ref = scorer(torch.from_numpy(got[:1]), bank)
    _, s_onnx = ort.InferenceSession(str(folder / "comparaison.onnx"), providers=["CPUExecutionProvider"]).run(
        None, {"patchs": got[:1], "banque": bank.numpy()})
    gap_vectors = float(np.abs(got - expected.numpy()).max() / np.abs(expected.numpy()).max())
    gap_score = abs(float(s_onnx) - float(s_ref)) / float(s_ref)
    print(f"Export ONNX ({backbone}) : {positions} patchs de {dim} dimensions ; réseau "
          f"{(folder / 'reseau.onnx').stat().st_size / 1e6:.0f} Mo ; écarts relatifs ONNX Runtime / PyTorch : "
          f"vecteurs {gap_vectors:.1e}, score {gap_score:.1e}")
    assert gap_vectors < 1e-4 and gap_score < 1e-4
    return int(dim)


def greedy_coreset(bank, n_keep):
    """Indices de n_keep patchs choisis par k-centres glouton sur une projection aléatoire (notebooks 04, 09 et 12)."""
    import torch
    bank = torch.from_numpy(bank)
    generator = torch.Generator().manual_seed(0)
    projection = torch.randn(bank.shape[1], PROJ_DIM, generator=generator) / PROJ_DIM ** 0.5
    z = bank @ projection
    sq = (z ** 2).sum(dim=1)
    chosen = torch.empty(n_keep, dtype=torch.long)
    chosen[0] = torch.randint(len(bank), (1,), generator=generator).item()
    min_dist = sq - 2 * (z @ z[chosen[0]]) + sq[chosen[0]]
    for k in range(1, n_keep):
        chosen[k] = min_dist.argmax()
        min_dist = torch.minimum(min_dist, sq - 2 * (z @ z[chosen[k]]) + sq[chosen[k]])
    return chosen.numpy()


def load_split(root, category, split):
    """Images (N, SIZE, SIZE, 3), masques (N, SIZE, SIZE) et descriptions d'un jeu de MVTec AD (mvtec.py)."""
    import mvtec
    samples = mvtec.list_samples(root, category, split)
    images = np.stack([load_image(s["path"]) for s in samples])
    masks = np.stack([mvtec.load_mask(s["mask_path"], SIZE) > 0 for s in samples])
    return images, masks, samples


def save_example(image, name):
    """Image (SIZE, SIZE, 3) entre 0 et 1 -> PNG sans perte : relue par load_image, elle redonne le même tableau."""
    from PIL import Image
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.round(image * 255).astype(np.uint8)).save(EXAMPLES_DIR / name)
    return name


def r(x, digits=5):
    """Arrondi pour le fichier JSON."""
    return float(f"{float(x):.{digits}g}")


def main():
    import mvtec
    from sklearn.metrics import roc_auc_score

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx-seulement", action="store_true", help="exporter les modèles ONNX, sans le dataset")
    parser.add_argument("--data", help="dossier de MVTec AD (par défaut : mvtec.download())")
    parser.add_argument("--categories", nargs="*", default=mvtec.CATEGORIES)
    parser.add_argument("--sortie", help="dossier où écrire modele/ et exemples/ (par défaut : demo/)")
    args = parser.parse_args()
    global MODEL_DIR, EXAMPLES_DIR
    if args.sortie:
        MODEL_DIR, EXAMPLES_DIR = Path(args.sortie) / "modele", Path(args.sortie) / "exemples"

    dim = export_onnx(BACKBONE, MODEL_DIR)
    if args.onnx_seulement:
        return
    root = Path(args.data) if args.data else mvtec.download()
    (MODEL_DIR / "banques").mkdir(parents=True, exist_ok=True)
    config = {"reseau": BACKBONE, "taille": SIZE, "coreset": CORESET, "alpha": ALPHA, "dimensions": dim,
              "lissage": BLUR_SIGMA, "machine de préparation": f"{platform.machine()}, {platform.python_version()}",
              "categories": {}, "exemples": [], "lots_sains": {}}
    inspector = PatchCoreONNX(MODEL_DIR, BACKBONE)

    reference = {}
    reference_file = HERE.parent / "results" / "deploiement_precision.csv"
    if reference_file.exists():                   # mesures du notebook 12, pour le contrôle
        import csv
        with open(reference_file, encoding="utf-8") as f:
            reference = {row["catégorie"]: {"AUROC image": float(row["AUROC image"]), "AUROC pixel": float(row["AUROC pixel"])}
                         for row in csv.DictReader(f)
                         if row["réseau"] == "ResNet-18" and row["exécution"] == "ONNX FP32" and float(row["coreset"]) == 0.01}

    errors = []            # (rapport score / seuil, catégorie, image, description) des erreurs au seuil A
    start_all = time.time()
    for category in args.categories:
        start = time.time()
        # 1. banque : coreset de 1 % des patchs des images saines d'entraînement
        train_images, _, _ = load_split(root, category, "train")
        vectors = inspector.embed(train_images).reshape(-1, dim)
        n_healthy, n_keep = len(vectors), int(len(vectors) * CORESET)
        bank32 = vectors[greedy_coreset(vectors, n_keep)]
        del vectors
        bank16 = bank32.astype(np.float16)                # stockage en 16 bits : fichier deux fois plus léger
        np.savez_compressed(MODEL_DIR / "banques" / f"{category}.npz", banque=bank16)
        bank = bank16.astype(np.float32)                  # la démo calcule avec la banque arrondie

        # 2. seuil A sur la validation (images saines jamais vues par la banque)
        val_images, _, _ = load_split(root, category, "val")
        val_vectors = inspector.embed(val_images)
        val = [inspector.score(v, bank) for v in val_vectors]
        val_scores = np.array([s for _, s in val])
        threshold, k, fa_expected = threshold_a(val_scores)
        map_median = float(np.median(np.stack([m for m, _ in val])))

        # 3. mesures sur le test (contrôle : mêmes valeurs qu'au notebook 12)
        test_images, test_masks, test_samples = load_split(root, category, "test")
        test_vectors = inspector.embed(test_images)
        test = [inspector.score(v, bank) for v in test_vectors]
        scores = np.array([s for _, s in test])
        maps = np.stack([m for m, _ in test])
        labels = np.array([s["label"] for s in test_samples])
        defects = [s["defect"] for s in test_samples]
        auroc_image = roc_auc_score(labels, scores)
        auroc_pixel = roc_auc_score(test_masks.ravel(), maps.ravel())
        # effet du stockage en 16 bits : mêmes images de test, banque en 32 bits
        scores32 = np.array([inspector.score(v, bank32)[1] for v in test_vectors])
        gap16 = float(np.abs(scores - scores32).max() / np.abs(scores32).max())
        rejected = scores > threshold
        per_defect = {d: r(rejected[[x == d for x in defects]].mean(), 4) for d in sorted(set(defects)) if d != "good"}
        config["categories"][category] = {
            "type": "texture" if category in mvtec.TEXTURES else "objet",
            "seuil": r(threshold), "k": k, "fausses alarmes prévues": r(fa_expected, 4),
            "images validation": len(val_scores), "scores validation": [r(s) for s in val_scores],
            "carte médiane": r(map_median),
            "images entraînement": len(train_images), "patchs banque": n_keep, "patchs sains": n_healthy,
            "auroc image": r(auroc_image, 4), "auroc pixel": r(auroc_pixel, 4),
            "fausses alarmes test": r(rejected[labels == 0].mean(), 4), "saines test": int((labels == 0).sum()),
            "rappel test": r(rejected[labels == 1].mean(), 4), "défectueuses test": int(labels.sum()),
            "rappel par défaut": per_defect, "écart banque 16 bits": r(gap16, 3),
            "test": {"scores": [r(s) for s in scores], "labels": labels.tolist(), "défauts": defects},
        }

        # 4. exemples : l'image saine et l'image défectueuse de score médian (cas typiques, pas les plus beaux)
        for label, role in [(0, "saine typique"), (1, "défaut typique")]:
            idx = np.flatnonzero(labels == label)
            i = idx[np.argsort(scores[idx])[len(idx) // 2]]
            stem = Path(test_samples[i]["path"]).stem
            name = save_example(test_images[i], f"{category}_{defects[i]}_{stem}.png")
            config["exemples"].append({"fichier": name, "catégorie": category, "défaut": defects[i], "rôle": role,
                                       "score": r(scores[i], 6), "seuil": r(threshold)})
        for i in np.flatnonzero(rejected != (labels == 1)):
            errors.append((scores[i] / threshold, category, test_images[i], defects[i],
                           Path(test_samples[i]["path"]).stem, scores[i], threshold, labels[i]))
        if category in HEALTHY_SETS:
            names = [save_example(val_images[j], f"lot_{category}_{j:02d}.png")
                     for j in range(min(HEALTHY_SETS[category], len(val_images)))]
            config["lots_sains"][category] = names

        ref = reference.get(category, {})
        print(f"{category:11s} {time.time() - start:4.0f} s | banque {n_keep} patchs | seuil A {threshold:.3f} "
              f"(k = {k} sur {len(val_scores)}, {100 * fa_expected:.1f} % prévues) | test : fausses alarmes "
              f"{100 * rejected[labels == 0].mean():.1f} %, rappel {100 * rejected[labels == 1].mean():.1f} % | "
              f"AUROC image {auroc_image:.4f} (notebook 12 : {ref.get('AUROC image', float('nan')):.4f}), "
              f"pixel {auroc_pixel:.4f} ({ref.get('AUROC pixel', float('nan')):.4f}) | écart 16 bits {gap16:.1e}",
              flush=True)

    # 5. erreurs instructives : les fausses alarmes les plus nettes et les défauts les plus manqués
    false_alarms = sorted([e for e in errors if e[7] == 0], key=lambda e: -e[0])
    misses = sorted([e for e in errors if e[7] == 1], key=lambda e: e[0])
    for chosen, role in [(false_alarms, "fausse alarme"), (misses, "défaut manqué")]:
        used = set()
        taken = {e["fichier"] for e in config["exemples"]}
        for ratio, category, image, defect, stem, score, threshold, _ in chosen:
            if category in used or f"{category}_{defect}_{stem}.png" in taken:
                continue
            used.add(category)
            name = save_example(image, f"{category}_{defect}_{stem}.png")
            config["exemples"].append({"fichier": name, "catégorie": category, "défaut": defect, "rôle": role,
                                       "score": r(score, 6), "seuil": r(threshold)})
            if len(used) == N_ERRORS:
                break

    (MODEL_DIR / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
    cats = config["categories"].values()
    print(f"\nTerminé en {(time.time() - start_all) / 60:.1f} min. Moyennes : AUROC image "
          f"{np.mean([c['auroc image'] for c in cats]):.4f}, pixel {np.mean([c['auroc pixel'] for c in cats]):.4f} ; "
          f"fausses alarmes test {100 * np.mean([c['fausses alarmes test'] for c in cats]):.1f} %, "
          f"rappel {100 * np.mean([c['rappel test'] for c in cats]):.1f} %")
    if reference:
        gaps = [abs(c["auroc image"] - reference[n]["AUROC image"]) for n, c in config["categories"].items() if n in reference]
        print(f"Contrôle contre le notebook 12 (ResNet-18, ONNX FP32, 1 %) : écart max. d'AUROC image {max(gaps):.4f}")


if __name__ == "__main__":
    main()
