"""Démo Gradio : inspection visuelle de pièces par PatchCore, appris sur des pièces saines seulement.

Une image -> un score d'anomalie, une décision (seuil A de la catégorie, réglable) et une carte d'anomalie.
Modèle : ResNet-18, coreset de 1 %, ONNX Runtime sur CPU (configuration recommandée en section 3.6).
Onglets en plus : perturbations du notebook 11, recalibration du seuil sur quelques pièces saines,
nouvelle pièce apprise sur quelques images (few-shot, notebook 10).

Lancer depuis la racine du dépôt :
    python demo/app.py                 # puis ouvrir http://127.0.0.1:7860
    python demo/app.py --verifier      # sans interface : rescore les exemples et compare à la préparation
Options : --port 7860, --partager (lien public temporaire créé par Gradio),
--dossier <dossier qui contient modele/ et exemples/> (par défaut : demo/).
"""
import argparse
import html
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import gradio as gr  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from inspection import PERTURBATIONS, Inspector, load_image, perturb, threshold_a  # noqa: E402

MAX_SHOTS = 10             # images saines au plus pour une nouvelle pièce
PIECE = "★ "               # préfixe des nouvelles pièces dans la liste des catégories


# ---------------------------------------------------------------- formats

def fr(x, digits=2):
    """Nombre à la française : 3,14."""
    return f"{x:.{digits}f}".replace(".", ",")


def pc(x, digits=1):
    """Pourcentage à la française : 4,8 %."""
    return f"{100 * x:.{digits}f} %".replace(".", ",")


def thousands(n):
    return f"{n:,}".replace(",", " ")


def figure_to_array(fig):
    """Figure matplotlib -> image (H, W, 3), puis fermeture de la figure."""
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return image


# ---------------------------------------------------------------- catégories et seuils

def category_choices(state):
    """Catégories de MVTec AD, puis les nouvelles pièces de la session."""
    base = [(f"{c} ({CATS[c]['type']})", c) for c in INSPECTOR.categories]
    return base + [(key, key) for key in state.get("pieces", {})]


def reference(category, state):
    """Ce qu'il faut savoir d'une catégorie pour décider et pour afficher : seuil de référence, scores sains connus..."""
    if category.startswith(PIECE):
        piece = state["pieces"][category]
        return {"seuil ref": piece["seuil"], "nom seuil ref": "seuil A (images laissées de côté)",
                "sains": piece["scores"], "nom sains": "images saines (laissées de côté)", "défauts": []}
    c = CATS[category]
    test = c["test"]
    return {"seuil ref": c["seuil"], "nom seuil ref": "seuil A (validation)",
            "sains": c["scores validation"], "nom sains": "saines (validation)",
            "défauts": [s for s, label in zip(test["scores"], test["labels"]) if label == 1]}


def current_threshold(category, state):
    """Seuil utilisé : recalibré ou réglé à la main dans la session, sinon le seuil de référence."""
    override = state.get("seuils", {}).get(category)
    if override:
        return override["seuil"], override["source"]
    ref = reference(category, state)
    return ref["seuil ref"], ref["nom seuil ref"]


def threshold_slider(category, state):
    value, source = current_threshold(category, state)
    ref = reference(category, state)
    known = list(ref["sains"]) + list(ref["défauts"]) + [value, ref["seuil ref"]]
    top = float(np.ceil(1.25 * max(known)))
    return gr.Slider(minimum=0, maximum=top, value=round(value, 3), step=0.001,
                     label="Seuil de décision", info=f"Actuellement : {source}. Glisser pour le changer.")


def bank_of(category, state):
    return state["pieces"][category]["banque"] if category.startswith(PIECE) else None


# ---------------------------------------------------------------- affichage d'un résultat

def verdict_html(score, threshold):
    defect = score > threshold
    title = "Pièce défectueuse" if defect else "Pièce saine"
    sign = "&gt;" if defect else "&le;"
    css = "verdict-ko" if defect else "verdict-ok"
    return (f'<div class="verdict {css}"><div class="verdict-titre">{title}</div>'
            f'<div class="verdict-ligne">score <b>{fr(score)}</b> {sign} seuil {fr(threshold)} '
            f'(soit {fr(score / threshold)} fois le seuil)</div></div>')


def maps_figure(image, anomaly_map, threshold):
    """Image analysée, carte divisée par le seuil (bleu : 0,5 ; rouge : 1,5, comme au notebook 08), zones au-dessus du seuil."""
    ratio = anomaly_map / threshold
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4), dpi=90, gridspec_kw={"width_ratios": [1, 1.22, 1]})
    axes[0].imshow(image)
    axes[0].set_title("Image analysée (256 x 256)")
    axes[1].imshow(image)
    shown = axes[1].imshow(ratio, cmap="jet", vmin=0.5, vmax=1.5, alpha=0.45)
    if ratio.max() > 1:
        axes[1].contour(ratio, levels=[1.0], colors="black", linewidths=0.8)
    bar = fig.colorbar(shown, ax=axes[1], fraction=0.046, pad=0.03)
    bar.set_label("carte / seuil")
    bar.ax.axhline(1.0, color="black", linewidth=2)
    axes[1].set_title("Carte d'anomalie")
    axes[2].imshow(image)
    if ratio.max() > 1:
        axes[2].contourf(ratio, levels=[1.0, max(ratio.max(), 1.0001)], colors=["red"], alpha=0.35)
        axes[2].contour(ratio, levels=[1.0], colors="red", linewidths=1.2)
        surface = (ratio > 1).mean()
        axes[2].set_title(f"Au-dessus du seuil : {pc(surface)}")
    else:
        axes[2].set_title("Rien au-dessus du seuil")
    y, x = np.unravel_index(np.argmax(anomaly_map), anomaly_map.shape)
    axes[2].plot(x, y, marker="+", color="white", markersize=16, markeredgewidth=2.5)
    axes[2].plot(x, y, marker="+", color="black", markersize=12, markeredgewidth=1.2)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(rect=(0, 0, 0.96, 0.97))       # marge pour les boutons de Gradio, en haut à droite
    return figure_to_array(fig)


def context_figure(score, threshold, ref):
    """Où tombe ce score parmi les scores connus de la catégorie."""
    fig, ax = plt.subplots(figsize=(12.6, 2.5), dpi=90)
    values = list(ref["sains"]) + list(ref["défauts"]) + [score, threshold]
    low, high = min(values), max(values)
    bins = np.linspace(max(0.0, low - 0.08 * (high - low)), high + 0.05 * (high - low), 60)
    ax.hist(ref["sains"], bins=bins, color="tab:green", alpha=0.6, label=ref["nom sains"])
    if len(ref["défauts"]):
        ax.hist(ref["défauts"], bins=bins, color="tab:red", alpha=0.45, label="défectueuses (test de MVTec AD)")
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1.5, label=f"seuil ({fr(threshold)})")
    ax.axvline(score, color="tab:blue", linewidth=3, label=f"cette image ({fr(score)})")
    ax.set_title("Où se place ce score parmi ceux de la catégorie", fontsize=10)
    ax.set_xlabel("score d'anomalie (distance au plus proche patch sain)")
    ax.set_ylabel("images")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout(rect=(0, 0, 0.97, 0.95))
    return figure_to_array(fig)


def details_markdown(result, category, threshold, source, state):
    lines = []
    if category.startswith(PIECE):
        piece = state["pieces"][category]
        lines.append(f"**Nouvelle pièce** : {html.escape(category[len(PIECE):])}, apprise sur {piece['images']} images saines "
                     f"({thousands(len(piece['banque']))} patchs dans la banque, sans coreset).")
        lines.append(f"**Seuil** : {source}, {fr(threshold, 3)}.")
    else:
        c = CATS[category]
        lines.append(f"**Catégorie** : {category} ({c['type']}). **Seuil** : {source}, {fr(threshold, 3)}.")
        lines.append(f"- Seuil A = {c['k']}{'er' if c['k'] == 1 else 'e'} plus haut score des {c['images validation']} images "
                     f"saines de validation, soit {pc(c['fausses alarmes prévues'])} de fausses alarmes prévues.")
        lines.append(f"- Sur le test de MVTec AD : AUROC image {fr(c['auroc image'], 3)}, AUROC pixel {fr(c['auroc pixel'], 3)} ; "
                     f"au seuil A, {pc(c['fausses alarmes test'])} de fausses alarmes ({c['saines test']} pièces saines) "
                     f"et {pc(c['rappel test'])} des défauts détectés ({c['défectueuses test']} pièces).")
        lines.append(f"- Banque : {thousands(c['patchs banque'])} patchs sains, 1 % des {thousands(c['patchs sains'])} patchs "
                     f"des {c['images entraînement']} images d'entraînement.")
    if result.get("perturbation"):
        lines.append(f"- Perturbation appliquée : {result['perturbation']}.")
    total = result["ms réseau"] + result["ms comparaison"]
    lines.append(f"- Temps sur ce CPU : réseau {fr(result['ms réseau'], 0)} ms + comparaison à la banque "
                 f"{fr(result['ms comparaison'], 0)} ms = {fr(total, 0)} ms (ONNX Runtime).")
    return "\n".join(lines)


EMPTY = ('<div class="verdict verdict-vide"><div class="verdict-titre">En attente d\'une image</div>'
         '<div class="verdict-ligne">Déposer une image ou choisir un exemple plus bas.</div></div>')


def render(result, threshold, state):
    """Résultat d'une inspection + seuil -> verdict, cartes, position du score, détails."""
    if not result:
        return EMPTY, None, None, ""
    category = result["catégorie"]
    value, source = current_threshold(category, state)
    if abs(threshold - value) > 1e-9:
        source = "réglé à la main"
    ref = reference(category, state)
    return (verdict_html(result["score"], threshold),
            maps_figure(result["image"], result["carte"], threshold),
            context_figure(result["score"], threshold, ref),
            details_markdown(result, category, threshold, source, state))


# ---------------------------------------------------------------- actions de l'onglet « Inspection »

def describe_perturbation(kind, level):
    if kind in (None, "aucune"):
        return ""
    name = PERTURBATIONS[kind][0]
    return f"{kind}, {name} = {fr(level, 2) if kind in ('bruit', 'luminosité', 'éclairage latéral') else int(level)}"


def analyse(image_path, category, kind, level, state):
    """Inspecte l'image (après la perturbation choisie) et affiche le résultat au seuil courant de la catégorie."""
    state = state or {}
    slider = threshold_slider(category, state)
    if not image_path:
        return (None, slider) + render(None, 0, state)
    image = perturb(load_image(image_path), kind, level, seed=0)
    result = INSPECTOR.inspect(image, category if not category.startswith(PIECE) else None, bank_of(category, state))
    result.update({"image": image, "catégorie": category, "perturbation": describe_perturbation(kind, level)})
    threshold, _ = current_threshold(category, state)
    return (result, slider) + render(result, threshold, state)


def set_threshold(result, threshold, category, state):
    """Seuil réglé à la main : gardé pour la catégorie pendant la session."""
    state = state or {}
    value, _ = current_threshold(category, state)
    if abs(threshold - value) > 1e-9:
        state.setdefault("seuils", {})[category] = {"seuil": float(threshold), "source": "réglé à la main"}
    return (state,) + render(result, threshold, state)


def reset_threshold(result, category, state):
    state = state or {}
    state.get("seuils", {}).pop(category, None)
    value, _ = current_threshold(category, state)
    return (state, threshold_slider(category, state)) + render(result, value, state)


def perturbation_slider(kind, value=None):
    if kind in (None, "aucune"):
        return gr.Slider(visible=False)
    label, low, high, default, step = PERTURBATIONS[kind]
    return gr.Slider(minimum=low, maximum=high, value=default if value is None else value, step=step, label=label,
                     visible=True)


# ---------------------------------------------------------------- onglet « Recalibrer le seuil »

def file_paths(files):
    if not files:
        return []
    return [f if isinstance(f, str) else getattr(f, "name", str(f)) for f in files]


def healthy_set(category):
    """Lot d'images saines de validation fourni avec la démo (quelques catégories seulement)."""
    names = CONFIG.get("lots_sains", {}).get(category)
    if not names:
        available = ", ".join(CONFIG.get("lots_sains", {})) or "aucune"
        gr.Warning(f"Pas de lot d'exemple pour {category} (catégories qui en ont un : {available}).")
        return None
    return [str(EXAMPLES_DIR / n) for n in names]


def recalibrate(files, category, kind, level, state, progress=gr.Progress()):
    """Seuil A recalculé sur les images saines fournies (prises dans les nouvelles conditions)."""
    state = state or {}
    paths = file_paths(files)
    if len(paths) < 2:
        raise gr.Error("Il faut au moins 2 images saines (20 ou plus pour un seuil fiable).")
    progress(0.1, desc="Scores des images saines")
    images = np.stack([perturb(load_image(p), kind, level, seed=i) for i, p in enumerate(paths)])
    bank = bank_of(category, state)
    scores = INSPECTOR.scores(images, INSPECTOR.bank(category) if bank is None else bank)
    new, k, fa = threshold_a(scores)
    old, old_source = current_threshold(category, state)
    perturbation = describe_perturbation(kind, level)
    summary = (f"**Nouveau seuil : {fr(new, 3)}** ({k}{'er' if k == 1 else 'e'} plus haut des {len(scores)} scores, "
               f"soit {pc(fa)} de fausses alarmes prévues), contre {fr(old, 3)} ({old_source}).\n\n"
               f"Avec le seuil actuel, {int((scores > old).sum())} de ces {len(scores)} pièces saines seraient rejetées. "
               + (f"Perturbation appliquée aux images : {perturbation}.\n\n" if perturbation else "\n\n")
               + ("Avec moins de 19 images, le seuil est le plus haut score observé : la règle ne peut pas descendre "
                  "sous 1 / (M + 1) de fausses alarmes prévues." if len(scores) < 19 else ""))
    fig, ax = plt.subplots(figsize=(10, 2.4), dpi=90)
    ref = reference(category, state)
    values = list(scores) + list(ref["sains"]) + [old, new]
    low, high = min(values), max(values)
    bins = np.linspace(max(0.0, low - 0.08 * (high - low)), high + 0.08 * (high - low), 50)
    ax.hist(ref["sains"], bins=bins, color="tab:green", alpha=0.4, label=f"{ref['nom sains']}, conditions d'origine")
    ax.hist(scores, bins=bins, color="tab:blue", alpha=0.7, label="images fournies")
    ax.axvline(old, color="black", linestyle="--", label=f"seuil actuel ({fr(old)})")
    ax.axvline(new, color="tab:orange", linewidth=2.5, label=f"nouveau seuil ({fr(new)})")
    ax.set_title("Scores des images fournies", fontsize=10)
    ax.set_xlabel("score d'anomalie")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout(rect=(0, 0, 0.97, 0.95))
    proposal = {"catégorie": category, "seuil": new, "perturbation": [kind, level],
                "source": f"recalibré sur {len(scores)} images saines" + (f" ({perturbation})" if perturbation else "")}
    return summary, figure_to_array(fig), proposal, gr.Button(visible=True)


def apply_threshold(proposal, inspected_category, state):
    """Garde le seuil recalibré pour la session et revient à l'inspection, dans les mêmes conditions de prise de vue."""
    state = state or {}
    if not proposal:
        raise gr.Error("Calculer d'abord un nouveau seuil.")
    category = proposal["catégorie"]
    state.setdefault("seuils", {})[category] = {"seuil": proposal["seuil"], "source": proposal["source"]}
    gr.Info(f"Seuil de {category} : {fr(proposal['seuil'], 3)} pour le reste de la session.")
    image, case = gr.update(), gr.update()
    if category != inspected_category:              # l'image affichée est d'une autre catégorie
        typical = [e for e in CONFIG["exemples"] if e["catégorie"] == category and e["rôle"] == "saine typique"]
        image, case = (example_row(typical[0])[0], example_row(typical[0])[2]) if typical else (None, "")
    kind, level = proposal["perturbation"]
    return state, image, case, category, kind, perturbation_slider(kind, level)


# ---------------------------------------------------------------- onglet « Nouvelle pièce »

def create_piece(files, name, mirrors, quarter_turns, state, progress=gr.Progress()):
    """Banque et seuil d'une nouvelle pièce, à partir de quelques images saines (few-shot)."""
    state = state or {}
    paths = file_paths(files)
    if not 2 <= len(paths) <= MAX_SHOTS:
        raise gr.Error(f"Il faut de 2 à {MAX_SHOTS} images saines de la nouvelle pièce.")
    name = (name or "").strip() or "nouvelle pièce"
    start = time.perf_counter()
    images = [load_image(p) for p in paths]
    bank, held_out = INSPECTOR.build_bank(images, mirrors, quarter_turns, progress=progress)
    threshold, k, fa = threshold_a(held_out)
    key = PIECE + name
    state.setdefault("pieces", {})[key] = {"banque": bank, "seuil": threshold, "scores": held_out.tolist(),
                                           "images": len(images)}
    state.get("seuils", {}).pop(key, None)
    versions = len(bank) // (len(images) * 1024)
    summary = (f"**{html.escape(name)}** : banque de {thousands(len(bank))} patchs ({len(images)} images"
               + (f", {versions} versions de chaque image" if versions > 1 else "") + "), "
               f"seuil {fr(threshold, 3)} ({k}{'er' if k == 1 else 'e'} plus haut des {len(held_out)} scores obtenus "
               f"en comparant chaque image à la banque des autres, soit {pc(fa)} de fausses alarmes prévues). "
               f"Calcul : {fr(time.perf_counter() - start, 1)} s.\n\n"
               f"La pièce est ajoutée à la liste des catégories de l'onglet « Inspection ». Un exemple cliqué remet "
               f"sa propre catégorie : le choisir, puis reprendre « {html.escape(key)} » dans la liste. "
               f"Le seuil vient de très peu d'images : le recalibrer dès que l'on a plus de pièces saines.")
    choices = category_choices(state)
    return (state, summary, gr.Dropdown(choices=choices, value=key), gr.Dropdown(choices=choices))


# ---------------------------------------------------------------- interface

CSS = """
.verdict {border-radius: 10px; padding: 14px 18px; color: white;}
.verdict-titre {font-size: 1.7em; font-weight: 700;}
.verdict-ligne {font-size: 1.05em; margin-top: 4px;}
.verdict-ok {background: #1e8a4c;}
.verdict-ko {background: #c0392b;}
.verdict-vide {background: #7f8c8d;}
"""

INTRO = """
# Inspection visuelle par détection d'anomalies

Le modèle n'a vu **que des pièces saines**. Pour chaque case d'une grille de 32 x 32 posée sur l'image, il cherche le
morceau le plus proche parmi ceux des pièces saines d'entraînement : la distance est la **carte d'anomalie**, son
maximum est le **score**. Au-dessus du seuil de la catégorie, la pièce est rejetée.
PatchCore (ResNet-18, coreset de 1 %), exécuté par ONNX Runtime sur CPU ; projet de Computer Vision, 2iE, IIAA M1 S7.
"""


def about_markdown():
    cats = CATS.values()
    rows = "\n".join(
        f"| {n} | {c['type']} | {fr(c['seuil'], 3)} | {pc(c['fausses alarmes prévues'])} | {fr(c['auroc image'], 3)} | "
        f"{fr(c['auroc pixel'], 3)} | {pc(c['fausses alarmes test'])} | {pc(c['rappel test'])} |"
        for n, c in CATS.items())
    mean = lambda key: np.mean([c[key] for c in cats])  # noqa: E731
    return f"""
## Le modèle

- **PatchCore** (Roth et al., CVPR 2022) : vecteurs des couches 2 et 3 d'un **ResNet-18** pré-entraîné sur ImageNet,
  moyennés sur un voisinage 3 x 3 ; 1 024 patchs par image de 256 x 256.
- **Banque** : 1 % des patchs des images saines d'entraînement de chaque catégorie, choisis par k-centres glouton (coreset).
- **Score** : distance de chaque patch à son plus proche voisin dans la banque ; carte agrandie en 256 x 256 et lissée
  (σ = 4) ; score de l'image = maximum de la carte.
- **Seuil A** : choisi sur la validation seule (une image saine d'entraînement sur cinq, jamais vue par la banque) :
  k-ième plus haut score, k = max(1, ⌊0,05 (M + 1)⌋), soit au plus 5 % de fausses alarmes prévues (notebook 07).
- **Exécution** : deux modèles ONNX (réseau, puis comparaison à la banque), ONNX Runtime sur CPU, sans GPU ni PyTorch.
  C'est la configuration recommandée par la section 3.6 du journal (notebook 12) : AUROC image 0,978 contre 0,984
  pour la référence (Wide-ResNet-50, coreset de 10 %), pour un calcul 16 à 18 fois plus rapide sur CPU.

## Mesures sur le test de MVTec AD

Recalculées par `demo/preparer.py` avec les fichiers de la démo (moyennes : AUROC image {fr(mean('auroc image'), 3)},
AUROC pixel {fr(mean('auroc pixel'), 3)}, fausses alarmes au seuil A {pc(mean('fausses alarmes test'))},
rappel au seuil A {pc(mean('rappel test'))}).

| Catégorie | Type | Seuil A | Fausses alarmes prévues | AUROC image | AUROC pixel | Fausses alarmes (test) | Rappel (test) |
|---|---|---:|---:|---:|---:|---:|---:|
{rows}

## Limites (sections 3.5 et 3.6 du journal)

- **Le seuil casse avant le modèle** : avec le modèle de référence, un bruit à peine visible (σ = 0,02) fait rejeter
  78 % des pièces saines au seuil A, alors que l'AUROC baisse de 4 points (notebook 11). Après tout changement de prise de vue, recalibrer le seuil
  (onglet « Recalibrer le seuil »).
- **Une image hors de MVTec AD** (autre pièce, autre cadrage, autre éclairage) n'a pas de sens pour une catégorie :
  le modèle compare aux pièces saines de cette catégorie, prises dans les conditions du dataset.
- **Anomalies logiques** (pièce manquante, en trop, mal placée, sans défaut local) : peu vues par une méthode par
  patchs (MVTec LOCO AD, notebook 13).
- **screw** reste la catégorie la plus difficile (pose libre, très petits défauts).

## Données

MVTec AD (licence CC BY-NC-SA 4.0, usage non commercial). Les images d'exemple de `demo/exemples/` et les banques de
`demo/modele/banques/` en sont tirées et restent sous cette licence.
P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, C. Steger, *The MVTec Anomaly Detection Dataset*, IJCV 129(4),
2021, DOI 10.1007/s11263-020-01400-4.
"""


def example_row(e):
    defect = "saine" if e["défaut"] == "good" else f"défaut {e['défaut']}"
    return [str(EXAMPLES_DIR / e["fichier"]), e["catégorie"], f"{e['catégorie']}, {e['rôle']} ({defect})"]


def build_app():
    examples = CONFIG["exemples"]
    first = examples[0]["catégorie"] if examples else INSPECTOR.categories[0]
    with gr.Blocks(title="Inspection visuelle - PatchCore") as app:
        state = gr.State({})
        last = gr.State(None)
        proposal = gr.State(None)
        gr.Markdown(INTRO)
        with gr.Tabs() as tabs:
            with gr.Tab("Inspection", id="inspection"):
                with gr.Row():
                    with gr.Column(scale=4):
                        image = gr.Image(type="filepath", label="Image de la pièce", sources=["upload", "clipboard", "webcam"],
                                         height=300)
                        case = gr.Textbox(label="Exemple choisi", interactive=False, max_lines=1)
                        category = gr.Dropdown(choices=category_choices({}), value=first, label="Catégorie",
                                               info="Le modèle compare l'image aux pièces saines de cette catégorie.")
                        threshold = gr.Slider(label="Seuil de décision")
                        reset = gr.Button("Revenir au seuil de référence", size="sm")
                        with gr.Accordion("Perturber l'image (robustesse, notebook 11)", open=False):
                            kind = gr.Radio(list(PERTURBATIONS), value="aucune", label="Perturbation")
                            level = gr.Slider(visible=False, label="niveau")
                        run = gr.Button("Inspecter", variant="primary")
                    with gr.Column(scale=7):
                        verdict = gr.HTML(EMPTY)
                        maps = gr.Image(label="Cartes", show_label=False, interactive=False, format="png", buttons=["download", "fullscreen"])
                        context = gr.Image(label="Où se place ce score", show_label=False, interactive=False, format="png",
                                           buttons=["download", "fullscreen"])
                        details = gr.Markdown()
                typical = [e for e in examples if "typique" in e["rôle"]]
                errors = [e for e in examples if "typique" not in e["rôle"]]
                gr.Examples(examples=[example_row(e) for e in typical], inputs=[image, category, case],
                            label="Exemples du test de MVTec AD : pour chaque catégorie, l'image saine et l'image "
                                  "défectueuse de score médian (cas typiques, pas les plus faciles)",
                            examples_per_page=10)
                if errors:
                    gr.Examples(examples=[example_row(e) for e in errors], inputs=[image, category, case],
                                label="Erreurs du modèle au seuil A : les fausses alarmes les plus nettes et les défauts "
                                      "les plus manqués du test")

            with gr.Tab("Recalibrer le seuil", id="recalibrer"):
                gr.Markdown("Après un changement de prise de vue (caméra, éclairage, réglage de la ligne), les scores des pièces "
                            "saines se décalent et le seuil A rejette trop de pièces (notebook 11). On recalcule le seuil A sur "
                            "quelques pièces saines prises dans les nouvelles conditions. Pour simuler un changement, on peut "
                            "perturber les images fournies.")
                with gr.Row():
                    with gr.Column():
                        recal_category = gr.Dropdown(choices=category_choices({}), value="bottle" if "bottle" in CATS else first,
                                                     label="Catégorie")
                        recal_files = gr.File(file_count="multiple", file_types=["image"], type="filepath",
                                              label="Images de pièces saines (2 ou plus)")
                        recal_example = gr.Button("Charger le lot d'exemple (10 images saines de validation)", size="sm")
                        recal_kind = gr.Radio(list(PERTURBATIONS), value="aucune", label="Perturbation des images fournies")
                        recal_level = gr.Slider(visible=False, label="niveau")
                        recal_run = gr.Button("Calculer le seuil", variant="primary")
                    with gr.Column():
                        recal_summary = gr.Markdown()
                        recal_plot = gr.Image(label="Scores des images fournies", show_label=False, interactive=False, format="png")
                        recal_apply = gr.Button("Utiliser ce seuil pour l'inspection", variant="primary", visible=False)

            with gr.Tab("Nouvelle pièce (few-shot)", id="piece"):
                gr.Markdown("Une nouvelle pièce s'ajoute sans réentraîner : il suffit d'une banque de ses patchs sains. Avec "
                            "10 images et les augmentations, PatchCore atteint 0,944 d'AUROC image sur MVTec AD (notebook 10). "
                            "Ici, on garde tous les patchs (pas de coreset) et le seuil vient d'une validation croisée : chaque "
                            "image est comparée à la banque des autres.")
                with gr.Row():
                    with gr.Column():
                        piece_name = gr.Textbox(value="bouteille (few-shot)", label="Nom de la pièce")
                        piece_files = gr.File(file_count="multiple", file_types=["image"], type="filepath",
                                              label=f"Images de pièces saines (2 à {MAX_SHOTS})")
                        with gr.Row():
                            piece_example_bottle = gr.Button("Lot d'exemple : bottle", size="sm")
                            piece_example_carpet = gr.Button("Lot d'exemple : carpet", size="sm")
                        mirrors = gr.Checkbox(label="Ajouter les miroirs", info="Seulement si une pièce saine retournée "
                                              "reste saine (textures, objets ronds ; pas un texte imprimé ni un écrou).")
                        quarter_turns = gr.Checkbox(label="Ajouter les quarts de tour",
                                                    info="Seulement si la pièce peut être posée dans tous les sens.")
                        piece_run = gr.Button("Créer la banque", variant="primary")
                    with gr.Column():
                        piece_summary = gr.Markdown()

            with gr.Tab("À propos", id="apropos"):
                gr.Markdown(about_markdown())

        outputs_render = [verdict, maps, context, details]
        analyse_inputs = [image, category, kind, level, state]
        analyse_outputs = [last, threshold] + outputs_render
        for event in (run.click, image.change, category.change, level.release):
            event(analyse, analyse_inputs, analyse_outputs, trigger_mode="always_last")
        image.upload(lambda: "image déposée", None, case)
        kind.input(perturbation_slider, kind, level).then(analyse, analyse_inputs, analyse_outputs)
        threshold.release(set_threshold, [last, threshold, category, state], [state] + outputs_render)
        reset.click(reset_threshold, [last, category, state], [state, threshold] + outputs_render)
        app.load(analyse, analyse_inputs, analyse_outputs)

        recal_kind.change(perturbation_slider, recal_kind, recal_level)
        recal_example.click(healthy_set, recal_category, recal_files)
        recal_run.click(recalibrate, [recal_files, recal_category, recal_kind, recal_level, state],
                        [recal_summary, recal_plot, proposal, recal_apply])
        recal_apply.click(apply_threshold, [proposal, category, state], [state, image, case, category, kind, level]).then(
            analyse, analyse_inputs, analyse_outputs).then(lambda: gr.Tabs(selected="inspection"), None, tabs)

        piece_example_bottle.click(lambda: healthy_set("bottle"), None, piece_files)
        piece_example_carpet.click(lambda: healthy_set("carpet"), None, piece_files)
        piece_run.click(create_piece, [piece_files, piece_name, mirrors, quarter_turns, state],
                        [state, piece_summary, category, recal_category]).then(
            lambda: gr.Tabs(selected="inspection"), None, tabs)
    return app


def verify():
    """Rescore les images d'exemple et compare aux scores calculés par preparer.py."""
    gaps = []
    for e in CONFIG["exemples"]:
        result = INSPECTOR.inspect(load_image(EXAMPLES_DIR / e["fichier"]), e["catégorie"])
        gap = abs(result["score"] - e["score"]) / e["score"]
        gaps.append(gap)
        decision = "rejetée" if result["score"] > e["seuil"] else "acceptée"
        print(f"{e['fichier']:40s} {e['rôle']:15s} score {result['score']:8.4f} (préparation {e['score']:8.4f}, "
              f"écart {gap:.1e}) -> {decision}")
    print(f"Écart relatif max. : {max(gaps):.1e} sur {len(gaps)} exemples")
    return max(gaps) < 1e-3


def setup(folder):
    """Charge le modèle de la démo (dossier qui contient modele/ et exemples/)."""
    global INSPECTOR, CONFIG, CATS, EXAMPLES_DIR
    INSPECTOR = Inspector(Path(folder) / "modele")
    CONFIG = INSPECTOR.config
    CATS = CONFIG["categories"]
    EXAMPLES_DIR = Path(folder) / "exemples"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--dossier", default=str(HERE), help="dossier qui contient modele/ et exemples/")
    parser.add_argument("--partager", action="store_true", help="créer un lien public temporaire (Gradio)")
    parser.add_argument("--verifier", action="store_true", help="contrôler les exemples, sans lancer l'interface")
    args = parser.parse_args()
    setup(args.dossier)
    if args.verifier:
        sys.exit(0 if verify() else 1)
    build_app().launch(server_name="127.0.0.1", server_port=args.port, share=args.partager,
                       allowed_paths=[str(EXAMPLES_DIR)], css=CSS, theme=gr.themes.Soft())


INSPECTOR = CONFIG = CATS = EXAMPLES_DIR = None     # réglés par setup()

if __name__ == "__main__":
    main()
