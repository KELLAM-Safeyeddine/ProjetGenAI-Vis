# Présentation

Je réalise ce projet pour agrandir une petite image en limitant les détails
inventés. Je compare une interpolation bicubique, un petit CNN, un GAN léger
et une diffusion légère sur les mêmes paires basse et haute résolution.
J'ai implémenté les méthodes et le protocole d'évaluation. J'ai exécuté le
notebook de référence de bout en bout sur CPU et vérifié les gradients, les
boucles d'entraînement sur données synthétiques et la démo. Je poursuis les
expériences sur ma RTX 5060 Laptop de 8 Go avec PyTorch CUDA 12.8. L'exécution
sur Colab/Kaggle reste à vérifier.

# Installation

J'utilise Python 3.10 à 3.12. Depuis un terminal authentifié auprès de GitHub,
je récupère le dépôt puis j'installe les dépendances :

```bash
git clone https://github.com/KELLAM-Safeyeddine/ProjetGenAI-Vis.git
cd ProjetGenAI-Vis
python -m venv .venv
```

J'active l'environnement avec `source .venv/bin/activate` sous Linux, ou
`.\.venv\Scripts\Activate.ps1` dans PowerShell, puis j'exécute :

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==2.2.4 Pillow==11.1.0 PyYAML==6.0.2 scikit-image==0.25.2 lpips==0.1.4 gradio==5.23.3 psutil==7.0.0 matplotlib==3.10.1 huggingface-hub==0.30.2 pydantic==2.10.6
```

Sur Colab ou Kaggle, je place le dépôt dans `/content/ProjetGenAI-Vis` ou
`/kaggle/working/ProjetGenAI-Vis`, j'active Internet et un GPU, puis j'ouvre
les notebooks numérotés dans l'ordre. Ils contiennent l'installation des
dépendances. Le dépôt étant privé pendant le travail, son téléchargement
demande mon accès GitHub. LPIPS télécharge les poids AlexNet au premier appel.
Pour ma RTX 5060 Laptop de 8 Go, j'utilise la distribution CUDA 12.8, qui
prend en charge son architecture Blackwell. Le pilote NVIDIA est déjà installé.
Les premières mesures CPU ci-dessous ont été faites avec PyTorch 2.6.0 CPU.

# Lancement

Depuis la racine, je télécharge 300 images DIV2K d'entraînement, 50 de
validation et les jeux de test séparés :

```bash
python data/telecharger.py --train-images 300 --seed 42
```

Je lance ensuite les entraînements successivement. Le GAN utilise le CNN
comme initialisation :

```bash
python -m src.entrainement --config configs/cnn.yaml --device cuda
python -m src.entrainement --config configs/gan.yaml --device cuda
python -m src.entrainement --config configs/diffusion.yaml --device cuda
```

Je teste les quatre méthodes sur Set5 et Set14 avec la même machine :

```bash
python -m src.evaluation --configs configs/bicubique.yaml configs/cnn.yaml configs/gan.yaml configs/diffusion.yaml --device cuda
```

Pour mesurer la référence seule sur CPU, je peux exécuter :

```bash
python data/telecharger.py --only test
python -m src.evaluation --configs configs/bicubique.yaml --device cpu
```

Après inspection des références HR et des sorties, je renseigne les cas
observés dans `catalogue_cases` des configurations, puis je génère le catalogue :

```bash
python -m src.evaluation --configs configs/cnn.yaml configs/gan.yaml configs/diffusion.yaml --catalogue
```

Je lance la démo locale avec :

```bash
python -m demo.app
```

Sur Colab, le notebook de démo ouvre un lien Gradio temporaire. Les méthodes
apprises nécessitent les checkpoints locaux. Je conserve les données, les
poids et les journaux hors de Git. Avant chaque push, je vérifie `git status`
et la liste `git ls-files`.

# Résultats principaux

J'ai évalué la référence bicubique ×2 sur les 5 images de Set5 et les 14
images de Set14, sur CPU Windows avec 10 threads. Les modèles appris ne sont
pas encore entraînés. Les cases non mesurées restent vides.

| Méthode | Jeu | PSNR (dB) | SSIM | LPIPS | Temps (ms/image) | RAM / VRAM (Mio) |
| --- | --- | --- | --- | --- | --- | --- |
| Bicubique ×2 | Set5 | 32,0878 | 0,9124 | 0,1355 | 1,701 | 815,07 / sans GPU |
| Bicubique ×2 | Set14 | 28,7363 | 0,8485 | 0,2024 | 2,846 | 865,24 / sans GPU |
| CNN | Set5 / Set14 | — | — | — | — | — |
| GAN | Set5 / Set14 | — | — | — | — | — |
| Diffusion | Set5 / Set14 | — | — | — | — | — |

Les valeurs exactes et le matériel sont conservés dans
[le tableau des mesures](results/metriques.csv). La RAM correspond au pic
RSS du processus, bibliothèques et réseau LPIPS chargés inclus. Ces mesures
CPU ne valident pas le budget GPU du projet. La réduction Pillow et les
métriques RGB diffèrent du protocole MATLAB/Y de certaines publications.

![Comparaison bicubique et référence HR avec zoom, Set5 image 001](results/figures/bicubique_Set5_001_x2.png)

La figure et [la sortie correspondante](results/exemples/bicubique_Set5_001_x2.png)
proviennent de Set5, distribué dans le dépôt SelfExSR cité dans la fiche des données.

Le protocole RGB, le chronométrage et les limites des mesures mémoire sont
décrits dans la [fiche du modèle](docs/fiche_modele.md). Je garde les
figures, tableaux et exemples finaux dans [results/](results/). Le rapport
de 6 à 8 pages sera dans [report/](report/) après les expériences ; il n'est
pas encore produit. Le catalogue d'hallucinations et la vidéo restent à réaliser.

# Structure du dépôt

- `notebooks/` : données, référence, modèles, évaluation et démo, dans cet ordre.
- `src/` : chargement, modèles, entraînement, inférence et métriques.
- `configs/` : paramètres des quatre méthodes, ×2 par défaut.
- `data/` : téléchargement et fiche ; images locales ignorées.
- `results/` : figures, tableaux, exemples et catalogue retenus.
- `demo/` : application ; vidéo à produire.
- `report/` : rapport final à produire.
- `docs/` : licences, fiche du modèle et réflexion éthique.
