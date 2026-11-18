# Présentation

Je réalise ce projet pour agrandir une petite image en limitant les détails
inventés. J'ai comparé une interpolation bicubique, un petit CNN, un GAN léger
et une diffusion légère en ×2. J'ai entraîné les trois réseaux sur 300 images
DIV2K, avec 50 images de validation, puis je les ai testés sur Set5 et Set14.
Les exécutions ont utilisé ma RTX 5060 Laptop de 8 Go. Les notebooks sont
préparés pour Colab/Kaggle ; je ne les ai pas exécutés sur ces plateformes.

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

J'ai obtenu les mesures suivantes sur la RTX 5060 Laptop, avec les mêmes
paires de test et le même protocole pour les quatre méthodes.

| Méthode ×2 | Jeu | PSNR (dB) | SSIM | LPIPS | Temps (ms/image) | RAM / GPU total (Mio) |
| --- | --- | --- | --- | --- | --- | --- |
| Bicubique | Set5 | 32,0878 | 0,9124 | 0,1355 | 0,51 | 1191,9 / 138 |
| Bicubique | Set14 | 28,7363 | 0,8485 | 0,2024 | 0,57 | 1027,4 / 138 |
| CNN | Set5 | 32,8725 | 0,9223 | 0,0968 | 8,51 | 1297,9 / 142 |
| CNN | Set14 | 29,3812 | 0,8668 | 0,1566 | 11,82 | 1307,4 / 142 |
| GAN | Set5 | 33,0102 | 0,9238 | 0,0919 | 9,11 | 1309,9 / 142 |
| GAN | Set14 | 29,4662 | 0,8690 | 0,1507 | 13,02 | 1311,4 / 142 |
| Diffusion | Set5 | 27,2395 | 0,6521 | 0,3138 | 434,63 | 1217,9 / 228 |
| Diffusion | Set14 | 25,8324 | 0,6299 | 0,2945 | 780,57 | 1266,3 / 228 |

Le GAN obtient les meilleurs scores moyens de qualité dans cette expérience.
La diffusion est plus lente et moins fidèle avec ce budget ; j'observe du
grain ajouté et des raccords de tuiles dans ses sorties.

La RAM est le pic RSS du processus, bibliothèques et LPIPS chargés inclus.
Le GPU total est échantillonné avec nvidia-smi et inclut le contexte CUDA.
Les pics de tenseurs PyTorch figurent séparément dans [le tableau complet](results/metriques.csv).
Pendant les entraînements, le pic GPU total observé a atteint 371 Mio ;
le pic PyTorch maximal était de 114,41 Mio. Les [budgets et durées](results/entrainement.csv)
proviennent des journaux réels. Le GAN réutilise le CNN : son coût complet
inclut 8,33 min de préentraînement et 4,38 min de phase adversariale.

![Comparaison des quatre méthodes et de la HR, Set5 image 001](results/figures/comparaison_methodes.png)

Je conserve les [résultats finaux](results/) et le [rapport de sept pages](report/rapport.pdf).
Les comparaisons avec zoom sont disponibles pour le [bicubique](results/figures/bicubique_Set5_001_x2.png),
le [CNN](results/figures/cnn_Set5_001_x2.png), le [GAN](results/figures/gan_Set5_001_x2.png)
et la [diffusion](results/figures/diffusion_Set5_001_x2.png). Les [images générées](results/exemples/)
correspondent à ces figures. Les exemples Set5/Set14 proviennent de la distribution SelfExSR citée dans la fiche des données.

Le [catalogue visuel](results/catalogue_hallucinations.pdf) présente trois cas annotés.
La [vidéo](demo/demonstration.mp4) montre le chargement, le choix des méthodes et le zoom.
Le [protocole détaillé](docs/fiche_modele.md) précise les métriques, les mesures mémoire et leurs limites.
La réduction Pillow et les mesures RGB diffèrent des protocoles publiés MATLAB/Y.

# Structure du dépôt

- `notebooks/` : données, référence, modèles, évaluation et démo, dans cet ordre.
- `src/` : chargement, modèles, entraînement, inférence et métriques.
- `configs/` : paramètres des quatre méthodes, ×2 par défaut.
- `data/` : téléchargement et fiche ; images locales ignorées.
- `results/` : figures, tableaux, exemples et catalogue retenus.
- `demo/` : application et vidéo.
- `report/` : rapport final de sept pages.
- `docs/` : licences, fiche du modèle et réflexion éthique.
