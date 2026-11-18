# Licences et sources

Le dépôt contient mon implémentation pédagogique. Je n'attribue pas de licence
de redistribution à mon code à ce stade. Les dépendances conservent leurs
licences propres ; leurs textes sont fournis dans les distributions installées.

| Élément | Source et conditions |
| --- | --- |
| DIV2K | [Site des auteurs](https://data.vision.ee.ethz.ch/cvl/DIV2K/) : recherche académique uniquement ; droits des images détenus par les propriétaires originaux |
| Set5 / Set14 | [Distribution SelfExSR](https://github.com/jbhuang0604/SelfExSR) ; jeux attribués respectivement à Bevilacqua et al. (BMVC 2012) et Zeyde et al. (2010) ; aucune licence générale des images n'est présumée |
| PyTorch | [Licence](https://github.com/pytorch/pytorch/blob/main/LICENSE), BSD et notices tierces |
| torchvision | [Licence](https://github.com/pytorch/vision/blob/main/LICENSE), BSD |
| LPIPS | [Licence des auteurs](https://github.com/richzhang/PerceptualSimilarity/blob/master/LICENSE), BSD à deux clauses ; poids AlexNet chargés séparément via torchvision |
| NumPy | [Licence](https://github.com/numpy/numpy/blob/main/LICENSE.txt), BSD |
| Pillow | [Licence](https://github.com/python-pillow/Pillow/blob/main/LICENSE), HPND et notices tierces |
| PyYAML | [Licence](https://github.com/yaml/pyyaml/blob/main/LICENSE), MIT |
| scikit-image | [Licence](https://github.com/scikit-image/scikit-image/blob/main/LICENSE.txt), BSD et notices tierces |
| Matplotlib | [Licence](https://matplotlib.org/stable/project/license.html), licence Matplotlib et notices |
| Gradio | [Licence](https://github.com/gradio-app/gradio/blob/main/LICENSE), Apache-2.0 |
| psutil | [Licence](https://github.com/giampaolo/psutil/blob/master/LICENSE), BSD |

Les bibliothèques sont installées et appelées, sans copie de leur code dans
ce dépôt. Les licences du code ne constituent pas une autorisation générale
de redistribution des images ou des poids préentraînés. Les données et les
poids restent locaux. Les exemples dérivés destinés au rapport gardent une
attribution à leur jeu source ; le dépôt GitHub reste privé pendant le travail.

Références méthodologiques :

- Agustsson et Timofte, DIV2K / NTIRE 2017, [site du jeu](https://data.vision.ee.ethz.ch/cvl/DIV2K/).
- Huang, Singh et Ahuja, Single Image Super-Resolution from Transformed Self-Exemplars, CVPR 2015, [dépôt](https://github.com/jbhuang0604/SelfExSR).
- Zhang et al., The Unreasonable Effectiveness of Deep Features as a Perceptual Metric, CVPR 2018, [article et code](https://github.com/richzhang/PerceptualSimilarity).
- Ho et al., Denoising Diffusion Probabilistic Models, 2020, [article](https://arxiv.org/abs/2006.11239).
- Song et al., Denoising Diffusion Implicit Models, 2020, [article](https://arxiv.org/abs/2010.02502).
