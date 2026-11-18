# Fiche du modèle

État : les trois réseaux ont été entraînés et évalués en ×2 sur la RTX 5060
Laptop de 8 Go. Les 20/10/30 époques CNN/GAN/diffusion sont terminées.
Le pic GPU total observé pendant ces entraînements est de 371 Mio ; le pic
PyTorch est de 114,41 Mio. Les exécutions Colab/Kaggle restent non effectuées.
Les mesures finales sont dans results/metriques.csv et results/entrainement.csv.

Je compare quatre méthodes avec un facteur ×2 par défaut. Le facteur ×4 est
accepté en modifiant les configurations et les noms des checkpoints ; il
nécessite de nouveaux entraînements et une évaluation séparée.

| Méthode | Architecture et objectif |
| --- | --- |
| Bicubique | Interpolation PyTorch, align_corners=False, sortie bornée à [0,1] |
| CNN | 32 canaux, 4 blocs résiduels, PixelShuffle, résidu ajouté au bicubique ; perte L1 |
| GAN | Même générateur, initialisé avec le CNN ; petit discriminateur à 3 convolutions stridées ; L1 + 0,001 × perte adversariale |
| Diffusion | Débruiteur à deux résolutions, 32/64 canaux, conditionnement bicubique et temps ; prédiction du bruit sur le résidu HR ; 200 pas, échantillonnage DDIM en 20 étapes |

Les paramètres sont dans les quatre fichiers de `configs/`. J'utilise des
mini-lots de patchs HR 128 × 128 (8 pour CNN/GAN, 4 pour diffusion), AMP sur
CUDA, et des tuiles à l'inférence. Chaque époque utilise deux patchs aléatoires
par image d'entraînement pour limiter le coût de décodage. L'allocateur PyTorch
est plafonné à min(85 % de la VRAM physique, 11 Gio) pour laisser une marge
au contexte CUDA, notamment sur la RTX 5060 Laptop de 8 Go. Ce plafond est complété par les mesures des tenseurs PyTorch et du GPU entier
pendant les exécutions ; leurs limites sont précisées ci-dessous.

Les poids sont sélectionnés sur le PSNR RGB moyen des cinq patchs fixes de
chacune des 50 images de validation DIV2K. La sélection du GAN sur la fidélité
peut favoriser des poids moins riches en détails ; je conserve ce même
critère pour les trois réseaux. Aucun choix de poids ne doit utiliser Set5/Set14.
Les checkpoints locaux contiennent la configuration, l'époque, la sélection
des données, les versions et la mesure de validation ; ils sont exclus de Git.

Le test mesure PSNR et SSIM sur RGB float32 [0,1], en retirant un bord égal
au facteur d'agrandissement. SSIM utilise une fenêtre gaussienne de 11 pixels,
sigma 1,5, sans correction de covariance d'échantillon. LPIPS utilise AlexNet
v0.1, les entrées converties dans [-1,1] et le même retrait de bord.
LPIPS est calculé sur CPU après le chronométrage.

Le temps inclut les tuiles et le rapatriement du résultat sur CPU, après
2 préchauffages et avec 5 répétitions. Je rapporte la moyenne, entre images,
de la médiane de ces répétitions. La lecture des images, le chargement des
poids, les métriques et l'écriture des figures en sont exclus. La RAM est le
pic RSS du processus échantillonné toutes les 2 ms pendant l'inférence ; elle
inclut les bibliothèques et LPIPS déjà chargés et peut manquer des pics brefs.
Les pics VRAM alloués et réservés sont ceux de PyTorch, poids inclus ; ils
n'incluent pas le contexte CUDA ni les allocations d'autres bibliothèques.
Un second indicateur échantillonne la mémoire totale du GPU avec nvidia-smi
toutes les 500 ms et avant/après l'inférence ; il inclut le contexte et les
autres processus graphiques, et peut manquer un pic bref. L'entraînement
conserve également ce pic dans ses journaux locaux.
Les lignes CPU n'ont pas de valeur VRAM. Les versions, la graine, les empreintes
et le matériel sont conservés dans `results/metriques.csv` après une évaluation.

Les tuiles peuvent laisser des raccords, surtout pour la diffusion. Le bruit
initial est fixé par la graine, mais le résultat dépend aussi du découpage et
des versions logicielles. Une amélioration de LPIPS ne prouve pas la fidélité
des structures. Les usages prévus sont la comparaison pédagogique et la
visualisation ; les sorties ne constituent pas une preuve de détails absents
de l'entrée. Le catalogue nécessite des observations visuelles sur les références HR.

Le GAN est initialisé à partir du CNN. Sa durée de 4,38 min concerne la phase
adversariale ; son coût complet inclut les 8,33 min du CNN, soit 12,71 min.
Le catalogue comprend trois observations visuelles sur la diffusion : petits
caractères déformés, raccords dans l'eau et grain dans un fond blanc. Les
raccords sont des artefacts d'assemblage ; ils sont distingués des détails
produits par l'apprentissage. Aucun taux global d'hallucinations n'est mesuré.
