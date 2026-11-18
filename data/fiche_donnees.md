# Fiche des données

Je prépare une sélection reproductible de DIV2K : 300 images d'entraînement et
50 images de validation par défaut. Le script accepte de 200 à 400 images
d'entraînement. Avec la graine 42, il tire sans remise dans les identifiants
0001–0800 pour l'entraînement et 0801–0900 pour la validation.

Source : [DIV2K, site des auteurs](https://data.vision.ee.ethz.ch/cvl/DIV2K/).
Le script lit les archives HR avec des plages HTTP et extrait uniquement les
images sélectionnées, avec quatre workers et un tampon de 1 Mio par worker.
Les images sont écrites sur disque au fur et à mesure ; les CRC ZIP sont
vérifiés avant de finaliser les fichiers. L'index de l'archive et quelques
octets de tampon supplémentaires sont également transférés. Le script ne
charge jamais l'archive ni le jeu d'images complet en RAM et ne conserve pas
d'archive complète sur disque.
Le transfert utilise le [miroir DeepInv](https://huggingface.co/datasets/deepinv/DIV2K),
révision `7c7ec3ce2d21e61e9791b4756920d08f8fd8ea46`. Pour chaque image,
le CRC et la taille sont comparés à l'index ZIP du serveur DIV2K officiel ;
le CRC des octets extraits est ensuite vérifié par le lecteur ZIP. Le manifeste
enregistre également ce miroir et les empreintes SHA-256 locales.

Les images restent dans `data/DIV2K/train/HR/` et `data/DIV2K/valid/HR/`.
`data/selection_div2k.json`, ignoré par Git, contient les identifiants, la graine
et les empreintes SHA-256. Changer de sélection exige un dossier de données
vide, pour éviter d'accumuler plusieurs sélections.

J'extrais un patch HR de 128 × 128 pixels par élément du mini-lot ; 192 × 192
est également accepté. Les retournements et rotations de 90 degrés concernent
l'entraînement uniquement. Le patch LR est créé ensuite avec la réduction
bicubique Pillow ×2 ou ×4. Je n'enregistre pas les paires et je ne garde pas
de cache des images décodées. Chaque worker ouvre une image à la fois.
La validation utilise cinq patchs fixes par image : les quatre coins et le centre.

Set5 et Set14 sont téléchargés séparément dans `data/Set5/HR/` et
`data/Set14/HR/`. Ils servent uniquement au test final sur les images entières.
Source : [dépôt des auteurs de SelfExSR](https://github.com/jbhuang0604/SelfExSR),
révision `8f6dd8c1d20cb7e8792a7177b4f6fd677633f598`, fichiers HR du dossier
`image_SRF_2`. Ces références sont déjà recadrées par le distributeur ; elles
ne doivent pas être présentées comme les fichiers originaux non recadrés.
Le script reconstruit toutes les LR avec le même opérateur Pillow, y compris
pour le test, après retrait à droite et en bas des pixels non divisibles par
le facteur. `data/selection_test.json` conserve les empreintes et la révision.
Ce protocole n'est pas directement comparable aux scores publiés avec les LR
MATLAB et une mesure sur la luminance Y.

Les photographies représentent des scènes, des personnes, des animaux et des
objets ; elles ne couvrent pas tous les domaines d'utilisation possibles.
Les réductions synthétiques ne reproduisent pas tous les défauts d'une vraie
petite image. Les droits et les limites de redistribution sont décrits dans
`docs/licences.md`. Aucune image ni aucun manifeste local n'est versionné.
