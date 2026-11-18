# Réflexion éthique

Je cherche à agrandir des images tout en distinguant une restitution fidèle
d'un détail plausible. Une image plus nette peut contenir des lettres, des
lignes ou des textures qui n'existent pas dans la référence. Je ne présenterai
pas ces structures comme des informations récupérées avec certitude.

PSNR et SSIM mesurent la fidélité au couple de test ; LPIPS mesure une proximité
perçue. Aucun des trois ne suffit à démontrer qu'un texte ou une structure
est correct. Je comparerai les mêmes régions au bicubique et à la HR, avec le
même zoom, et décrirai les différences observables dans le catalogue.
Une carte d'erreur ne suffit pas à qualifier une hallucination.

Les cas sont consignés dans le champ catalogue_cases des configurations.
chaque cas renseigné doit préciser `image` (par exemple `Set14/003.png`),
`box` ([gauche, haut, droite, bas] en pixels HR), `category` (texte, lignes ou
textures) et `observation` (ce que la prédiction ajoute par rapport à la HR).
Une catégorie décrit le cas constaté ; elle ne doit pas être déduite du seul
nom de l'image. Trois observations visuelles sont désormais consignées dans la configuration
de diffusion et dans le catalogue : texte déformé, raccords de tuiles et grain
ajouté au fond blanc. Il ne s'agit pas d'une annotation indépendante ni d'un
taux global d'hallucinations.

DIV2K réduit et les deux petits jeux de test ne représentent ni toutes les
populations, ni toutes les images dégradées. Je limiterai mes conclusions à
ce protocole et aux domaines observés. Les images médicales, les documents
officiels et les preuves photographiques exigent une fidélité que ce projet
ne démontre pas.

Je ne redistribue pas les photographies sources ni les poids téléchargés.
Les exemples finaux doivent garder leur attribution et leur contexte de
recherche. La démo locale reçoit les images sur la machine qui l'héberge ;
un lien Gradio partagé les transmet au serveur de la session. Je n'utiliserai
pas de photos sensibles pour la démonstration.

Les expériences non exécutées restent identifiées comme telles. Je ne
remplacerai pas les mesures de mémoire, les scores ou les observations
manquantes par des estimations présentées comme des résultats.
