# Pourquoi ces choix pour la partie S

Ce texte accompagne le notebook U-Net. Il explique le rôle du modèle, le choix de chaque étape et les résultats qu’il faudra produire après l’entraînement. Le projet délimite une lésion pour en mesurer la forme. Il ne cherche pas à diagnostiquer une maladie.

## Ce que le réseau doit apprendre

Le réseau reçoit une photo dermoscopique et produit un masque binaire : chaque pixel reçoit une valeur « peau » ou « lésion ». Ce masque pourra ensuite entrer dans le même calcul de surface et de forme que les masques produits par les autres méthodes du projet.

La baseline actuelle, V0, utilise Otsu sur le canal L* de l’image Lab. Cette méthode choisit un seuil de luminosité. Elle sert de point de départ et de comparaison. Dans le fichier de résultats partagé, son Dice moyen sur les 60 images test vaut 0,584 et son IoU moyen vaut 0,459. Ce sont des résultats de V0, pas ceux du U-Net. Le notebook n’a pas encore été entraîné.

## Pourquoi U-Net avec ResNet-34

U-Net descend dans l’image pour repérer le contexte, puis remonte pour dessiner le masque à la taille d’origine. Les connexions de saut transmettent au décodeur des détails récupérés plus tôt. Elles aident le modèle à placer le contour après les réductions de résolution.

L’encodeur est un ResNet-34 initialisé avec des poids ImageNet. Il commence donc avec des filtres déjà entraînés à repérer des formes dans des images. Le modèle ajuste ces poids sur les images ISIC. Comme le split ne contient que 200 images d’entraînement, ce point de départ peut aider l’apprentissage. On ne peut toutefois pas affirmer qu’il améliore le résultat sans le mesurer.

Une autre possibilité serait d’entraîner l’U-Net original depuis des poids aléatoires. Ce serait une comparaison utile, mais il faut la traiter comme une expérience séparée. Changer à la fois le réseau, la perte et le split empêcherait de savoir ce qui a produit un gain.

## Pourquoi cette perte et ces réglages

La BCE compare la réponse du réseau pixel par pixel à la référence. Le Dice compare le recouvrement global entre les deux masques. Le notebook additionne ces pertes : la première donne un retour local sur chaque pixel, la seconde garde l’attention sur la forme de la lésion, qui occupe souvent une partie plus petite de l’image que le fond.

Les images sont redimensionnées à 256 × 256 pour reprendre le protocole commun. Le masque utilise l’interpolation au plus proche pour ne pas créer de valeurs grises entre peau et lésion. Le notebook nettoie le masque de référence selon la convention du dépôt, en gardant sa plus grande composante et en remplissant ses trous. Il note les prédictions sans leur appliquer ce nettoyage : si un post-traitement aide, son effet doit être mesuré comme une version séparée.

Les retournements et rotations à 90 degrés s’appliquent uniquement aux images d’entraînement, avec la même transformation sur le masque. Ils créent des exemples orientés différemment sans changer la réponse attendue. Les 40 images de validation servent à choisir le checkpoint. Le notebook garde celui qui obtient le meilleur Dice de validation et arrête si ce score cesse de progresser. Les 60 images test restent de côté jusqu’au réglage final.

## Comment le projet jugera le résultat

U-Net et V0 doivent passer sur les mêmes 60 identifiants. Pour chaque image, le notebook calcule Dice et IoU, puis le projet peut comparer aussi les mesures de forme : surface, périmètre et circularité. Le dépôt de C contient d’autres mesures, dont la solidité, l’asymétrie et l’irrégularité du bord. L’intégration finale devra conserver la même définition et la même résolution que le reste du pipeline.

La décision se fait sur les différences par image entre U-Net et V0, avec un intervalle bootstrap à 95 % et le test apparié de Wilcoxon. Le plan ne fixe pas de Dice minimal. Il demande de conserver une modification seulement si son gain est mesurable selon le protocole retenu. Une amélioration qui ne passe pas ce critère reste un résultat à présenter, pas une raison de modifier le test ou de cacher les cas difficiles.

Les tailles calculées sont en pixels. Le jeu ne fournit pas d’échelle standard permettant de convertir le périmètre ou la surface en millimètres. Les mesures décrivent donc les masques à 256 × 256 et ne constituent pas une mesure physique absolue.

## Pourquoi regarder l’incertitude

Le plan propose une mesure de répétabilité ou une analyse d’incertitude après l’évaluation du U-Net. Le notebook choisit une estimation par dropout : il garde les couches Dropout du décodeur actives pendant dix prédictions. Leur moyenne forme le masque final; leur écart-type par pixel indique où les prédictions varient.

Cet écart-type peut montrer si le réseau hésite davantage autour des pixels mal classés. Il ne donne pas une probabilité clinique calibrée. Si le temps manque, cette analyse reste secondaire : l’évaluation rigoureuse de U-Net face à V0 passe d’abord.

## Les autres méthodes possibles

Le chapitre 2 présente les réseaux FCN et plusieurs pertes, dont Focal, Tversky et Lovász. Le chapitre 4 mentionne le watershed, les opérations morphologiques et clDice. Ces choix répondent à des besoins différents : clDice vise les structures fines et tubulaires; le watershed sépare des régions voisines; une ouverture ou un remplissage peut nettoyer un masque. On peut les étudier ensuite, chacun comme une variante identifiée, sur le même split.

Le U-Net original utilise aussi des poids spatiaux pour mieux séparer des cellules adjacentes. Le notebook ne reprend pas cette pondération. Le jeu porte sur des lésions entières et le pipeline a déjà fixé la préparation des masques; toute nouvelle pondération doit donc être justifiée par une ablation, pas ajoutée silencieusement.

## Après l’exécution sur Colab

Il faudra reporter les résultats réels du notebook, vérifier que les 60 identifiants test correspondent à ceux de V0, calculer l’écart apparié avec son intervalle et son test, puis compléter les mesures de forme prévues par le projet. Le CSV du notebook est séparé du `experiments/results.csv` partagé. Cette intégration et la reproduction dans `run_all.py` restent à faire avant de présenter le résultat comme une version complète du pipeline.

## Sources

- Groupe SDIA4, *Plan de travail du groupe*, surtout les sections 1, 2, 3 et 7. Le plan fixe l’objectif, le split, la règle de comparaison, les responsabilités de S et la limite de dix pages.
- Ronneberger, Fischer et Brox (2015), *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015, [doi:10.1007/978-3-319-24574-4_28](https://doi.org/10.1007/978-3-319-24574-4_28).
- He, Zhang, Ren et Sun (2016), *Deep Residual Learning for Image Recognition*, CVPR, [publication CVF](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html).
- Documentation officielle de [ResNet-34 dans torchvision](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet34) et de [BCEWithLogitsLoss dans PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html).
- Chapitre 2, sections 9.2 à 9.4, et chapitre 4, sections 4.6.2, 4.7.4 et 4.8.1, fournis avec le projet.
- Projet, `experiments/results.csv`, version `V0_otsu_L`, split `test` (60 images).
