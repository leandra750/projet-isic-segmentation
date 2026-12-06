# Guide étudiant : entraîner et comprendre le U-Net ISIC

Ce guide accompagne le notebook `entrainement_unet_isic_colab.ipynb`. Il explique comment le lancer dans Colab ou Kaggle, ce que le code entraîne et comment lire ses résultats. Le modèle délimite la lésion pour l’outil de mesure du projet. Il ne pose pas de diagnostic.

## L’idée du modèle

Une image RGB entre dans le réseau. Pour chaque pixel, le modèle renvoie un score, appelé logit. Après une sigmoïde, ce score devient une probabilité d’appartenir à la lésion. Le notebook classe les pixels avec un seuil de 0,5.

Le modèle associe un encodeur ResNet-34 pré-entraîné et un décodeur U-Net. L’encodeur réduit progressivement la résolution et repère des motifs de plus en plus larges. Le décodeur reconstruit le masque à la taille de l’image. À chaque niveau, une connexion de saut apporte au décodeur les détails spatiaux conservés par l’encodeur. Ces détails aident à placer le contour.

Les poids pré-entraînés donnent au ResNet un point de départ appris sur ImageNet. Le décodeur et la sortie binaire apprennent ensuite à délimiter les lésions du jeu ISIC. Le chapitre 2 décrit le chemin contractant et le chemin expansif de U-Net, ainsi que l’intérêt des connexions de saut.

## Les données et leur préparation

Le notebook attend les 300 paires partagées : une image JPEG, un masque PNG et le fichier `split.json`. Les identifiants du split sont conservés tels quels : 200 images pour entraîner, 40 pour choisir le modèle et 60 pour l’évaluation finale.

Toutes les images et tous les masques sont ramenés à 256 × 256. Le notebook redimensionne l’image avec INTER_AREA et le masque avec INTER_NEAREST, qui conserve ses valeurs binaires. La référence suit la convention du dépôt : seuil supérieur à 127, conservation de la plus grande composante et remplissage des trous. Le notebook ne nettoie pas les prédictions avant de les noter.

L’image d’entrée est convertie en RGB, ramenée entre 0 et 1, puis normalisée avec les valeurs attendues par l’encodeur ImageNet. Seules les images d’entraînement reçoivent des rotations à 90 degrés et des retournements horizontaux ou verticaux. La même transformation s’applique au masque, pour qu’il reste aligné avec l’image.

## Pourquoi combiner BCE et Dice

La BCE compare la prédiction et la vérité terrain pixel par pixel. Le fond occupe souvent la majorité de l’image; une BCE seule peut donc accorder trop de poids aux pixels de fond. La perte Dice mesure le recouvrement entre les probabilités et le masque. Le notebook additionne les deux :

```text
perte totale = BCEWithLogits + perte Dice
```

BCEWithLogits prend directement les logits. Elle regroupe la sigmoïde et l’entropie croisée dans une opération numériquement stable. Le chapitre 2 explique aussi les pertes focales, Tversky et Lovász. Elles peuvent faire l’objet d’une variante, mais il faut les comparer séparément avec le même split.

## Lancer l’entraînement sur Colab

1. Le dossier `partage_isic` se trouve à côté du dépôt. Ouvre un terminal dans `/home/aurelien-parfait/Documents/Traitement d'images/Projet`, puis crée l’archive en gardant sa structure. Elle doit contenir `partage_isic/images`, `partage_isic/masks` et `partage_isic/split.json`.

   ```bash
   cd "/home/aurelien-parfait/Documents/Traitement d'images/Projet"
   zip -r partage_isic.zip partage_isic
   ```

2. Dépose l’archive dans Google Drive, dans `MyDrive/ISIC_2018/partage_isic.zip`.
3. Ouvre le notebook dans Colab et choisis un runtime GPU. La première création du ResNet télécharge les poids ImageNet; le runtime doit donc avoir accès à Internet à ce moment-là.
4. Exécute les cellules de haut en bas. La première cellule installe seulement OpenCV ou scikit-image s’ils manquent. Colab fournit déjà PyTorch et torchvision; le notebook évite de les réinstaller pour ne pas remplacer la version adaptée au GPU.
5. Vérifie le nombre de paires affiché. La cellule doit trouver 200, 40 et 60 identifiants, sans doublons ni fichier manquant.
6. Laisse l’entraînement aller jusqu’au meilleur checkpoint de validation ou à l’arrêt anticipé. Le notebook enregistre l’historique et le modèle dans `MyDrive/ISIC_2018/unet_outputs`.
7. Regarde les courbes de perte et de Dice/IoU sur validation, puis l’exemple visuel de validation. Si tu modifies l’architecture ou les réglages, relance l’entraînement et ne consulte pas les scores test pour guider ces choix.
8. Une fois les réglages arrêtés, passe `RUN_FINAL_TEST` à `True` dans la cellule « Évaluation finale sur test » et exécute-la une fois. Elle compare U-Net et Otsu sur les mêmes 60 images.

Si Colab se déconnecte après l’entraînement, le checkpoint reste dans Drive. Après avoir reconnecté Drive, exécute les cellules de préparation des données et de création du modèle, puis la cellule « Reprendre après une déconnexion ». Elle recharge `unet_resnet34_best.pth`. Tu peux alors lancer l’évaluation sans refaire l’entraînement. Sur Kaggle, télécharge d’abord les sorties avant de fermer la session.

## Lancer le notebook sur Kaggle

Ajoute `partage_isic` comme dataset Kaggle, puis attache-le au notebook. Le dossier doit garder ses sous-dossiers `images`, `masks` et son `split.json`. La cellule cherche les datasets attachés sous `/kaggle/input`. Si elle ne trouve pas le tien, indique son chemin dans `MANUAL_DATA_ROOT`, par exemple `/kaggle/input/nom-du-dataset/partage_isic`.

Le ResNet pré-entraîné peut nécessiter Internet au premier lancement. Active l’accès Internet dans les paramètres Kaggle, ou fournis les poids ImageNet dans le dataset. Les fichiers de sortie sont écrits sous `/kaggle/working/isic_unet_outputs`; télécharge-les avant de fermer la session.

## Lire les résultats

Le notebook conserve le meilleur modèle selon le Dice moyen sur validation. La perte d’entraînement seule ne sert pas à choisir le checkpoint. Une perte train qui baisse alors que le Dice validation stagne ou recule signale un possible surapprentissage.

À la dernière étape, Otsu sur le canal L* sert de baseline. Pour chaque image test, le CSV contient le Dice, l’IoU, l’aire, le périmètre de Crofton et la circularité pour les deux méthodes. L’aire et le périmètre sont en pixels. Les indicateurs de forme sont laissés vides pour un masque de moins de 30 pixels, comme dans le code de mesures du projet.

Pour chaque métrique, le notebook calcule l’écart apparié U-Net moins Otsu sur les mêmes images, son IC bootstrap à 95 % et le test de Wilcoxon. Un IC qui ne contient pas zéro signale un écart moyen mesurable. Le plan accepte aussi le test de Wilcoxon apparié. Il ne fixe aucun Dice minimal. Présente également les cas où U-Net n’améliore pas la baseline.

## Estimer l’incertitude

Le décodeur contient des couches dropout. En validation, elles sont désactivées. Dans l’évaluation finale, le notebook effectue dix prédictions en réactivant uniquement ces couches; les BatchNorm restent en mode évaluation. La moyenne des probabilités donne le masque final et l’écart-type des probabilités par pixel donne un indice de dispersion.

Le CSV résume cet indice pour chaque image et compare sa moyenne sur les pixels mal classés et bien classés. Une dispersion plus forte sur les erreurs indique que le réseau hésite davantage dans ces zones. Cette mesure n’est pas une probabilité médicale calibrée.

## Mesures morphologiques et pistes non retenues

Dice et IoU mesurent le recouvrement. Le chapitre 4 ajoute la distance de Hausdorff, ou son 95e centile HD95, pour comparer les contours. Le projet suit aussi des mesures de forme : un bon recouvrement peut coexister avec un périmètre imprécis.

Le chapitre 4 décrit les ouvertures, le remplissage des trous et la suppression des petits fragments comme post-traitements possibles. Il présente aussi le watershed comme une autre méthode de segmentation. Le notebook garde les prédictions U-Net brutes. Pour évaluer un post-traitement, crée une version distincte, règle-la sur train/validation, puis compare-la à U-Net brut et à Otsu. clDice vise surtout les structures fines et tubulaires; BCE + Dice reste le choix pour une lésion compacte. Le chapitre 2 décrit aussi les poids spatiaux de la perte U-Net originale, conçus pour séparer des cellules adjacentes; ils ne sont pas repris ici.

Le seuil de 0,5 est fixé avant le test. Si un seuil différent paraît utile, choisis-le sur validation, ajoute-le comme variante clairement nommée et garde le test pour la comparaison finale.

## Ce que tu peux expliquer à l’oral

- Le chemin descendant réduit la résolution et apprend le contexte; le chemin montant reconstruit le masque.
- Les connexions de saut réinjectent les détails de position nécessaires aux contours.
- L’encodeur ResNet-34 commence avec des poids ImageNet; le décodeur apprend les masques ISIC.
- BCE fournit une supervision pixel par pixel; Dice accorde plus d’importance au recouvrement de la lésion.
- Les augmentations, l’arrêt anticipé et le choix du meilleur Dice validation limitent le surapprentissage.
- U-Net et Otsu sont comparés image par image sur le même split. Dice, IoU et les mesures de forme racontent des aspects différents.
- Les passages répétés avec dropout mesurent la dispersion des sorties du modèle. Ils ne donnent pas une certitude clinique.

## Références des chapitres

- Chapitre 2, section 9.2 : Long, Shelhamer et Darrell, *Fully Convolutional Networks for Semantic Segmentation*, CVPR, 2015.
- Chapitre 2, sections 9.3 et 9.4 : Ronneberger, Fischer et Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI, 2015, LNCS 9351, pages 234–241. Architecture et connexions de saut; BCE, Dice et pertes alternatives.
- Chapitre 2, section 9.9 : liens entre apprentissage profond, champ réceptif et régularisation spatiale.
- Chapitre 4, section 4.6.2 : aire, périmètre, circularité, solidité et excentricité.
- Chapitre 4, section 4.7.4 : pondération des pertes, clDice et post-traitement morphologique après segmentation.
- Chapitre 4, section 4.8.1 : Dice, IoU, Hausdorff/HD95 et métriques de topologie.
- Franchi, Fehri et Yao, *Deep Morphological Networks*, Pattern Recognition, 102, 107246, 2020 : une piste pour intégrer des opérations morphologiques apprenables.
- Shit et al., *clDice: A Novel Topology-Preserving Loss Function for Tubular Structure Segmentation*, CVPR, 2021.
- Documentation torchvision sur [ResNet-34 pré-entraîné](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet34) et documentation PyTorch sur [BCEWithLogitsLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html).
