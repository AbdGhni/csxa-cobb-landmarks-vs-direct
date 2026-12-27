# Protocole, fixé avant tout entraînement

## Question
L'angle de Cobb C2-C7 mesure la courbure du cou sur une radiographie de profil : c'est la différence de pente entre la plaque inférieure de la vertèbre C2 et celle de C7.

**Pour le mesurer automatiquement, vaut-il mieux repérer les coins des vertèbres puis calculer l'angle, ou demander directement l'angle à un réseau ?**

Repérer les points donne un résultat vérifiable à l'œil. Mais la plaque de C2 mesure environ 48 pixels et celle de C7 environ 55 : une petite erreur de position devient une grande erreur d'angle.

## Données
Cervical Spine X-ray Atlas V3.0 (Ran et al., Scientific Data, 2024, CC BY 4.0), 4 963 radiographies de profil de l'hôpital Dongzhimen, Pékin, avec 23 points repères posés à la main. Images : copie `MartialTerran/Cervical_Spine_X-ray_Atlas_CSXA_V3.0` sur Hugging Face, dont les deux archives ont les sommes MD5 annoncées par cette copie. L'angle recalculé à partir des points redonne celui du tableau d'origine (écart maximal 0,03°).

**Doublons.** Au moins 89 paires de fichiers montrent la même radiographie, recadrée autrement et annotée séparément. Repérage (`src/doublons.py`) : présélection sur des miniatures (corrélation de plus de 0,92 parmi les 4 plus proches voisins, ou de plus de 0,98), puis corrélation des détails en 512 × 416 après recalage, seuil 0,5 (aucune paire présélectionnée entre 0,3 et 0,57). Des doublons ont pu échapper à la présélection. Quatre paires parmi les moins ressemblantes et trois autres ont été vérifiées à l'œil. Une seconde recherche, sur toutes les paires d'images recalées sur leurs points, a trouvé quatre paires proches sans être identiques, peut-être deux clichés d'un même patient ; une seule était à cheval sur les deux jeux, et son image d'entraînement (2707132) a été écartée. Restent 4 877 radiographies distinctes.

**Découpage au hasard, par radiographie distincte** : 1 000 au test, un seul exemplaire de chacune ; 3 943 images à l'entraînement ; 20 images écartées. Le jeu ne donne pas d'identifiant de patient : deux clichés différents d'un même patient peuvent se trouver des deux côtés.

Vu avant ce protocole : distribution des angles et des courbures, angles des paires en double. Aucun réseau n'a été entraîné.

## Ce que l'on sait sans aucun modèle (`src/reference.py`)
- La même radiographie annotée deux fois donne des angles qui diffèrent de 2,1° en moyenne [1,7 ; 2,5], médiane 1,4°, plus de 5° dans 7 paires sur 89. Si les erreurs des deux annotations sont indépendantes, gaussiennes et de même ampleur, un modèle parfait aurait donc environ 1,5° d'erreur moyenne face à une seule annotation (2,1/√2). On ne sait pas si elles sont de la même personne ; si l'une a servi à l'autre, l'imprécision réelle est plus grande. Ces 83 radiographies ne sont pas un échantillon tiré au hasard.
- Si chaque point bouge au hasard d'un pixel (écart-type en x et en y), l'angle se trompe de 1,8° en moyenne ; de 3,5° pour deux pixels. Ce sont des pixels de l'image d'origine ; le réseau voit une image réduite d'environ un tiers, où un pixel coûte donc plus cher.

## Modèles
Même encodeur ResNet34 préentraîné ImageNet, mêmes images (512 × 416, sans déformation), mêmes augmentations (rotation ± 10°, échelle ± 10 %, décalage ± 5 %, contraste ± 20 %, luminosité ± 0,1), 25 époques, lot de 16, AdamW (décroissance 0,01), cycle unique de taux maximal 3e-4, précision mixte. Dernière époque, aucun réglage cherché, trois graines.

- **Points** : U-Net, une carte par point (23), entropie croisée avec une gaussienne d'écart-type 2 pixels. Lecture : maximum, affiné par la moyenne pondérée des 11 × 11 pixels voisins. Puis la géométrie.
- **Direct** : l'encodeur seul, une sortie, l'angle. Perte L1 lissée sur l'angle centré-réduit.
- **Constante** : l'angle moyen de l'entraînement. Le repère minimal.

Le modèle à points reçoit plus d'information à l'entraînement (23 positions au lieu d'un angle) et a un décodeur en plus : la comparaison porte sur deux façons de faire, pas sur deux réseaux de même taille.

## Évaluation, sur le test
Erreur absolue de l'angle, en degrés, moyenne des trois graines. Intervalles à 95 % par rééchantillonnage des radiographies (5 000 tirages). Ils ne reflètent pas la variabilité des graines, donnée à part ; si l'écart n'a pas le même signe pour les trois graines, la lecture le dit. La conclusion porte sur ces deux recettes, sans réglage.

**C1 (principal)** : erreur moyenne « points » − erreur moyenne « direct ». Marge de 0,5°, environ un quart de l'écart entre deux annotations.

| Intervalle | Lecture |
|---|---|
| entièrement sous −0,5° | les points sont plus précis, écart utile |
| entièrement au-dessus de +0,5° | les points sont moins précis, écart utile |
| entièrement dans [−0,5 ; +0,5] | équivalents à 0,5° près (« sens établi » s'il exclut 0) |
| sinon | non conclu (« sens établi, ampleur non conclue » s'il exclut 0) |

Descriptif : médiane, biais, part à 5° près, part à plus de 10° et erreur maximale, sur les 3 × 1 000 erreurs ; signe de l'angle faux, sur tout le test et pour les angles de plus de 5° (près de zéro, le signe ne veut rien dire) ; erreur sur 500 images d'entraînement, pour repérer un réseau sous-entraîné ; erreur des points en pixels de l'image d'origine ; erreur selon la longueur de la plaque de C7 vue par le réseau (tiers), le type de courbure annoté et les angles de plus de 30°.

## Cas montrés dans le portfolio
Modèle à points, graine 0, test : centiles 5, 50 et 95 de l'erreur, et la pire image.

## Limites connues d'avance
- Un seul hôpital, clichés déjà recadrés sur le cou, patients étiquetés spondylose cervicale à 96 %.
- L'angle de référence vient des mêmes points que ceux qu'apprend le modèle « points ».
- Dans 6 images (3 au test), les points gauche et droit d'une plaque de C5 ou C6 semblent inversés : l'angle n'est pas concerné, l'erreur en pixels si. Laissées telles quelles.
- C7 est parfois masquée par l'épaule ; le jeu n'indique pas dans quelles images.
- D'autres études ont déjà mesuré des angles cervicaux par apprentissage profond à partir de ce jeu (par exemple PMC13031614). Ce projet n'apporte pas une nouvelle mesure ; je n'ai pas cherché de façon exhaustive si la comparaison ou l'étude des doublons existent déjà.
