# Angle de Cobb cervical : repérer les vertèbres, ou demander l'angle ?

Deux façons de mesurer la courbure du cou (C2-C7) sur une radiographie de profil : repérer les coins des vertèbres puis calculer l'angle, ou le demander directement à un réseau.

**Réponse : repérer les vertèbres est plus précis, d'environ 0,4° en moyenne.** Sur 1 000 radiographies jamais vues à l'entraînement, l'erreur moyenne est de 2,2° contre 2,6°. La question, les modèles et le critère principal étaient fixés avant l'entraînement dans [protocole.md](protocole.md) ; les ajouts sont signalés.

## Résultat principal (C1)
L'angle est la différence de pente entre le bas de C2 et le bas de C7. Positif : lordose, la courbure normale ; négatif : courbure inversée (cyphose). Erreur de cet angle, moyenne de trois entraînements par méthode :

| Méthode | Erreur moyenne | Erreur médiane | À 5° près | Plus de 10° | Erreur maximale |
|---|---|---|---|---|---|
| Points, puis calcul | 2,23° [2,09 ; 2,39] | 1,68° | 92,9 % | 0,7 % | 76° |
| Angle demandé directement | 2,64° [2,51 ; 2,77] | 2,06° | 87,5 % | 1,2 % | 22° |
| Toujours l'angle moyen | 9,63° [9,16 ; 10,09] | 8,00° | 32,5 % | 39,1 % | 44° |

**Points − direct : −0,41° [−0,55 ; −0,26].** Le sens est établi, et il est le même pour les trois entraînements (−0,45, −0,33, −0,44). L'ampleur n'est pas conclue : la marge fixée d'avance, 0,5°, est dans l'intervalle.

Le modèle à points reçoit plus d'information à l'entraînement (23 positions au lieu d'un angle) et son réseau est plus gros. L'écart compare donc deux façons de faire, pas une cause précise.

## Un point de comparaison : deux annotations de la même radiographie
Le jeu contient au moins 83 radiographies présentes au moins deux fois et annotées séparément. Sur ces 89 paires, les deux angles diffèrent de **2,1° en moyenne** [1,7 ; 2,5], et de plus de 5° dans 7 paires. L'erreur du modèle à points est du même ordre. Ce n'est pas une preuve d'équivalence : ces radiographies n'ont pas été tirées au hasard, et on ne sait pas si les deux annotations sont de la même personne. Si leurs erreurs sont indépendantes, un modèle parfait aurait encore environ 1,5° d'erreur.

Si chaque point bouge au hasard d'un pixel (écart-type en x et en y), l'angle se trompe déjà de 1,8° en moyenne (`results/reference.json`). Le réseau place les points à 1,5 pixel près en médiane, en pixels de l'image d'origine.

## Les points ratent rarement, mais plus fort
Calcul ajouté après coup, donc descriptif (`src/apres_coup.py`). Une erreur de plus de 20° apparaît 8 fois sur 3 000 avec les points (5 radiographies), 2 fois avec la méthode directe (1 radiographie) : trop peu pour une conclusion ferme. Au-delà de 10°, c'est l'inverse : 22 fois contre 36. Dans la pire image du premier entraînement (`0888172`), l'angle calculé est de 50° au lieu de −1° : le réseau se trompe de vertèbre. Neuf points sur 23, entre C4 et C7, sont trop bas ; l'angle, lui, est faussé presque entièrement par un seul, le coin avant de C7.

Les points permettent un contrôle à l'œil, qu'un angle donné directement ne permet pas. Mais ils ne le garantissent pas : si les deux coins de C7 sont posés sur la vertèbre voisine, les traits paraissent normaux (image `3730147`, premier entraînement). Je n'ai pas mesuré si un lecteur repère ces erreurs.

Prendre la médiane des trois entraînements ne règle pas tout : 2,18° d'erreur moyenne pour les points, 2,55° pour la méthode directe, et il reste une erreur de 45° avec les points.

## Autres mesures
- Signe de l'angle faux : 5,5 % avec les points, 6,9 % en direct ; pour les angles de plus de 5°, 0,6 % et 0,9 %.
- Sur 500 images d'entraînement, la méthode directe se trompe de 0,9° contre 2,6° au test : elle s'est trop ajustée aux images d'entraînement (surapprentissage). Les points passent de 1,9° à 2,2°.
- Les points font mieux en moyenne dans tous les sous-groupes prévus, mais l'écart n'est pas net pour deux types de courbure (droite et sigmoïde 2). L'erreur est la plus grande pour les cyphoses (2,6° contre 3,2°) et les angles de plus de 30° (2,9° contre 3,7°). Détail dans `results/resultats.json`.

## Limites
- Un seul hôpital, clichés déjà cadrés sur le cou. Rien ne dit que ces erreurs tiennent ailleurs.
- L'angle de référence vient des mêmes points que ceux qu'apprend le modèle à points, ce qui peut l'avantager.
- Le jeu ne donne pas d'identifiant de patient : un même patient peut avoir un cliché de chaque côté.
- Aucun réglage cherché : une autre recette pourrait changer l'écart. Autres limites dans le protocole.

## Refaire les calculs

```
pip install -r requirements.txt
python src/reference.py --sortie results
python src/preparer.py --brut brut --sortie donnees
python src/entrainer.py --donnees donnees --sortie predictions   # carte graphique, environ 3 h 30 sur T4
python src/evaluer.py --donnees donnees --predictions predictions --sortie results_colab
python src/apres_coup.py --sortie results_colab
```

Projet de recherche personnel, pas un dispositif médical.

Données : Ran Y. et al., *A high-quality dataset featuring classified and annotated cervical spine X-ray atlas*, Scientific Data, 2024, [doi 10.1038/s41597-024-03383-0](https://doi.org/10.1038/s41597-024-03383-0), CC BY 4.0. Modifications : points extraits en tableau, doublons repérés, images réduites. Code : MIT.
