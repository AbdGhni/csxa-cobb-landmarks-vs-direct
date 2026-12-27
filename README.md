# Angle de Cobb cervical : repérer les vertèbres, ou demander l'angle ?

Deux façons de mesurer la courbure du cou (C2-C7) sur une radiographie de profil : repérer les coins des vertèbres puis calculer l'angle, ou le demander directement à un réseau.

**État : protocole fixé, entraînement à venir.** Tout est décrit dans [protocole.md](protocole.md).

## Ce que l'on sait déjà, sans aucun modèle
Le jeu contient au moins 83 radiographies présentes deux fois et annotées séparément. Sur ces 89 paires, les deux angles diffèrent de **2,1° en moyenne** [1,7 ; 2,5], et de plus de 5° dans 7 paires. Et si chaque point bouge au hasard d'un seul pixel, l'angle se trompe déjà de 1,8° en moyenne (`results/reference.json`).

```
pip install -r requirements.txt
python src/reference.py --sortie results
python src/preparer.py --brut brut --sortie donnees
python src/entrainer.py --donnees donnees --sortie predictions
python src/evaluer.py --donnees donnees --predictions predictions --sortie results
```

Projet de recherche personnel, pas un dispositif médical.

Données : Ran Y. et al., *A high-quality dataset featuring classified and annotated cervical spine X-ray atlas*, Scientific Data, 2024, [doi 10.1038/s41597-024-03383-0](https://doi.org/10.1038/s41597-024-03383-0), CC BY 4.0. Modifications : points extraits en tableau, doublons repérés, images réduites. Code : MIT.
