#!/bin/bash
# Prépare CSXA, entraîne les 6 réseaux, évalue, archive. Un réseau déjà entraîné n'est pas refait.
cd "$(dirname "$0")"; set -o pipefail
nvidia-smi -L || { echo "pas de carte graphique"; exit 1; }
git rev-parse HEAD || exit 1; git diff --quiet HEAD || { echo "code modifié"; exit 1; }; date +%H:%M; rm -f /content/colonne.tgz
archive() { tar czf /content/colonne.tmp predictions $(ls -d results_colab 2>/dev/null) && mv /content/colonne.tmp /content/colonne.tgz; }
pip install -q timm==1.0.32 segmentation-models-pytorch==0.6.0 huggingface_hub pandas opencv-python-headless || exit 1
for i in 1 2 3; do [ -f donnees/images.npz ] && break; HF_HUB_DISABLE_PROGRESS_BARS=1 python src/preparer.py --brut brut --sortie donnees 2>&1 | tail -4 || sleep 60; done
[ -f donnees/images.npz ] || { echo "préparation impossible"; exit 1; }
for i in 1 2; do python src/entrainer.py --donnees donnees --sortie predictions && break; archive; done
[ "$(ls predictions/*_g?.npz | wc -l)" = 6 ] || { archive; echo "INCOMPLET"; exit 1; }
archive; rm -f results_colab/resultats.json; python src/evaluer.py --sortie results_colab > eval.log 2>&1; [ -f results_colab/resultats.json ] || { tail -20 eval.log; archive; echo "ÉVALUATION EN ÉCHEC"; exit 1; }
cat eval.log; pip freeze | grep -iE "^(torch|timm|segmentation.*|numpy|pandas|opencv.*)=" > results_colab/versions.txt
archive && ls -l /content/colonne.tgz && sha256sum /content/colonne.tgz || { echo "ARCHIVE EN ÉCHEC"; exit 1; }
date +%H:%M; echo "COLONNE TERMINÉ"
