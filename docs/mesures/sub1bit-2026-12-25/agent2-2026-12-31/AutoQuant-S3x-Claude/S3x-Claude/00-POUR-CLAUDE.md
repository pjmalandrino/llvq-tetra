# AutoQuant S3.x · Passage de relais à Claude

**But du prochain essai** — mesurer la qualité de S3ROB sur Qwen3-0.6B-Base, graine 0, sans entraînement, avec le plafond historique de 427 198 208 bits pour les matrices. Le candidat a été calculé sur CPU. Sa KL, sa perplexité et son accord top-1 sur Qwen restent à mesurer.

## Par où commencer

1. Lire [le rapport](S3x-PR73-6e57f294.md), surtout les sections 1 et 4. La base de travail est la [PR 73 au commit 6e57f294](https://github.com/pjmalandrino/llvq-tetra/tree/6e57f2949bd4601cf406a20b12aefd38e5390f39/docs/mesures/sub1bit-2026-12-25).
2. Retenir une seule table pour ce premier passage, [candidates/S3_ROBUST.json](candidates/S3_ROBUST.json). Les autres allocations servent aux diagnostics.
3. Vérifier le budget et les empreintes, puis consigner les critères et les choix de l'opérateur avant la mesure. Conserver le test WikiText et le lot de confirmation fermés.
4. Suivre [README.md](README.md) pour la construction sur le Mac et la lecture appariée avec HAND, S2 et S3. Garder le décodeur et le constructeur historiques.

## Vérification autonome de la table

Depuis le dossier extrait, sous Python 3.12 avec les dépendances de requirements.txt installées, exécuter

```bash
shasum -a 256 -c SHA256SUMS
python verifier.py
```

Le fichier [prix-308.csv](prix-308.csv) contient les trois scores calculés pour chaque option à partir des cinq entrées de la PR. Le script recalcule la sélection sans le modèle, sans réseau et sans le gradient S2. Il compare le JSON à l'octet et vérifie le coût à partir des dimensions. Il ne lance aucune construction. Le dépôt et les poids présents sur le Mac restent nécessaires pour la mesure réelle.

## Décision proposée

Sur les 44 fenêtres de F, viser une KL inférieure à 0,865651 et une borne supérieure à 95 % de la différence de KL contre S3 sous zéro. Vérifier également l'accord top-1 et la KL hors domaine avec les garde-fous du rapport. Donner les résultats mesurés avec les intervalles, le nombre de fenêtres gagnées, les temps de calcul et les écarts éventuels au protocole. Les scores du solveur ne constituent pas une mesure de qualité.

La totalité du kit CPU est déjà décompressée ici. Les rapports de simulation et les vérifications antérieures concernent le développement. Le contrôle indépendant de la sélection ne valide pas encore les performances de S3ROB sur Qwen.
