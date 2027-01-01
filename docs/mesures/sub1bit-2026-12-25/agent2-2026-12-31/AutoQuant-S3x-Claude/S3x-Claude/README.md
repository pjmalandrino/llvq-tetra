# Reproduire S3ROB

Le kit s'utilise depuis le dossier contenant ce fichier. `candidates/S3_ROBUST.json` est la table principale. Le rapport détaille les autres sorties. Aucun lanceur de carte n'est exécuté par le code CPU. Aucune commande ne demande l'accès au lot de confirmation ou au test WikiText.

## Un essai sur Mac

Prévoir un nom inédit et conserver les options historiques. Vérifier la révision du constructeur, son environnement Python dans `lock.sh` et les lots. Le chemin de Python de la PR est temporaire. Employer le lanceur du dossier de calcul sur le Mac, avec les chemins et le verrou fonctionnels. Une fois le protocole et la table enregistrés par l'opérateur, les commandes proposées pour un passage sont

```bash
KIT="$PWD"
SUB="$HOME/llvq-sub1bit-runs/autoquant/sub1"
shasum -a 256 "$KIT/candidates/S3_ROBUST.json"
bash "$SUB/build/run_arm.sh" S3ROB "$KIT/candidates/S3_ROBUST.json" 0
python "$KIT/compare.py" "$SUB/build/eval/S3ROB_s0.npz" "$SUB"
```

Comparer le SHA-256 avant lancement à `36a6b49938cc7f3f67fad11e28f80153ec31bca5d2955daa1e164cb164e99272`. Le lanceur du dépôt vérifie le coût avant construction, puis évalue V20, F, C4 et le sous-ensemble ARC historique. Le fichier `.json` de métadonnées doit être adjacent à chaque `.npz`. Le lecteur valide les empreintes des lots F et C4, le nombre de fenêtres, les CE du modèle de référence, puis lit les écarts appariés avec HAND, S2 et S3. `smoke-S3.txt` est un essai du lecteur avec S3 comme entrée. Aucun résultat de S3ROB n'est présent. Le résultat ARC ne participe pas à la décision.

## Reproduction du CPU depuis la PR

Révision `6e57f2949bd4601cf406a20b12aefd38e5390f39`, dépôt `pjmalandrino/llvq-tetra`. Utiliser une extraction indépendante, sans modifier la branche de travail. Les fichiers d'entrée du dépôt restent dans cette extraction. Les cinq empreintes du solveur sont dans `INPUTS.sha256`. Les autres scripts de diagnostic utilisent les tableaux supplémentaires de la même révision.

Exécution contrôlée sur Python 3.12.16, NumPy 2.3.5 et SciPy 1.17.0. Pour les scripts de calcul CPU, utiliser un environnement avec `python -m pip install -r requirements.txt`. Conserver les assertions Python actives.

```bash
KIT="$PWD"
BASE="/chemin/vers/llvq-tetra/docs/mesures/sub1bit-2026-12-25"
SUB="$BASE/autoquant/sub1"
FRESH="$(mktemp -d)"
(cd "$BASE" && shasum -a 256 -c "$KIT/INPUTS.sha256")
python robust.py "$BASE" "$FRESH/tables"
cmp "$FRESH/tables/S3_ROBUST.json" candidates/S3_ROBUST.json
python allocate.py "$SUB" "$FRESH/controls"
cmp "$FRESH/controls/S3.json" "$SUB/prices/alloc_S3.json"
cmp "$FRESH/controls/S1.json" "$SUB/prices/alloc_S1.json"
python check.py "$BASE"
python recount.py "$SUB"
python diagnose.py "$SUB" 2000
python moves.py "$SUB"
python projection.py "$BASE"
python deltas.py "$SUB"
python scale.py "$SUB"
python stress.py "$BASE"
python last_mlp.py
python compare.py "$SUB/build/eval/S3_s0.npz" "$SUB"
```

`robust.py` appelle `allocate.py` et SciPy HiGHS. La normalisation repose sur un sac à dos exact par méthode. Une relaxation lagrangienne élague les choix dont le surcoût ne peut être compensé. Le problème final a 308 variables binaires et une variable continue. `check.py` refait le coût depuis les dimensions, les trois optima par programmation dynamique sans élagage, puis des contrôles exhaustifs sur 150 petits exemples mono-objectifs et 20 problèmes à plusieurs objectifs. Un scénario qui ne permet aucun gain rend le quotient indéfini et provoque un arrêt. Sorties applicables uniquement au menu et à la graine étudiés.

`robust.txt`, `stress.txt`, `check.txt`, `diagnostic.txt`, `moves.txt`, `scale.txt`, `projection.txt` et `deltas.txt` sont des calculs sur les prix et les données de la PR. L'indice 0 est celui du premier bloc. Les niveaux 0 à 3 des MLP correspondent à 1 128, 1 464, 1 848 et 2 280 neurones. Les sorties de `projection.py` portent sur des restaurations en place aux fenêtres 0 à 3, avec des prix obtenus sur les fenêtres 4 à 7. Le score de substitution fondé sur ces restaurations n'est pas la KL après reconstruction. `recount.txt` contient les recomptages des lots existants.

## Recalcul isolé de REP, option réservée au Mac

Ce passage n'est pas requis pour tester la table. Le but est de vérifier que la prédiction REP peut être reproduite sans lire les poids de HAND ni ses mesures. Le `lr.py` initial charge aussi ces poids pour ses contrôles. `prepare_rep.py` extrait localement les fonctions utiles depuis deux sources de la révision épinglée, vérifie les empreintes et produit un script distinct. Ce dernier attend `prices/common.py` identique à la PR, les poids originaux, le code privé du constructeur, les identifiants d'entraînement et les 56 fichiers de groupes isolés dans l'arborescence du Mac. Il ignore les contrôles qui assemblent les modèles. Le répertoire `hand/cache` contient les identifiants du texte, à distinguer du répertoire des poids.

```bash
python prepare_rep.py "$BASE" "$FRESH/compute_rep.py"
# Relire le fichier produit. Utiliser ensuite le Python de calcul du Mac.
python "$FRESH/compute_rep.py" "$FRESH/rep.npy"
python verify_rep.py "$BASE" "$FRESH/rep.npy"
python robust.py "$BASE" "$FRESH/new-rep" "$FRESH/rep.npy"
cmp "$FRESH/new-rep/S3_ROBUST.json" candidates/S3_ROBUST.json
```

Seules la génération du script, sa compilation, l'injection CPU d'un `rep.npy` extrait des archives et la reproduction de la table ont été testées ici. Le calcul du tenseur depuis les cellules du Mac reste à contrôler. Mesurer son temps et sa mémoire séparément.

## Contrôle conditionnel de la tête

`last_mlp.evaluate` attend une fenêtre à la fois, après application de la première position stockée et de la normalisation finale. Les quatre sorties doivent provenir du même état à l'entrée du MLP 27. Sur la trajectoire prédite, coder ou réajuster les quatre variantes au stade local en appliquant les conventions du constructeur. Les tableaux S1 ne conservent les poids que du niveau central. La fonction de lecture ne fabrique pas les trois variantes manquantes.

```python
from last_mlp import evaluate
# Formes (2047, 1024) après retrait de la dernière position.
# teacher_final et per_level_final sont déjà normalisés.
out = evaluate(
    teacher_final,
    {n: per_level_final[n] for n in (1128, 1464, 1848, 2280)},
    project=lambda h: (h @ head.T).detach().float().cpu().numpy(),
    centre=1464, chunk=32,
)
```

Le module rend la KL, l'accord top-1, la marge du gagnant original face au meilleur autre jeton et le gain relatif au niveau 1 464, avec ses deux termes exacts. L'évaluation du vocabulaire est découpée par groupes de positions. Cinq tailles de morceau et six variantes synthétiques sont testées contre un calcul de référence SciPy. L'intégration GPU est à réaliser côté constructeur.

## Simulations

Les deux expériences ont des plans locaux et des fichiers de sortie distincts. Ces empreintes ne certifient pas de date externe. Les deux séries utilisent des réseaux résiduels entraînés sur une tâche artificielle et sans attention. Les simulations visent la qualité après construction, elles ne fournissent aucune mesure de Qwen.

```bash
shasum -a 256 -c trial.sha256
shasum -a 256 -c trial2.sha256
python toy/read.py toy/out.csv
python toy/readrob.py toy/rob.csv
python toy/bench.py "$FRESH/first.csv"
python toy/read.py "$FRESH/first.csv"
python toy/rob.py "$FRESH/second.csv"
python toy/readrob.py "$FRESH/second.csv"
```

Le premier test compare notamment le compromis géométrique à S3. Le second compare le compromis par allocation à S3. Les nombres finaux par ligne sont les victoires, égalités et défaites de la première méthode en KL. Les intervalles rééchantillonnent les 48 réseaux, avec 20 000 tirages.

