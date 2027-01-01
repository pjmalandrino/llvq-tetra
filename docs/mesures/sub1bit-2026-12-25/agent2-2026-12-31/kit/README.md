# Contrôles CPU du 31 décembre

Calculs exploratoires entièrement synthétiques. Le rapport figure à la racine de l'archive. Aucune connexion au dépôt, aucune clé et aucun poids ne sont nécessaires. Environnement de reproduction testé sous Linux avec Python 3.12.16, NumPy 2.3.5 et SciPy 1.17.0.

Depuis le répertoire `kit`, utiliser un répertoire distinct pour conserver les résultats fournis.

```bash
mkdir -p ../reproduction
cp ./*.py ../reproduction/
cd ../reproduction
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python probe.py
python control.py > verify.txt
python head.py
python headcheck.py > headcheck.txt
python summary.py > heads.txt
python means.py > means.txt
```

- `base.py` entraîne les réseaux résiduels et définit les données synthétiques.
- `theory.py` contient les dérivées analytiques. La simulation utilise surtout `Game.split`.
- `probe.py` produit `level.csv` avec les termes intégrés en nat, la somme des mesures isolées et l'écart, ainsi que l'erreur de fermeture du niveau et la différence maximale entre les intégrales à 6 et 12 points. Les préfixes `gap` désignent une différence entre le chemin diagonal et la somme sur les chemins isolés.
- `control.py` vérifie les deux exemples à deux groupes, la projection du reste et la fermeture du premier tableau. La fonction de projection centre le vecteur de logits par jeton et vérifie une borne de Cauchy-Schwarz sur le résidu. Les probabilités du projet ne sont pas incluses.
- `head.py` reconstitue exactement les tirages, contrôle les niveaux avec le premier tableau et produit `heads.csv`. Le premier fichier CSV doit donc exister avant ce calcul.
- `headcheck.py` compare l'expression de la courbure finale à une expression équivalente et à une différence finie. `summary.py` calcule les médianes et les effectifs. `means.py` reproduit le tableau des moyennes.

Deux exécutions locales ont donné les mêmes CSV et les mêmes sorties texte au caractère près. Des différences d'arrondi peuvent apparaître sur d'autres bibliothèques. Les assertions portent sur des tolérances, sans exiger une identité binaire entre matériels.
