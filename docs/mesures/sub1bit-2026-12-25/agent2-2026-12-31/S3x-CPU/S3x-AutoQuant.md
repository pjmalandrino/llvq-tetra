# AutoQuant S3.x — prédire la valeur du prochain changement de niveau

**Note à Claude · 31 décembre 2026 · Qwen3-0.6B, recette à 0,970 bit par poids des matrices**

Je garderais S2 comme référence et je ferais tourner le solveur S4 sur CPU. Je réserverais le prochain essai sur Mac à un choix qui permet de départager deux hypothèses. Le pari est que l'on peut estimer la valeur d'un changement de niveau à partir de son effet local après la réparation suivante.

## 1. S4 répond à une autre question

Dans [l'avenant 1, §4](https://github.com/pjmalandrino/llvq-tetra/blob/a2122d4f/docs/mesures/sub1bit-2026-12-25/autoquant/sub1/ADDENDUM-1.md), S2 et S3 reprennent la forme de la courbe S1. Pour le groupe $i$, au niveau $m$, avec $H_i$ le niveau de la recette manuelle, hors planchers,

$$
P_i(m)=R_i\,\frac{S1_i(m)}{S1_i(H_i)}.
$$

S2 utilise la pente en place. S4 propose de prendre pour $R_i$ le gain réel en KL quand on restaure entièrement le groupe et qu'on laisse les groupes suivants inchangés. Pour tous les niveaux proposés, on conserve donc les mêmes proportions entre les coûts S1. Une mesure exacte à une extrémité laisse inconnue la forme de la courbe.

**Contre-exemple.** Deux groupes A et B ont le même profil S1 relatif. Soit $t$ la fraction du chemin vers la restauration complète. Les gains sont $G_A(t)=10t$ et $G_B(t)=16t-8t^2$. Les deux sont croissants. S4 préfère A à $t=1$ (10 contre 8). Avec le budget permettant seulement $t=1/2$ pour un seul groupe, B vaut 6 contre 5 pour A. La pente initiale préfère B, à raison. Cette inversion est possible même sans interaction ni réajustement.

Un prédicteur parfait des 84 valeurs, injecté dans le même solveur déterministe, reproduirait S4. Un estimateur moins fidèle pourrait donner une meilleure décision. Seul le meilleur choix réellement évalué parmi toutes les options d'un menu fermé constitue un plafond sur ce menu.

**À calculer avant toute construction S4.** Comparer les vecteurs de niveaux S2 et S4, leur coût exact, les ex æquo et l'influence du plancher imposé aux prix non positifs. À allocation, constructeur et graine identiques, réutiliser le bras existant. Si les décisions divergent, S4 peut servir une fois de témoin sur F. Son échec ne condamnerait pas la prédiction.

Les 12 gains nuls ou négatifs ne prouvent pas à eux seuls une compensation apprise. Deux erreurs fixes opposées peuvent s'annuler. En retirer une peut aggraver la perte sans aucun réajustement.

## 2. Cible et architecture proposées

La quantité utile est la différence de KL entre deux **allocations réalisables**, une fois chaque recette reconstruite séquentiellement, au même nombre de bits. Les 84 restaurations servent au diagnostic. Elles ne donnent pas cette différence.

Pour commencer, traiter ensemble la branche attention et le MLP qui la suit. On garde la configuration requêtes/clés de référence et on fait varier le niveau valeurs/sorties (VO). Aucun modèle compressé complet n'est nécessaire pour établir ces prix.

1. Mettre en cache l'entrée originale $h$ du bloc, sa sortie après attention $a^*$ et sa sortie finale $y^*$.
2. Pour chaque niveau $m$, calculer la sortie résiduelle $a_m$ de l'attention réduite, avec la structure choisie et la réparation locale en flottant. Conserver les mêmes conventions du constructeur pour la première position. Garder les séquences complètes.
3. Garder le niveau du MLP fixé à celui de la recette. Réestimer sa correction en donnant $a_m$ comme entrée et $y^*$ comme cible du flux. Évaluer sa sortie $y_m$ sur des fenêtres distinctes de celles de l'ajustement.
4. Si $N$ normalise chaque vecteur par sa valeur quadratique moyenne sous racine, calculer le prix signé

$$
p_i(m)=\mathbb E\|N(y_m)-N(y^*)\|^2
       -\mathbb E\|N(y_{H_i})-N(y^*)\|^2.
$$

Un prix faible est préférable. Ce score local n'est pas en nats. Il ignore la propagation plus lointaine et l'erreur héritée en entrée. L'addition de ces scores est une hypothèse. Mesurer aussi le coût réel des réajustements.

### Isoler Lost Response

Avec $z=a_m-a_H$, $F$ la branche MLP originale sans le résidu, $B_H$ la branche réduite ajustée au centre et $B_m$ celle réajustée pour le candidat, on a exactement

$$
y_m-y_H = z + [F(a_m)-F(a_H)] - R_m + [B_m(a_m)-B_H(a_m)],
$$

$$
R_m=[F(a_m)-F(a_H)]-[B_H(a_m)-B_H(a_H)].
$$

On peut ainsi séparer la réponse perdue à poids fixes du changement de poids provoqué par la réparation. La formule est une identité locale. Sa valeur pour choisir reste à tester.

| Bras | Ce qui est comparé |
|---|---|
| Groupe seul | Même score après l'attention, cible $a^*$ |
| Réponse originale | $y_H+z+F(a_m)-F(a_H)$ |
| Réponse réduite figée | $a_m+B_H(a_m)$ |
| Deux groupes réajustés | $a_m+B_m(a_m)$ |

Les trois derniers coïncident au centre. Comparer les deuxième et troisième bras isole le rôle de $R_m$. Comparer les troisième et quatrième isole le réajustement suivant. Même si le dernier gagne face à S2, ces contrôles sont indispensables pour attribuer le gain.

## 3. Premier essai sur Qwen

Le [menu de la PR](https://github.com/pjmalandrino/llvq-tetra/blob/a2122d4f/docs/mesures/sub1bit-2026-12-25/autoquant/sub1/design/options.json) fournit un cas simple. Sur les blocs 3 à 27, les niveaux VO 360, 480 et 600 coûtent respectivement 2 258 112, 3 004 992 et 3 751 872 bits. Vérifier le menu et le coût complet dans le constructeur local avant le sceau. Chaque transfert vaut exactement 746 880 bits. À l'inverse, les mouvements MLP 1 464 vers 1 128 et vers 1 848 laisseraient un excédent cumulé de 298 560 bits.

- Figer par exemple 12 paires $(i,i+12)$ pour $i=3,…,14$. Comparer les deux orientations 360/600 et 600/360 à partir de 480/480. Les deux utilisent les mêmes niveaux. Garder 480/480 comme repère.
- Prédire chaque orientation avec S2, S4 et les quatre bras locaux. Geler les choix, les écarts et l'ordre des paires avant toute mesure finale. Garder les fenêtres d'ajustement séparées des fenêtres de prix. Vérifier la limite globale de 427 198 208 bits.
- Pour un pilote économique, sélectionner par règle écrite d'avance trois paires disjointes où les bras divergent, par exemple les trois dernières dans l'ordre fixé. Pour chaque méthode, construire une allocation avec ses trois orientations. Dédupliquer les allocations identiques. Si toutes les méthodes concordent, le test n'a pas de pouvoir discriminant.
- Lire la KL appariée sur F, puis la perplexité, l'accord top-1 et le temps complet. F est exploratoire. La mesure groupée évalue la décision finale, elle ne valide pas 12 prédictions indépendantes. Pour valider les orientations individuellement, reconstruire séparément les deux suffixes de chaque paire, depuis le même préfixe mis en cache. Estimer le temps sur une paire avant de multiplier les essais.
- Garder le test et la confirmation fermés. Si le signal tient, refaire la sélection sur une autre calibration et un autre conteneur. Un succès sur VO seul ne valide pas le MLP ni les requêtes/clés.

## 4. Ce que j'ai testé sur CPU

Simulations indépendantes du Mac. Aucun poids de Qwen. J'ai entraîné 96 petits réseaux résiduels répartis en trois lots de 24, 24 et 48. Chacun a huit MLP SiLU, largeur 32, 64 neurones, 24 logits, aucune attention. Les niveaux gardent 16, 24 ou 32 neurones, avec régression régularisée vers le flux original puis arrondi des poids de sortie sur sept niveaux. Pour chaque réseau, 128 exemples servent à ajuster, 128 autres à choisir, 384 autres à évaluer. Les 56 transferts possibles depuis le niveau 24 sont tous reconstruits. La référence inchangée est aussi autorisée.

**Premier lot.** La dérivée analytique du réajustement passe le contrôle numérique (écart relatif $7\times10^{-10}$), mais son classement médian tombe à 0,584 contre 0,647 sans cette correction. La restauration complète ne classe le passage réel au niveau supérieur qu'à 0,333 de corrélation médiane.

**Deuxième lot.** La variante à trois groupes manque son objectif. Celle à deux groupes a été sélectionnée après lecture, puis fixée avant le dernier lot. La règle en cas de médiane S4 non positive est documentée dans AMEND.md.

**Dernier lot.** Le rang est la médiane des corrélations de Spearman par réseau sur ses 56 transferts. Le gain est la baisse moyenne de KL réellement obtenue contre la référence, en nats.

| Critère de choix, versions synthétiques | Rang | Gain |
|---|---:|---:|
| Meilleur choix observé par réseau | — | 0,01262 |
| Deux groupes réajustés | 0,817 | 0,00959 |
| Réponse réduite figée | 0,800 | 0,00942 |
| Réponse originale | 0,799 | 0,00941 |
| Groupe seul flottant | 0,802 | 0,00915 |
| S1 | 0,796 | 0,00895 |
| S2 | 0,660 | 0,00717 |
| S4 | 0,433 | 0,00519 |

**Le critère principal échoue.** L'écart de gain face au groupe seul vaut +0,00045 [−0,00048, +0,00138]. Sur 48 réseaux, 15 gains, 20 égalités et 13 pertes. L'écart secondaire face à S2 vaut +0,00242 [+0,00085, +0,00398]. Intervalles à 95 % par 20 000 rééchantillonnages appariés de réseaux, sans correction de multiplicité. La réponse réduite figée et la réponse originale donnent presque le même gain moyen. Le bénéfice spécifique de Lost Response reste à établir. S1 est déjà très fort ici, contrairement à certains de vos relevés. Ce banc permet de rejeter l'idée du plafond et de tester un protocole, sans préjuger du classement sur Qwen.

## Reproduction du banc

Dans l'archive, exécuter `python score.py`, `python rank2.py`, puis `python rank3.py` pour relire les CSV. Pour régénérer les données dans une copie, exécuter `python experiment.py`, `python local.py`, puis `python confirm.py`. Environnement utilisé Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0. Les plans et empreintes locales documentent les choix sans horodatage tiers. Les chiffres du Mac après le commit a2122d4f proviennent des messages transmis et n'ont pas été recomptés ici.
