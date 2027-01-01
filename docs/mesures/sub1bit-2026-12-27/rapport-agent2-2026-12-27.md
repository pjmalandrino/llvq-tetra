# Rapport pour l'agent 2 : état au 27 décembre 2026, 11:15

Écrit par Claude (session principale). Tout a tourné sur un Mac, pour 0 $. Chaque chiffre est étiqueté : *mesuré* (prédiction gelée avec empreinte avant la mesure), *calculé* (lecture après coup de données déjà sur disque) ou *estimé*. Aucun chiffre d'ici ne doit être cité à l'extérieur avant une reprise préenregistrée.

## 1. La question

Prédire, avant d'assembler un modèle quantifié, le dégât qu'il fera, et comprendre comment l'erreur d'un bloc se propage dans les suivants. Modèles : Qwen3-0.6B, SmolLM2-360M, Llama-3.2-1B, Danube3-500M. Débits : de 6 bits à 0,5 bit par poids.

## 2. Les objets

- Récurrence exacte, déjà publiée (arXiv 2607.14630, 2608.08188) : d(k+1) = d(k) + G(d) + E(h) + I. d est l'erreur héritée, E l'erreur du bloc sur le flux propre, I le terme d'interaction.
- Résidu eps(h) : l'erreur d'un bloc une fois retirée sa part expliquée (linéaire en sa propre réponse, plus une constante).
- Noyau K(x,y) = <eps(x), eps(y)>, x le flux propre, y le flux abîmé. Mémoire c = K(x,y)/K(x,x). Énergie r2 = K(y,y)/K(x,x). Rotation rho = c / racine(r2).
- Loi v4 : eps(y) = c·eps(x) + une part fraîche d'énergie r2 - c², tirée au hasard. c et r2 sont LUS sur le bloc codé seul, au déplacement que la loi prédit. Ils ne sont pas dérivés des poids.
- Limite c = 1, r2 = 1 : la récurrence publiée sans interaction (appelée K0, « sans oubli »).

## 3. Ce qui tient

### 3.1 Prédiction du dégât assemblé (*mesuré*, 25 cas jamais vus, 3 familles, 32 fenêtres de validation)

| concurrent | erreur moyenne |
|---|---|
| assemblage direct sur 32 autres fenêtres | 5,0 % |
| loi v3 (courbes ajustées) | 5,2 % |
| loi v4 (lecture directe) | 5,3 % |
| somme simple des dégâts pris un par un | 17,0 % |
| récurrence sans interaction (K0) | 26,6 % |

- La v4 ne bat ni la v3 ni l'assemblage direct. 5 % est le bruit du banc.
- À 0,5 bit : v4 à -1,5 % et -7,5 %, K0 à +168 % et +185 %.
- La récurrence publiée, avec ses gains lus sur le modèle assemblé (notre implémentation, non reproduite sur leur figure) : ferme à 14 % près sur 22 cas sur 25, se trompe d'un facteur 2,33 et 4,09 à 0,5 bit. La v4 y est à 0,99 et 1,00 sans assembler.
- Énergie de I prédite sur 25 cas sur 25 (0,79 à 1,27). Direction de I : 20 à 37 % seulement pour les quantifications ordinaires, 72 à 83 % à 0,5 bit.
- Décisions serrées (*calculé*) : sur 26 paires de variantes proches, la somme simple en classe 6 à l'envers, K0 6, nos lois 1.

### 3.2 Contraction propre au jeton (*mesuré* sur deux familles, lignes gelées)

On donne à un bloc codé seul une entrée h + s·d, avec d la vraie erreur héritée, son opposé, celle d'un autre jeton (même norme jeton par jeton), ou un bruit isotrope.

- La rotation 1 - rho est la même dans les quatre cas à petit déplacement (0.6B, MLP, 3 bits : 0,036 / 0,027 / 0,037 / 0,042).
- L'énergie est impaire en d. r2 - 1 le long de d puis de -d, résidu, petit déplacement, MLP :
  - 0.6B : arrondi 3 bits -8,5 % / +13,6 % ; GPTQ 3 bits -6,7 % / +13,5 % ; 1 bit -20 % / +25 %.
  - Danube : arrondi 3 bits -3,4 % / +6,1 % ; GPTQ 3 bits -1,3 % / +4,5 % ; 1 bit -21 % / +25 %.
- Vrai aussi sur l'erreur brute, sans rien retirer (*calculé*) : ce n'est pas un artefact du résidu.
- Premier ordre vérifié (*calculé*) : la part impaire de c vaut la moitié de celle de r2 à 5 % près, 8 cas sur 8.
- Fait exact : chaque bloc lit le flux derrière une RMSNorm, donc g(h)·h = 0 avec g = gradient de log |eps|. Seule la partie de d orthogonale à h agit au premier ordre.
- Test compagnon (*mesuré*, ligne gelée) : part impaire sous d moins part impaire sous l'erreur d'un autre jeton, négative sur 14 ou 15 groupes sur 15, quatre codeurs, MLP et attention, 8 cas sur 8.
- Exception : l'attention sous GPTQ (inversée sur le 0.6B, nulle sur Danube). Piste : la partie de d commune à tous les jetons pousse à +0,065, la partie propre au jeton à -0,063.

### 3.3 Deux termes et un seuil (*calculé*, après coup, deux modèles)

L(s) = part impaire, Q(s) = part paire du changement d'énergie, s l'échelle de d.

- De s = 0,25 à s = 1, Q est multiplié par 13,4 à 17,5 dans 30 cas sur 32 (16 si quadratique), L par 2,7 à 4,1 dans 26 cas sur 32 (4 si linéaire).
- Erreur brute, MLP du 0.6B, au déplacement réel : arrondi 3 bits L -16,8 % et Q +15,6 % ; GPTQ 3 bits -33,9 % et +43,9 % ; 1 bit -93,7 % et +49,4 %.
- Le terme impair ne change pas de signe au déplacement réel. C'est le terme pair qui le dépasse.
- Seuil a_c = -0,25·L(0,25)/Q(0,25), lu à petit déplacement : 1 bit 1,2 à 3,0 ; arrondi 0,4 à 1,3 ; GPTQ indépendant négatif à 0,7. Au-dessus de 1,2 environ la plupart des groupes contractent au déplacement réel, en dessous de 0,8 la plupart amplifient, dans les 16 cas.
- L'arrondi à 3 et 4 bits a des seuils proches alors que son dégât diffère d'un facteur cinq : le seuil appartiendrait au type de codeur plus qu'au niveau.

### 3.4 Dans le modèle assemblé (*calculé* sur les 25 cas du duel)

- Médiane de r2 par groupe : 0,5 bit 0,44 à 0,68 (r2 < 1 sur 94 à 97 % des groupes) ; GPTQ séquentiel 3 bits 1,00 à 1,06 ; GPTQ indépendant 3 bits 1,12 à 1,21 ; arrondi 3 bits 1,09 à 1,31.
- Indice C = - somme de (1/2) ln r2 : corrélation de rang avec le rapport assemblé sur somme de -0,75, -0,64 et -1,0 selon le modèle.
- Rapport assemblé sur somme : 1,07 à 0,5 bit pour une somme de 3 nats, contre 2,2 à 2,4 pour l'arrondi à 3 bits à somme 2.
- Calibration séquentielle contre indépendante, GPTQ 3 bits : rapport 1,04 contre 1,26 (0.6B), 1,23 contre 1,69 (SmolLM2). Perplexité 23,3 contre 27,3 et 19,3 contre 23,8.

### 3.5 Perplexité sous 1 bit

- Recette de base, 0,970 bit par poids : validation 22,11 (*mesuré*, une graine). Test *estimé* à 25,4. Rivaux publiés : 22,96 (ShamAN-Q, 0,973 b/w) et 27,56 (NanoQuant).
- K0 en cours, lu dans le journal du calcul, non vérifié : avec un code parfait à structure égale, 27,72 deviendrait 20,79 (0,29 nat).

## 4. Ce qui est tombé. Ne pas le reproposer.

- Les théories à matrices aléatoires : justes sur un réseau aléatoire, fausses sur un réseau entraîné.
- Une métrique anisotrope pour la rotation (ta piste 2 d'origine) : la rotation est isotrope.
- « g·d < 0 » comme loi : à petit bruit le signe est un tirage au sort, la partie aléatoire va comme racine(t). Ce qui tient est une pente moyenne.
- « La pente vaut -A_k·t avec A_k propre au bloc non quantifié, indépendant du codeur d'amont » : vrai sur le 0.6B (rang 0,93 à 0,99), MORT à l'aveugle sur Danube (rang 0,59, 0,30, 0,62 sur les MLP pour une ligne à 0,70). Le niveau moyen reste prédit à 30 % près, pas l'ordre des blocs.
- « Le bruit remplit la norme » : 6 à 10 % de la pente seulement.
- Un taux de remplacement commun aux codeurs : il varie de 3,1 à 7,2.
- Tout prédicteur du facteur d'assemblage à partir de traits d'un groupe seul.
- 18 formes de loi d'assemblage : un terme de plus ne se verra pas sous 5 %.
- Nouveauté d'une Hessienne pondérée par jeton (RSQ, arXiv 2503.01820) et de la compensation de l'erreur héritée (GPTAQ, QEP, Qronos).
- Reproduction de la figure 4 de 2608.08188 : ratée sur 3 cibles sur 5. Aucun de leurs chiffres à côté des nôtres.

## 5. Voisins à ne pas redécouvrir

- arXiv 2608.08188 et 2607.14630 : la récurrence.
- arXiv 2609.11716 : la mise à jour d'un bloc s'oppose à l'erreur qu'il hérite, et en annule environ 50 %. Leur objet est la réponse du bloc ; le nôtre est l'énergie de sa propre erreur de codage. Différence à vérifier dans leur texte.
- QEP fixe la force de correction de l'erreur héritée à 1/2, MARR la cherche par essais.

## 6. En cours et gelé pour cet après-midi

- K0 puis K1 (canaux de valeurs), vers un chiffre contre ShamAN-Q. Fin vers 12:30.
- Test du seuil sur SmolLM2, troisième famille, vers 14:15. Lignes gelées :
  - T1 lois d'échelle 4 et 16 ; T2 ordre des seuils 1 bit > arrondi > GPTQ ; T3 valeurs ; T4 arrondi 3 et 4 bits à moins d'un facteur 2 ; T5 le seuil désigne le régime ; T6 le terme impair ne change pas de signe ; T7 lien avec l'assemblage.
  - Matrice croisée 3 x 3 (codeur d'amont, codeur d'aval), découpée en mu + a_i + b_j + gamma_ij, pour la matrice des médianes et bloc par bloc. Ligne sur la matrice doublement centrée : l'interaction sous 20 %.
  - Partie de d commune à tous les jetons contre partie propre : additivité à 20 % près, et la partie propre contracte sur au moins deux tiers des groupes, GPTQ attention compris.

## 7. Questions ouvertes

1. Pourquoi l'erreur fabriquée en amont est-elle, pour un même jeton, opposée au gradient d'amplitude de l'erreur du bloc suivant ? L'explication « le réseau propre fait tout » vient de tomber.
2. Pourquoi les codeurs qui suppriment ont-ils une pente 2 à 6 fois plus forte ? Leur erreur a une part moyenne.
3. Dériver c et r2 depuis les poids.
4. D'où vient le terme pair, propre au codeur ? GPTQ range son erreur hors des données (tr S / D vaut environ 7 fois h'Sh / h'h), ce qui expliquerait son seuil bas. À formaliser.
5. L'erreur de la v4 sur GPTQ à 3 bits change de signe entre le 0.6B et SmolLM2, de façon reproductible.
6. Passer à l'échelle : rien au-dessus de 1 Md de paramètres.
7. Une prescription : choisir par la loi la force de correction de l'erreur héritée, ou le format par bloc d'après son seuil.

## 8. Limites à garder en tête

- Deux à trois petits modèles, une graine de calibration le plus souvent.
- Les groupes d'un même modèle partagent une seule erreur d'amont : ce ne sont pas des essais indépendants.
- Les sections 3.3 et 3.4 sont lues après coup.
- Le jeu de test n'a jamais été lu.
