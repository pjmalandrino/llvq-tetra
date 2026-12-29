# Bilan de la nuit du 25 au 26 décembre 2026 (tenu au fil de la nuit ; le bilan de 7 h en part)

Consigne de l'opérateur : unifier la loi, tenir l'ambition d'une trouvaille majeure, notification à 7 h avec un
bilan clair sur la théorie. Tout en local, 0 $, aucun commit.

## État à 22:55
- Théorie : six lois + la calibration (voir la mémoire `ordres-2026-12-25-sous-20`). Trou central : déduire du
  modèle d'origine l'assemblage (loi 4) et la réparation (loi 5).
- Mathématicien « réponse linéaire » (`theory4a/NOTES.md`) : NON, ça ne se déduit pas par perturbation ; conseil :
  présenter ces deux lois comme mesurées en une passe sans entraînement.
- Mathématicien « comptabilité du flux » (`theory4b/`) : en cours.
- Loi simple qui tient sur 9 points, 3 familles : perte finale = 0,72 × Z0 à 6 % près (0,671 à 0,761).
- Mac : `Z0G_Q06_b1.0` en cours (sans pas par bloc puis étage global), puis `Z0G_Q17_b1.0` (test à l'aveugle du 1.7B).
  SmolLM2 retiré de la file (redondant).

## Prédictions de la journée (figées avant la mesure)
Tenues : règle de choix sur SmolLM2 ; règle de choix sur Llama ; point à 1 bit du 0.6B ; les deux familles diffèrent
avant tout entraînement.
Réfutées : courbe du 0.6B v1 ; courbe de SmolLM2 avec les constantes du 0.6B ; loi à deux étages sur Llama ; Z0 de
SmolLM2 à 0,75 (de peu).
En attente : 1.7B (final / Z0 dans 0,68 à 0,77 ; Z0 = 0,964 selon 4a, 0,956 selon le 2e mathématicien) ; 0.6B sans
pas par bloc à 2 % du résultat avec.

## Au fil de la nuit
- 23:35. `theory4b` rendu : pas de comptabilité simple qui donne les lois 4 et 5. MAIS : (i) la loi 3 s'affine en
  KL = c × k × erreur × part, où k se lit sur le modèle d'origine en quelques minutes ; (ii) la perte du modèle
  entier se loge pour deux tiers dans UNE direction : le modèle compressé « oublie son contexte » (ses prédictions
  glissent vers la fréquence brute des mots), et cet oubli se compose par produits, vérifié à l'aveugle sur le 1.7B
  (0,535 prédit, 0,567 mesuré) ; (iii) « 1,3 × S » n'est pas une constante (1,31 / 1,25 / 1,50).
- 23:01. Essai 0.6B sans pas par bloc puis étage global : 27,72 contre 26,47 avec les pas (+5,7 % de perte).
  PRÉDICTION RÉFUTÉE : sur le 0.6B les pas par bloc servent ; sur Llama non (26,85 contre 26,77).
- Prochain angle lancé : la théorie de l'oubli du contexte (une seule variable, l'oubli, de la coupe au résultat),
  avec un test décisif sans entraînement : une simple correction de température rattrape-t-elle ce que fait
  l'étage global ? + un arbitre qui attaque l'ensemble.
- 23:40. Lancés : `theory5/` (théorie de l'oubli du contexte, test de la correction de confiance) et `referee/`
  (arbitre hostile). Poids de Llama-3.2-1B (copie ouverte) téléchargés sur le Mac pour les tests à l'aveugle.
- 23:55. ARBITRE RENDU : « pas une trouvaille majeure ; de quoi faire un bon papier empirique modeste après cinq
  expériences ; "six lois" serait refusé ». Tient : neurones contre produits sur 3 familles (2 prédites) ; le creux
  1,5 à 2 bits sur 5 blocs sans entraînement ; k × erreur × part classe très bien les morceaux (0,93 à 0,95) ; la
  somme de la carte ne donne pas le niveau entre familles ; l'erreur du premier bloc se lit sur les comptages.
  Ne tient pas tel quel : l'oubli du contexte (deux grandeurs mélangées, direction pas spécifique, déjà largement
  publié : arXiv 2609.02959) ; la loi 6 (c'est 91 % du temps de la chaîne ; le résultat de tête donne 0,60, hors
  bande) ; les canaux de valeur (jamais entraînés). Il corrige trois oublis du journal (une prédiction SmolLM2
  notée tenue alors qu'elle est réfutée, trois lignes réfutées sur Llama non consignées). Son décompte : ~44 lignes
  tenues, ~26 ratées ; « quel contenant gagne » se prédit, « combien on perd » non.
- 23:58. File du Mac après le 1.7B, sur ses deux expériences les mieux classées : (2) zéro pas avec des produits
  au MLP (36 min, tue la loi 6 si hors bande, prédiction figée) ; (1) le test du plancher APRÈS entraînement, quatre
  bras (2 h, lignes figées hier) : c'est lui qui dit si « supprimer vaut mieux que dégrader » survit à
  l'entraînement.
- 01:19. TEST À L'AVEUGLE SUR LE 1.7B : TENU. Perte avant entraînement prédite 0,964 (fourchette 0,88 à 1,05),
  mesurée 0,976 (+1,3 %). Rapport final / avant entraînement prédit entre 0,68 et 0,77, mesuré 0,748. Perplexité
  23,7 puis 18,5 pour un original à 8,93. C'est la première prédiction de NIVEAU qui tient sur un modèle où rien
  n'a été ajusté. Réserve : même famille que le 0.6B.
- 01:26. QUATRIÈME FAMILLE À L'AVEUGLE, lancée : Pleias-350m (autre laboratoire, autre corpus, jamais vu). La règle
  est figée AVANT le téléchargement, sans constante réajustée : perte avant entraînement = 0,94 × (somme de la carte
  moins l'attention du premier bloc), à 9 % ; résultat final = 0,72 × cela, à 12 %. Carte sur le processeur
  maintenant, essai sur le GPU après le plancher (vers 4 h 40). Un premier modèle (H2O Danube) a été refusé par
  l'outil avant toute mesure (tête de sortie non liée), remplacé sur sa seule fiche technique.
- 01:35. MATHÉMATICIEN « OUBLI DU CONTEXTE » RENDU. Verdict : l'oubli est réel et spécifique (il répond à l'arbitre :
  ce n'est pas « les prédictions s'affaissent »), mais il ne porte PAS la théorie à lui seul ; sa prédiction du 1.7B
  par cette route a raté (1,19 pour 0,976), la règle de la carte a gagné. Sa vraie trouvaille : la perte se coupe
  EXACTEMENT en deux, l'oubli du contexte et « le reste », et les deux étages de la recette n'agissent pas sur la
  même part : la réparation par formule reprend l'oubli seulement (2 modèles), l'étage global reprend le reste
  seulement (1 modèle). L'étage global n'est PAS une correction de confiance (une température rattrape 13 à 14 %).
  La constante de la loi 3 est localisée : c'est le prix d'une erreur liée à son jeton (1,70 à 1,86 fois la même
  erreur déplacée).
- 01:50. Lancés : (i) en file GPU, la vérification sur un 2e modèle de « l'étage global reprend le reste seulement »
  (prédiction figée : au moins 75 %) ; (ii) sixième mathématicien, conjecture d'unification : toute erreur se coupe
  en une part LIÉE aux jetons (qui devient l'oubli, se répare par formule, se recouvre entre attentions) et une
  part LIBRE (du bruit, qui s'additionne et que la formule ne voit pas). Si c'est vrai, les lois 3, 4, 5 et la
  coupure en deux sont un seul nombre par morceau. Retour avant 5 h 15.
- 04:10. Trois retours.
  (1) LOI 6 SUR UN AUTRE CONTENANT : TIENT. 0.6B avec des produits dans le MLP, zéro pas : 1,522 nat pour une
  bande figée de 1,391 à 1,599 ; rapport final / départ 0,704. C'était l'expérience n° 2 de l'arbitre.
  (2) SUPPRIMER CONTRE DÉGRADER, APRÈS ENTRAÎNEMENT : LES TROIS LIGNES TIENNENT. Tout garder à 1 bit : +0,161 nat
  (31,09 contre 26,47). 3 bits sur un tiers : +0,087 contre 2 bits. 1,46 bit et 2 bits : égalité (26,50 / 26,47),
  donc un PLATEAU de 1,5 à 2 bits. Le treillis paie encore après entraînement : +0,052 (27,88 contre 26,47).
  C'était l'expérience n° 1 de l'arbitre. Une graine par bras.
  (3) SIXIÈME MATHÉMATICIEN : MA CONJECTURE D'UNIFICATION EST RÉFUTÉE (3 tests sur 4). Elle n'est vraie que pour
  l'attention du premier bloc. Ce qu'il a trouvé : le prix d'une erreur c = 1 + (lien au jeton) + (cohérence entre
  positions), environ 0,4 chacun, sur trois modèles ; un morceau seul n'oublie presque pas, l'oubli est fabriqué
  par l'assemblage (2 à 3 % seul, 50 % ensemble) ; il est pair (une erreur de signe opposé fait oublier aussi) ;
  le 0,94 de la règle de niveau ne se dérive pas, c'est un ajustement de deux termes qui se compensent ; l'étage
  global rend moins quand le dégât est plus petit (0,68 à 0,87 selon le budget).
- 04:40. QUATRIÈME FAMILLE À L'AVEUGLE (Pleias-350m, 1,0 b/w) : LES QUATRE LIGNES TIENNENT. Chiffres figés à
  04:09:35 depuis la carte, run lancé après. Départ prédit 1,075 nat, mesuré 1,149 (+6,9 %, bande 0,978 à 1,172).
  Rapport final / départ 0,728 (bande 0,68 à 0,77). Final prédit depuis la carte seule 0,774, mesuré 0,837 (+8,1 %,
  bande 0,681 à 0,867). Contenants : neurones 23 blocs sur 23, produits 25 attentions sur 26. La formule du sixième
  mathématicien (final = Z0 / (1,12 + 0,18 Z0)) tombe à -3,4 %. RÉSERVE : 7 à 8 % d'erreur sur le niveau, dans mes
  bandes mais au-dessus des 5 % que l'arbitre demande pour parler de trouvaille majeure ; c'est le plus gros écart
  de la règle dans son domaine. En cours : 0,75 et 1,5 b/w sur ce modèle (après 7 h), part N sur le 1.7B.
- 05:05. « L'ÉTAGE GLOBAL REPREND LE RESTE, PAS L'OUBLI » SUR UN 2e MODÈLE : TIENT. 1.7B : la baisse de 0,242 nat
  vient à 90 % du reste (0,218) et à 10 % de l'oubli (0,024) ; ligne figée : au moins 75 %. Avec le 0.6B (93 %),
  deux modèles, une seule famille. Le run refait donne exactement le même chiffre (18,545).
- 05:10. SECOND ARBITRE (relit toute la nuit contre les journaux bruts). Verdict : « toujours un papier empirique
  modeste, meilleur qu'hier » ; la règle de niveau est « un ajustement utile pour un contenant près de 1 bit, pas
  une loi ». Mes calculs et l'ordre prédiction-puis-run sont confirmés. Ses corrections, acceptées :
  (a) Pleias ne départage pas la règle d'un rival trivial : « la moyenne des modèles précédents » passe aussi (-6,3 %
  contre +6,9 %). (b) La règle de niveau RATE sur le contenant produits du 0.6B : -13,5 %. Ce qui tenait là, c'est
  seulement le rapport final / départ. (c) « L'étage global reprend le reste » : ma ligne à 75 % ne pouvait pas
  échouer (le reste faisait déjà 83 %). Dire : il baisse le reste de 26 % et l'oubli de 14 %. (d) Le rapport 0,72
  est trop bas par la route zéro pas (moyenne 0,752). (e) Le gain du treillis (0,052) vaut environ deux écarts de
  graine. Compte de la nuit : 38 lignes tenues, 22 ratées ; tiennent les choix de contenant et les ordres, ratent
  les « tel mécanisme donne tel nombre ». Aucune de ses trois barres « trouvaille majeure » n'est franchie.
  À retirer : « six lois », « optimum à 2 bits » (c'est un plateau 1,5 à 2), « assemblage = 1,3 S ».
- 05:10. EN COURS : contenant produits à l'aveugle sur Pleias puis 0.6B (fin vers 06:10) ; Pleias à 0,75 et 1,5 b/w
  (cartes jusque vers 07:50, runs ensuite, vers 09:00).
- 06:22. SECOND CONTENANT, à l'aveugle, deux modèles (Pleias et 0.6B, produits partout, 1,0 b/w). Prédiction figée.
  (A) la règle de niveau avec 0,94 : RATÉE sur les deux (départ mesuré 1,549 et 1,520 pour 1,842 et 1,766 prédits).
  Les deux ratent du même facteur à 2,4 % près : la constante vaut 0,79 et 0,81 sur les produits contre 0,94 sur les
  neurones. Donc une constante PAR CONTENANT (ajustement sur deux points). (W) les neurones battent les produits
  après l'étage global : TENUE sur les deux, de 0,25 et 0,26 nat (dix écarts de graine). (G) final = Z0/(1,12+0,18 Z0) :
  TENUE sur les deux, à -1,5 % et +2,3 %. Ce qui se transporte d'un contenant à l'autre, c'est le passage du départ
  au final, pas le passage de la carte au départ.
- 06:48. ORDRE DE L'OPÉRATEUR au bilan : « les matheux doivent continuer : trouver ce qui se passe en dessous et le
  prouver, ou prouver que c'est impossible ». Lancés : `theory7a/` (ce qui fabrique la constante d'assemblage :
  cohérence des termes croisés contre saturation, par assemblages à signes tirés au hasard ; prédiction à l'aveugle
  sur les paires modèle/contenant non utilisées) et `theory7b/` (théorème de non-identifiabilité de la carte, témoin
  sur le 0.6B, dispersion à carte fixée = plancher de toute règle ; dérivation ou réfutation de la formule
  départ vers final).
- 07:05. L'ÉTAGE GLOBAL EST-IL SÉLECTIF QUAND L'OUBLI EST GROS ? (0.6B à 0,5 b/w, prédiction figée). Contrôle passé
  (94,307 retrouvé). Avant : oubli 0,701 + reste 1,446. Après : 0,523 + 0,958. L'oubli baisse de 25 %, le reste
  de 34 %. Ligne 1 (le reste baisse plus que l'oubli) : TENUE, à 3 écarts-types. Ligne 2 (« deux fois plus ») :
  RÉFUTÉE, de justesse (rapport 0,754 pour un seuil à 0,75). L'étage répare les deux parts, un peu plus le reste, et
  l'écart se referme quand le dégât grandit (rapports 0,38 puis 0,54 puis 0,75).
- 07:07. L'OPÉRATEUR : on pousse jusqu'au 4 janvier ; l'énoncé peut changer ; question centrale : « comment prédire si
  une quantification d'un modèle sera bonne ? ». Lancé : `theory8toy/` (modèle jouet exact : forme de la loi de
  composition, unité dans laquelle l'erreur s'additionne, prédictions figées pour les vrais modèles). Demandé à
  theory7a : consigner aussi les distances de Bhattacharyya, Hellinger et Fisher-Rao sur chaque assemblage, avec une
  ligne figée « l'erreur s'additionne dans cette unité, sans constante ».
- 08:06. MODÈLE JOUET RENDU (theory8toy). Prouvé dans un jouet exact : les erreurs indépendantes se composent par
  produit, 1 - Z/J = produit des (1 - s_i/J), J = la perte entre deux contextes sans rapport ; l'unité additive est
  -ln(1 - KL/J). La saturation seule donnerait 0,95 et 0,92 : l'écart 0,94 / 0,80 entre contenants N'EST PAS de la
  saturation, c'est de la cohérence entre erreurs (et ce que le recalage reprend). Changer de distance ne répare rien.
  Raté : le jouet donne l'ordre inverse des contenants, et il n'amplifie pas les erreurs déplacées comme les vrais
  modèles (1,84 à 2,50). Dix lignes figées pour les vrais modèles, à noter sur les mesures de theory7a.
- 08:06. PLEIAS À 0,75 b/w. Règle de niveau : RATÉE de peu (+10,4 %, bande à 9 %). Départ vers final : TENUE (-2,0 %).
  Final depuis la carte : TENUE (+6,1 %). Sur ce modèle la constante MONTE avec le dégât (1,005 puis 1,037).
- 08:53. PLEIAS À 1,5 b/w : les trois lignes TIENNENT (niveau +2,1 %, départ vers final -5,0 % en bord de bande,
  final depuis la carte -3,2 %). Sur les trois budgets de cette famille jamais vue, la règle de niveau tombe à
  +2,1 %, +6,9 %, +10,4 % : elle se dégrade quand le dégât grandit (constante 0,96 puis 1,00 puis 1,04).
- 08:55. IMPOSSIBILITÉ RENDUE (theory7b). PROUVÉ : aucune fonction de la carte ne donne le niveau du modèle assemblé.
  Témoin sur le 0.6B, même carte : 1,79 nat (vraie compression), 2,42 à 5,57 (signes tirés), 4,63 (morceaux qui ne
  réagissent pas à l'erreur héritée), 2,47 (suppression au hasard), 2,61 (bruit). Dispersion : 0,7 % dans un
  contenant, 7 à 15 % entre contenants, jusqu'à 50 % entre types d'erreur. Dessous : l'erreur transportée seule
  donnerait 3,3 S, la réaction des morceaux compressés la ramène à 1,24 S ; deux gros facteurs qui s'annulent.
  Formule départ vers final : non identifiée (huit formes font aussi bien) ; reste « la part qui subsiste baisse
  quand le dégât grandit ». Piste : prédire la RÉACTION (l'amortissement), pas le niveau.
- 08:56. Relancé : theory7b/resp/ (sonde de réaction : transport de l'erreur par le modèle d'origine et amortissement
  par les morceaux compressés ; calibrée sur le 0.6B, test à l'aveugle sur Pleias sur quatre types d'erreur, contre
  le rival « même rapport que sur le 0.6B »).
- 09:16. MÉCANISME RENDU (theory7a). Le vrai assemblage est SOUS chacun des 104 tirages de signes ; erreurs retournées :
  3,8 à 11,2 nats contre 1,2 à 2,4. La protection est un effet d'ensemble, impair. Les mêmes erreurs dans le réseau
  d'origine coûtent 3,1 à 3,6 fois plus : le réseau compressé amortit ses propres erreurs (tenu à l'aveugle sur
  Pleias). La constante par contenant de la recette vient du recalage de `down`, pas de l'assemblage. Curseur :
  1,36 -> 1,03 (neurones), 1,50 -> 1,08 (produits) ; pas de courbe unique. Aucune distance n'additionne. Pas de
  formule à l'aveugle pour le niveau. Lignes du jouet 2, 3, 4 réfutées sur ces mesures.
- 10:08. MON HYPOTHÈSE DE CONTRACTION : RÉFUTÉE telle quelle (0.6B et Pleias). « Contracter = bien » ne classe pas les
  types d'erreur (corrélation 0,39 pour 0,85 demandé). Le bout « ajouter = mal » est juste (miroir et bruit brut
  sont les deux pires), l'autre bout est faux : la suppression au hasard sans recalage contracte le plus mais ses
  erreurs s'additionnent de façon cohérente (7,3 S' en transport contre 3 à 4). Survit, faiblement : l'erreur
  orthogonale à la sortie (0,82 après coup sur le 0.6B, 0,75 figé sur Pleias, en bord de bande). La sonde à deux
  facteurs fait jeu égal avec le rival trivial (16,5 % contre 16,9 %). En cours, figé : le facteur de réaction
  semble dépendre du type d'erreur et pas du modèle ; test sur SmolLM2.
- 10:15. SONDE D'AMORTISSEMENT RENDUE : pas de lecture bon marché. L'identité niveau = somme x transport x réaction est
  exacte mais ne prédit pas ; lignes figées réfutées sur Pleias puis sur SmolLM2 (« la réaction est une constante
  par type d'erreur » : c'était de la chance). Tient sur trois modèles : à erreur locale égale, un recalage aux
  moindres carrés baisse le dégât assemblé (bruit -30, -22, -43 % ; suppression -9, -20, -31 %).
- 10:16. JOUET À INGRÉDIENTS RENDU. La normalisation avant chaque couche allume le bon ordre des contenants (14 jouets
  sur 15 avec, 0 sur 4 sans). L'amplification des erreurs déplacées ne se fait pas dans les blocs : l'énergie de
  l'erreur à la sortie du réseau s'additionne (0,99 / 1,29 / 0,98 sur trois vrais modèles), c'est la lecture finale
  qui amplifie, d'autant plus que le modèle est sûr de lui. Loi sans rien d'ajusté, trouvée après coup : Z = exp(Q) - 1,
  à 15 % sur 9 lectures réelles sur 9, pour les erreurs déplacées seulement. Six lignes figées pour un modèle neuf.
- 10:29. PRÉCISION CRITIQUE À TROIS BUDGETS : l'invariance est RÉFUTÉE. À 0,5 b/w le meilleur est 1,46 bit sur cinq blocs
  sur cinq (2 à 8 % de mieux que 2 bits) ; à 1,0 et 1,5 b/w c'est 2 bits. L'optimum glisse d'environ un demi-bit
  quand le budget triple. Reste vrai : à tout budget le meilleur est entre 1,46 et 2 bits, jamais 1 ni 3.
  Correction du journal : le point 102 lisait ses pertes sur des fenêtres d'entraînement.
- 11:55. « L'ERREUR À ANGLE DROIT » : un corrélat, PAS une cause. Mettre l'angle à zéro sans recalage ne donne pas le gain
  (suppression 1,45 contre 1,36 avec recalage ; bruit 1,86, pire que brut). Des neurones codés grossis de 20 % ont
  un angle pire que le bruit et coûtent 1,09 contre 1,79. Notre recette est déjà presque à angle droit (+0,07,
  +0,03) : pas de gain gratuit, la corriger fait même perdre 3 à 9 %. Reste debout sur trois modèles : le recalage
  lui-même baisse le dégât assemblé.
- 12:17. LOI DE LECTURE À L'AVEUGLE (Pleias, Llama). La lecture est UNIVERSELLE : la même formule, figée sur d'anciens
  modèles, donne la perte du vrai assemblage à 5 % en moyenne sur 9 lignes (toutes à moins de 12 %). MAIS ses deux
  entrées se lisent sur le modèle assemblé : elle ne prédit pas une quantification. La composition reste hors de
  portée depuis les morceaux seuls (règle figée réfutée : -13 %, +17 %). Fait régulier inexpliqué, six paires sur
  six : les erreurs des MLP se combinent à 0,76-0,84 de leur somme, celles des attentions à 1,39-1,67.
- 12:50. CE QUE LE RECALAGE IMPOSE : pas les conditions d'« angle droit » telles quelles (un quart de dose partout donne
  80 % du gain, un recalage complet sur un quart des activations n'en donne aucun). Une correction sans rapport avec
  les entrées ne gagne rien. Pratique : sur nos neurones codés, une demi-dose de recalage bat la dose complète de
  3,3 % (0.6B) et 5,1 % (Pleias, à l'aveugle) ; gain par rapport au choix actuel de la recette inconnu.
- 14:55. LANGAGES MATHÉMATIQUES RENDU (langs/). 16 cadres examinés, 3 gardés. (1) Projections successives (borne de Gao) :
  les erreurs d'omission ne s'emballent pas ; nos erreurs de morceaux se comportent comme des projections à la
  sortie ; ne vaut pas pour l'attention. (2) Budget d'erreur par l'adjoint : identité exacte qui répartit la perte
  assemblée entre morceaux pour une passe arrière ; pas encore testée par morceau. (3) Stabilité : le réseau
  compressé amortit (x0,27 à 0,40), l'original est neutre. ANTÉRIORITÉ à vérifier : arXiv 2609.11716 rapporterait
  déjà l'amortissement à 4 bits.

## 16:06, rendu « langages », deuxième tâche (point 153)
- Une passe arrière sur le modèle assemblé classe les morceaux par coût en place : corrélation de rang 0,91 et 0,89 sur le 0.6B, 0,91 et 0,92 à l'aveugle sur Pleias. La carte : -0,01, 0,22, 0,36, 0,53.
- Elle donne l'ordre, pas le niveau (surestime d'un facteur 1,6 à 2,0). 7 lignes tenues, 10 réfutées dont les 4 du défaut de projection, retiré.
- Article 2609.11716 lu : l'opposition des blocs à l'erreur héritée et l'expérience d'inversion sont à eux, à 4 bits. Que le réseau compressé amortit plus que l'original reste à nous.
- Usage calculé, non lancé : au plus -0,11 nat avant l'étage global, environ -0,04 après (estimation).

## 16:53, rendu « absorbabilité » (point 154)
- Une condition suffisante est prouvée (plafond au niveau de la lecture), mais elle est lâche d'un facteur 2 à 5 : aucune erreur réelle ne la remplit de près.
- Par construction, l'ordre doux < hasard < confiant tient 9 fois sur 9, dont 6 sur 6 à l'aveugle. Le niveau visé n'est pas atteint.
- Fait qui compte : les mêmes erreurs de MLP coûtent 3,25 nat portées par le réseau d'origine contre 1,08 par le réseau compressé (Llama). L'amortissement vient de la réponse du réseau, pas de la forme de l'erreur.
- Gain recette : 0 à 2 %.

## 17:23, rendu « loi corrigée » (point 155), et bras B30 de l'empilement
- Loi construite sans rien ajuster sur un modèle assemblé : le réseau d'origine porte l'erreur, et ce qu'un morceau codé efface de sa sortie, il l'efface aussi de sa réponse. Niveau à 6,0 % sur Pleias contre 16,9 % pour le rival ; égalité sur SmolLM2 toutes sortes confondues.
- Trois causes mesurées de l'écart aléatoire / entraîné : alignement (coût x 3), réponse du morceau codé (coût / 3), confiance des prédictions (1,5 à 1,8).
- Elle n'échappe pas au théorème d'impossibilité, rate les erreurs qui amplifient, ne fait rien gagner en calcul.
- Empilement, B30 (30 % de bits en plus à l'attention, 1 b/w) : 27,54 contre 26,47, pire. Levier fermé. Bras C05 en cours.

## 17:38, rendu de l'empilement (point 156)
- Un seul levier sur quatre améliore le chiffre final, et seulement à 0,5 bit par poids : le treillis à 1,46 bit, 46,97 contre 48,72 (2,6 % de la perte, une graine).
- À 1 bit par poids rien ne bouge : dose 0,5 partout 26,471 contre 26,470 ; facteur de sortie 26,52 ; plus de bits à l'attention 26,67 puis 27,54.
- Rien à empiler. La recette est au plancher de ce qu'elle peut donner à ce budget d'entraînement.

## 18:10, rendu de l'agent de conception (point 157)
- Pas de méthode d'un autre ordre. Trois conceptions incrémentales : structure choisie en place (-0,04 nat central, estimé), canaux de valeur entraînés, neurone inégal.
- Trois de ses cinq idées de départ avaient déjà été mesurées ici et écartées.
- Raison de fond : nos faits portent sur la combinaison des erreurs, qui ne pèse que 10 % de la perte. Les 90 % restants sont le coût propre de chaque amputation.
- Passe rapide (6 minutes), à ne pas prendre pour une recherche exhaustive.

## 18:22, rendu « littérature » de la conception en profondeur (point 158)
- Sous 20 = rapport 1,58 à l'original. Aucune méthode sans entraînement long n'y arrive sur un petit modèle à 1 bit par poids ; le meilleur publié est 1,78 à 1,81.
- Ce qui y arrive : entraîner tous les poids sur 100 millions à 1 milliard de jetons (1 à 2 jours de Mac, estimé).
- Trois imports sans changer le décodeur : plus de fenêtres de calibration (-0,04 à -0,10 nat), répartition en place, métrique tempérée. Empilés : 19,6 à 21,6 estimé.
- « Supprimer bat coder grossier » est déjà publié comme principe (DBW). ShamAN-Q répartit déjà ses bits entre blocs.
- 18 h 14 : l'agent de nuit a validé le livre de comptes exact, 8 sommes sur 8 à 0,01 % près.

## 18:33, rendu B de la conception en profondeur (point 159)
- Aucune méthode d'un autre genre sans entraînement long. Deux candidates tuées par mesure ce soir : supprimer des blocs entiers (net 0 à -0,03 nat), une mémoire lexicale (1,3 % de la perte au lieu des 20 % attendus).
- Où est la perte : 10 % des positions portent 56 % de l'excès, surtout des noms et mots en plusieurs jetons que le modèle d'origine connaît. C'est du savoir perdu.
- Conception proposée : entraîner les mots de treillis eux-mêmes, en partant de notre contenant réparé, sur 10 à 100 millions de jetons. Estimé 17,8 à 20,2. Chances sous 20 : 7 % à 10 millions de jetons, 30 % à 100 millions.
- Quitter Tetra : gain 0 à 0,02 nat, coût 0,02 à 0,05 nat plus un noyau.

## 20:46, rendu A de la conception en profondeur (point 160)
- Verdict : aucun contenant ne passe sous 20 à entraînement égal. Plafond mesuré : environ -10 % des dégâts par groupe avec un décodeur à un mot, -23 % avec un code idéal. Il faudrait -22 à -49 %.
- Où est la perte au 0.6B à 1 b/poids : suppression 57 %, codage 31 %, blocs 0 à 2 13 %.
- Ce qui prend plus de 15 % d'un groupe : seulement les canaux de valeur sur l'attention (-21 à -25 %, déjà au journal, jamais entraînés).
- Tetra : coûte au plus 0,05 nat contre un code idéal, 0,005 à 0,02 contre un vrai rival. Le scalaire 2 bits est pire de 1,4 dB.
- Les trois passes concluent pareil : sous 20 passe par un entraînement long qui bouge les poids gardés (1e8 jetons, un à deux jours de Mac).
- Agent de synthèse (non rendu, non vérifié) : loi v3 gelée puis testée à l'aveugle sur Danube, écart 7,1 % contre 29,8 % pour le rival.

## 20:56, relecteur contradictoire (point 161)
- La base « 22,8 à neuf fois les pas » n'a aucune dérivation sur disque : c'est moi qui l'ai écrite dans le cadre commun. Sa lecture : 23,4 à 23,7, fourchette 22,3 à 25,1.
- Les fenêtres de calibration étaient comptées deux fois : la base les suppose déjà.
- « Seul un entraînement long » venait d'une seule lecture de littérature, reprise par les deux autres agents.
- La recette actuelle au budget empilé et à 0,973 b/poids (le débit de ShamAN-Q) n'a jamais tourné.
- Ses chances : sous 20, 2 % sans entraînement long, 5 % avec 10 M de jetons, 15 % avec 100 M. Battre ShamAN-Q à bits égaux : 60 à 75 %.
- Quatre essais décisifs spécifiés, aucun lancé : valeur de tout le codage en place (2 h), canaux de valeur entraînés (45 min), fenêtres 128 contre 512 avec la recette actuelle (3 h), pilote de l'entraînement long avec plafond en réels (2 h).

## 21:07, agent de synthèse de la loi (point 162)
- Loi v3 « à mémoire » : l'erreur non expliquée d'un groupe compressé est remplacée le long du flux abîmé, pas ajoutée. Elle garde 17 à 45 % de sa valeur.
- Test à l'aveugle sur Danube, cinquième famille, prédiction gelée à 20:32 avant toute passe assemblée : 6,0 % d'écart sur sept sortes, contre 13,5 % pour l'ancienne loi et 24,8 % pour la rivale.
- Ce qui tombe : la loi v2, tout certificat d'erreur, le classement des groupes sur les produits de Danube.
- Franchise : sur les quatre sortes « réalistes », la simple somme des dégâts fait 8,2 %, presque autant. Et lancer l'assemblage sur 32 fenêtres prédit aussi bien, moins cher. La loi explique, elle n'économise rien.
- Non testé : 2 à 4 bits, modèle entraîné après compression, plusieurs graines.

## 21:41, artefact de démonstration de la loi publié
- Lien privé : https://claude.ai/artifact/2eciwY3infAK4S8QnvNGZc ; source viz/loi-memoire/index.html dans le dépôt principal.
- Correction relevée par l'agent et vérifiée dans memcheck_*.log : le « +8 à +36 % » est la loi v3 avec ajout au lieu de remplacement (colonne add, 1,076 à 1,355), pas l'erreur de l'ancienne loi v1. La v1 se trompe de -36 à +16 % à l'aveugle, parce que deux de ses erreurs se compensent en partie.
- Non vérifié : le rendu sur la page hébergée et sur Safari iPhone ; deux équations défilent dans leur cadre à 375 px.

## 21:45, loi à mémoire, cas 2 bits (intermédiaire, agent synth2)
- Qwen3-0.6B, arrondi simple à 2 bits : le modèle est détruit (KL 11,0 nat, plafond 11,9). Prédiction gelée à 21:43:52, mesure à 21:44:35, empreinte vérifiée.
- Somme des dégâts -59,7 %, ancienne loi -29,6 %, loi à mémoire -2,2 %. Les trois se séparent nettement.
- Mais un calcul sans mémoire qui ignore la réponse des groupes compressés donne +3,2 % : ce cas ne prouve pas que le terme de mémoire est nécessaire.
- Mémoire lue : c médian 0,05 ; lam ajusté 1,09, hors de la fourchette gelée 1,5 à 3,5.
- Verdict : tient, mais preuve faible. Le 3 bits tourne.

## 21:50, loi à mémoire, cas 3 bits (intermédiaire, agent synth2)
- Qwen3-0.6B, arrondi simple à 3 bits : dégâts 5,76 nat (plafond 11,9), cas non saturé.
- Somme -75,5 %, sans mémoire -19,4 %, ancienne loi -12,2 %, loi à mémoire +9,8 % (deux tirages : +9,0 et +10,7). La ligne des 10 % tient de 0,2 point.
- Mémoire lue sur les groupes seuls 0,23 et 0,18 ; vraie mémoire dans l'assemblage 0,23 et 0,20.
- « Une seule courbe » avec nos contenants à 1 bit : non montré, premiers signes contre (lam 1,09 et 1,55 ici, courbe lâche ; nos contenants semblent oublier plus vite). Comparaison à règles égales en cours.
- Piste post hoc : une courbe sans constante, c = recouvrement de la sortie du groupe entre flux d'origine et flux abîmé, ajuste aussi bien.

## 22:01, artefact de la loi mis à jour (version 1798318882-3f1a)
- Cinq schémas ajoutés : la chaîne, une couche en somme de flèches, ajouté contre remplacé, le sens de a, les traducteurs.
- Correction : « remplacer n'est pas réparer », le test qui sépare les deux n'est pas fait.
- La page est publique (réglage fait par l'opérateur après la première publication) ; la mise à jour est donc visible par quiconque a le lien.

## 22:16, loi à mémoire, cas 4 bits (intermédiaire, agent synth2)
- Qwen3-0.6B, arrondi simple à 4 bits : dégâts 0,93 nat. La somme est à -60 % même à 4 bits.
- Loi à mémoire -13,0 % : rate sa ligne des 10 % (pas réfutée, la réfutation était à 20). Ancienne loi -34 %, sans mémoire -33 %, courbe sans constante -9,9 %, assemblage direct sur 32 fenêtres -7,9 %.
- « Une seule courbe c(a) pour tous les formats » : RÉFUTÉ. Constante de 1,09 à 3,76 selon le format (rapport 3,4, limite gelée 2).
- Ce qui se transporte (mesuré, pas une ligne gelée) : à erreur entrante identique, la constante tombe entre 1,55 et 2,09 quel que soit le codeur, et la mémoire groupe par groupe corrèle à 0,95-0,98 entre codeurs. La mémoire semble fixée par la couche et par l'erreur qui arrive, peu par le codeur.

## 22:26, GPTQ : la porte de contrôle échoue au premier essai (agent synth2)
- Métrique de GPTQ : meilleure que l'arrondi sur 192 matrices sur 192. Mais dégâts par groupe pires sur l'attention des blocs 3 et 26 (0,076 contre 0,052 ; 0,099 contre 0,035). Tous les MLP sont meilleurs.
- Cause soupçonnée, non testée : calibration construite sans la première position, vers laquelle toute l'attention regarde.
- Décision : refaire la porte avec la première position incluse. Si elle passe, le cas GPTQ part. Si elle échoue encore, aucun réglage de plus : cas hybride étiqueté (GPTQ sur les MLP, arrondi sur l'attention).
- Loi K (mémoire par recouvrement des entrées) gelée à 22:22:50, avant toute lecture sur GPTQ.

## 22:43, cas GPTQ hybride (GPTQ sur les MLP, arrondi 3 bits sur l'attention ; agent synth2)
- Seconde porte : l'attention échoue encore (0,060 contre 0,052 ; 0,061 contre 0,035), donc repli sur le cas hybride comme décidé. Fait ouvert : GPTQ gagne dans sa métrique sur toutes les matrices d'attention et perd en dégâts sur deux groupes sur trois.
- Dégâts mesurés 2,38 nat. Somme -52,9 % ; sans mémoire +0,2 % ; ancienne loi -2,4 % ; courbe sans constante -9,4 % ; loi à mémoire -11,2 % ; loi K -11,5 % ; assemblage 32 fenêtres +8,9 %.
- La loi à mémoire rate ses 10 % et perd contre trois calculs plus simples sur ce cas.
- La mémoire lue seule prédit encore celle de l'assemblage (0,39 / 0,32 prédits, 0,38 / 0,32 mesurés). Ce qui manque : l'énergie du reste sur l'attention (1,47 mesuré, 1,02 dans la loi).
- La mémoire de GPTQ est celle de l'arrondi : constante 1,78 contre 1,82, écart 0,010 groupe par groupe. La forme de l'erreur du codeur ne change presque pas la mémoire. Ma prédiction K5 (GPTQ oublie plus vite) est réfutée.

## 22:57, trois théoriciens lancés (theory9/prior, derive, compose) ; carte d'attention figée ajoutée à la nuit
- Accord de l'opérateur. Lecture et calcul sur processeur, 0 $. GPTQ arrêté pour ce soir.

## 23:06, antériorité (point 163)
- Connu : les dégâts ne s'additionnent pas ; la récurrence exacte de l'erreur ; un objectif de bloc qui s'améliore pendant que le modèle se dégrade. Le mot « composabilité » est déjà pris.
- Proche et récent : arXiv 2608.08188 (août 2026) définit le même objet (le changement d'erreur d'un bloc entre entrée propre et abîmée), le trouve petit et le néglige.
- Non trouvé : la mémoire c comme grandeur mesurée, son indépendance au codeur, son usage pour prédire l'assemblage. C'est l'apport défendable, et il est étroit.
- Risque n° 1 : un papier dit qu'à 4 bits les dégâts s'additionnent. Notre arrondi est grossier (un pas par ligne, sans zéro). L'effet tient peut-être au niveau de dégâts, pas au nombre de bits.
- Risque n° 2 : d'après leur figure, l'effet paraît faible à partir de 4B. À mesurer sur un 4B.
- Lectures non vérifiées par moi à la source.

## 23:10, théoricien mémoire et énergie (point 164)
- Forme naturelle : la loi est la moyenne et la covariance d'un seul objet, le champ d'erreur du bloc. Mémoire = hors-diagonale, énergie = diagonale. Aucun terme ajouté ; le terme nu disparaît, remplacé par un nombre déjà lu.
- Mémoire = géométrie : une matrice normalisée donne 1/racine(1+t), un produit à porte (le MLP) donne 1/(1+t), sans codeur dedans. Vérifié sur données : GPTQ et arrondi ont la même mémoire à 0,009 près sur 27 MLP.
- Énergie = prix : dépend du codeur (GPTQ 1,40 fois l'arrondi). Pas de forme à une constante, sa tentative est réfutée.
- Non dérivé : sous de vraies erreurs héritées, l'oubli est 2 à 6 fois plus rapide que sous une erreur sans direction. C'est la direction de l'erreur, cause non trouvée.
- Attention : dérivé et vu sur un jouet seulement. Deux mesures demandées, avec leur ligne qui tue.

## 23:25, réseau aux poids aléatoires (intermédiaire, agent synth2)
- Jumeau à variances entraînées : chaotique, inutilisable. Jumeau d'initialisation aléatoire : utilisable, plafond 0,34 nat (prédictions presque uniformes, donc ses dégâts disent peu sur un modèle de langue). Une seule graine.
- Sur l'aléatoire, la somme est trop HAUTE (+52, +18, +5 % à 2, 3, 4 bits) ; sur l'entraîné elle était trop BASSE de 53 à 76 %.
- Mémoire sur l'aléatoire : suit la courbe sans constante à 0,02-0,05 près ; constante 0,93 à 1,07. Sur l'entraîné : 1,5 à 2,1, et la courbe sans constante rate de 0,14 à 0,19.
- Lecture : à l'initialisation, l'erreur d'une couche s'oublie au rythme où sa sortie change (part architecturale) ; l'entraînement ajoute de l'oubli par-dessus (part apprise).
- Ma prédiction « mémoire purement architecturale » : réfutée.
- Test passif contre actif démarré à 23:23.

## 23:34, go de l'opérateur pour enchaîner ; agent de lecture fidèle du papier 2608.08188 lancé (theory9/rival/)

## 23:41, lecture fidèle du papier 2608.08188 (point 165)
- Leur récurrence utilise des gains mesurés sur le modèle quantifié réel : elle DÉCRIT un run, elle ne PRÉDIT pas depuis des blocs seuls. Sortie : une énergie d'erreur, pas une qualité.
- Leur terme jeté est exactement ce que notre loi modélise (amortissement, mémoire, énergie).
- Correction : ce terme n'est PAS négligeable sur les gros modèles. D'après leur figure : 10 à 44 % de l'erreur propre à 4B, 6 à 35 % à 14B. Le risque « phénomène de petit modèle » recule.
- À ne pas écrire : « on bat leur prédiction ». Ils n'en font pas.
- Reproduction exacte impossible (ils lisent le jeu de test, réglages GPTQ non donnés). Porte honnête la plus proche spécifiée, codeur GPTQ groupé à écrire.

## 2026-12-27 00:08, théoricien GPTQ et assemblage (point 166)
- Paradoxe GPTQ expliqué par intervention : tout vient de la clé du premier jeton. Il reçoit 43 à 65 % de l'attention et pèse 1 jeton sur 1 024 dans la calibration.
- Réparation dans le codeur (peser les jetons par l'attention qu'ils reçoivent) : groupe d'attention 4 à 8 fois sous l'arrondi au lieu d'au-dessus.
- Modèle entier 0.6B à 3 bits : dégâts 2,28 (GPTQ ordinaire) -> 0,68 (GPTQ corrigé), soit 3,3 fois moins, et sous l'arrondi à 4 bits (1,05). Une graine, 4 fenêtres, calibration indépendante, antériorité non lue.
- Les morceaux pris seuls choisissent mal : ils préfèrent l'arrondi 4 bits au GPTQ 3 bits corrigé, l'assemblage dit l'inverse.
- Facteur d'assemblage : pas une propriété du format (2,5 sur le 0.6B, 0,67 sur Pleias pour le même arrondi). Son prédicteur est réfuté.
- Agent de nuit : loi avec énergie lue 8,4 -> 7,3 % d'erreur moyenne ; carte d'attention figée : l'excès d'énergie perd 76 % (26 groupes sur 27) ; incident de code déclaré (certaines lectures à 1 bit refaites).

## 2026-12-27 00:38, rapport final de l'agent de la nuit (point 167) ; base de perplexité lancée à 00:37
- L'oubli n'est pas fabriqué par nos contenants : il est là avec l'arrondi à 2, 3, 4 bits et GPTQ sur les MLP.
- « Une seule courbe » : réfuté. Ce qui se partage : à erreur entrante égale, la mémoire est la même quel que soit le codeur (écart 0,014 dans un groupe, 0,25 entre groupes, six codeurs).
- Loi v3 sur quatre quantifieurs ordinaires : 9,1 % d'erreur moyenne, contre 62 (somme), 20 (ancienne loi), 14 (sans mémoire). Avec l'énergie lue : 7,3 %.
- Échange de la forme d'erreur du codeur : la mémoire bouge de 0,028, l'énergie va de 0,70 à 1,32. Mémoire = couche, énergie = codeur.
- Carte d'attention figée : l'excès d'énergie disparaît (26 groupes sur 27).
- Passif contre actif : non séparé, aucun appui pour l'actif.
- Correction : « l'entraînement ajoute de l'oubli » ne vaut que pour les MLP.
- Incident déclaré : un bug de chargement, lectures concernées annulées et refaites ; un chiffre intermédiaire (classement 0,77 à 0,89 de la normalisation) contenait des lignes invalides.

## 2026-12-27 00:47, statisticien contradicteur (point 168)
- Le cœur survit : l'erreur est remplacée, pas ajoutée. Sur les 24 cases gelées, la loi fait 6,0 % en moyenne et 13 % au pire.
- Non montré : que la forme de la loi soit la bonne. Sur les quatre cas ordinaires elle ne mène que de 2 points sur la courbe sans constante, dans le bruit.
- « Même mémoire quel que soit le codeur » : vrai pour les MLP à 3 ou 4 contre 1, pas 18 contre 1. Non soutenu pour l'attention.
- Résultat le plus solide : la calibration pesée par l'attention (3,34 fois, intervalle 2,94 à 3,79). Risque : notre GPTQ de référence est inhabituel.
- Lire l'énergie (le changement de la v4) n'est pas encore un gain net.
- Ses chances : le remplacement survit à une 2e famille et 3 graines 85 % ; l'indépendance au codeur sur un quantifieur de production 40 % ; le gain GPTQ en calibration séquentielle 45 % ; la loi à 15 % près sur six cas 35 %.
- Erreur de vocabulaire de ma part : « calcul sans mémoire » désigne en fait une mémoire parfaite sans oubli.

## 01:50 (27/12) : base de perplexité rendue
Recette actuelle, budget empilé, 0,970 b/poids : validation 27,69 avant l'étage global, **22,11 après** (ancienne recette : 22,83 à 0,983 b/poids). Prédiction gelée 22,7 (21,9 à 23,5) : dans la bande, côté favorable. Débit 0,9699 au lieu de 0,973 demandé (ligne B3 ratée de 0,001, côté bas). Test estimé, non mesuré : environ 25,4 contre 26,19. Journal point 169. Suite : duel de la v4 lancé sur le Mac.

## 02:13 (27/12) : théoricien unificateur rendu (20 min, court)
Erreur relevée dans mon fichier V4 : les quatre erreurs que j'y cite ne sont pas celles de la v4 (mémoire encore ajustée). La v4 n'avait aucun score au gel. Piste neuve, exploratoire (2 fenêtres courtes, sa propre porte ratée sur une clause) : dans les MLP, l'oubli en trop disparaît à 82-84 % si chaque jeton reçoit l'erreur d'un autre jeton. La cause serait le lien entre l'erreur héritée et le jeton, pas la forme de l'erreur. Il dit aussi : aucune loi de ce type ne battra l'assemblage sur 32 fenêtres ; la v4 est une fermeture, pas un développement. Son pari (50 %) : deux causes d'oubli, remplacement à taux propre au bloc + perte de signal propre aux codeurs qui suppriment. Journal point 170.

## 02:55 (27/12) : porte de reproduction du papier publié, ratée
Leur courbe de gains est reproduite (écart médian 0,027), trois cibles sur cinq non. Aucun de leurs chiffres à côté des nôtres. Journal 171.

## 04:23 (27/12) : duel, huit cas neufs sur le 0.6B (point d'étape 2)
La v4 a la plus petite erreur moyenne : 4,1 % contre 6,1 (v3), 14,0 (K0), 15,2 (somme simple), 5,1 (assemblage direct, non séparé). Sa pire erreur est de -11,3 %. Elle perd cas par cas contre des rivaux plus simples sur 6 cas de 8. V1, V2, V5 tiennent, V6 tombe sur un cas (2,3 écarts types). Un seul modèle, celui où la loi est née : le vrai test est SmolLM2, en cours. Journal 172.

## 05:32 (27/12) : duel, neuf cas neufs sur SmolLM2 (point d'étape 3)
Sur la seconde famille la v4 perd contre la v3 (2,8 % contre 1,4). Sur les 17 cas des deux modèles elles sont à égalité (3,4 et 3,6), devant l'assemblage direct (4,4, non séparé), très loin devant la somme simple (16,9) et le « sans oubli » (20,3). V1 tient 12 sur 12, V3 tient sur le cas à 0,5 b/w (v4 -1,5 %, sans oubli +168 %), V6 tombe. Journal 173.

## 07:02 (27/12) : lecture de la littérature sur le GPTQ pondéré
Les deux idées sont déjà publiées telles quelles : pondération par l'attention reçue (RSQ, mars 2025), compensation de l'erreur héritée (GPTAQ, QEP, Qronos). Reste ouvert : choisir la force de correction, les poids des clés, et le sort du premier jeton, par une loi plutôt que par recherche. Journal 174.

## 07:38 (27/12) : duel rendu, 25 cas neufs sur trois familles
Erreur moyenne : v3 5,2 %, v4 5,3, assemblage direct 5,0, somme simple 17,0, « sans oubli » 26,6. La v4 ne bat ni la v3 ni l'assemblage direct. Test d'inclusion : la récurrence publiée (notre implémentation, gains lus sur le modèle assemblé) ne ferme pas à 0,5 bit (facteurs 2,33 et 4,09), la v4 y est à 0,99 et 1,00 sans assembler. Journal 175.

## 08:13 (27/12) : mélange de jetons, point d'étape sur le 0.6B (mise au point)
L'effet du jouet tient sur 8 fenêtres complètes et 27 MLP : l'oubli en trop disparaît quand on donne au MLP l'erreur d'un autre jeton (part reprise 0,94 pour GPTQ, au moins 1 pour l'arrondi). Le taux commun aux codeurs (kappa) tombe. Prédiction gelée, la seconde famille (Danube) tourne à l'aveugle. Journal 176.

## 09:17 (27/12) : mélange de jetons rendu, seconde famille à l'aveugle (Danube)
M1 tient avec une limite (le résultat dépend du signe donné à l'erreur mélangée ; propre une fois la moyenne commune retirée). M2 mort. Mes lignes : O1, O2, O4 tiennent, O3 tombe. L'erreur d'un bloc rétrécit le long de la vraie erreur héritée sur les deux familles ; effet dominant à 1 bit (-21 % / +25 %), faible à 3 bits (-3 % / +6 %). Journal 178.

## 09:28 (27/12) : théoricien du gradient rendu (processeur seul, 65 min)
La contraction est réelle, pas un artefact, et ne vient pas du codeur du bloc : le bruit d'amont fait répondre moins fort les blocs propres, et l'erreur d'un bloc rétrécit avec l'activité qui la porte. Pente = -A_k t, A_k propre au bloc propre (accord entre huit sources de bruit, rang .93 à .99). Un seul modèle, loi trouvée après coup. « g.d < 0 » retiré comme loi. Test à l'aveugle sur Danube spécifié, 10 min. Journal 180.

## 09:35 (27/12) : test à l'aveugle du théoricien sur Danube : son énoncé est mort
Le nombre A par bloc, lu avec du bruit aléatoire, ne prédit pas l'ordre des MLP sous un vrai codeur (rang .59, .30, .62 pour une ligne à .70). Le niveau moyen de la contraction reste prédit à 30 % près. Le test compagnon tient 8 sur 8 : la part de l'erreur héritée propre au jeton fait rétrécir l'erreur du bloc, sur deux familles et quatre codeurs. Journal 182.

## 11:17 (27/12) : K0 rendu, les deux lignes tiennent
Code parfait à structure égale : 27,72 devient 20,79 (-0,288 nat). Code gaussien idéal au même débit : 25,71 (-0,075 nat). Ce sont des oracles, pas des formats, sur l'ancienne recette. Le côté codage vaut donc la peine. K1 lancé à 11:17. Journal 183.

## 12:00 (27/12) : K1 rendu, la ligne tient
Canaux de valeurs : 27,78 puis 23,47 contre 34,25 puis 26,47 pour le témoin, soit -0,120 nat après le réglage global (ligne à -0,03). Réserve : le bras refait aussi un recalage de o en forme fermée, la part des canaux seuls n'est pas isolée. Suite prévue par le plan : le run empilé à 0,973 b/w. Journal 184. Test du seuil lancé sur SmolLM2.

## 12:33 (27/12) : test du seuil sur SmolLM2 (troisième famille), point d'étape
Les deux lignes qui pouvaient tuer la lecture à deux termes tiennent : l'ordre des seuils (1 bit 1,69 ; arrondi 1,16 ; GPTQ 0,63 sur les MLP) et le signe du terme qui contracte (27 à 31 MLP sur 31). Lois d'échelle, valeurs et lien avec l'assemblage tiennent. Deux lignes ratent de peu sur l'attention. Journal 185. Test de géométrie lancé.

## 14:41 (27/12) : test de géométrie rendu
À quantité d'erreur égale dans la mesure du codeur, remodeler l'erreur des MLP gagne 0,07 à 0,09 nat (27,72 devient 25,88 et 25,65). Ordre annoncé faux (ligne G1), trois lignes tiennent, pas d'issue nulle. Contrôles : ce n'est pas de la généralisation, et pas surtout de la composition : l'erreur du vrai codeur est presque deux fois plus grande sur le flux propre. Oracles, une graine. Journal 187. Run empilé lancé.

## 15:14 (27/12) : échange en contexte rendu
Mettre l'erreur tournée dans le modèle témoin, sans rien recalculer, fait PIRE (+0,068 nat). Le gain de 0,089 nat du bras tourné ne vient donc pas de la forme seule mais de ce que le bras recalcule, sans doute le recalage de la matrice de sortie des MLP. Mes deux cotes étaient fausses. Journal 190.

## 15:52 (27/12) : rotation du résidu côté sortie rendue
L'orientation du résidu compte pour 6 à 11 % du dégât sur l'arrondi et le 1 bit : le vrai résidu coûte MOINS cher qu'un résidu tourné de mêmes statistiques. Exception GPTQ (attention). La clause qui condamnait la v4 ne se déclenche pas, mais sa description ne suffit pas à fixer le dégât. Journal 192.

## 00:08 (28/12) : position aberrante, contrôle rendu
C'est une vraie activation massive du modèle : la fenêtre 13 commence par deux jetons « 0 » identiques, le second copie la position 0. Notre banc protège la position 0 mais pas sa copie. Un jeton sur 32 736 a fabriqué deux phrases du journal : « la v4 surestime de 1,4 à 2,5 fois l'énergie au premier tiers » est fausse (1,05 à 1,11), et l'écart de la récurrence publiée à 0,5 bit était sous-estimé (2,33 devient 3,3). Les scores des lois en KL ne bougent pas. Sur 40 chiffres recomptés : 8 faux, 7 changés, 25 inchangés. Exposés et pas encore revérifiés : les seuils de bascule. Journal 208.

## 00:56 (28/12) : audit des seuils rendu
Les seuils de bascule ne bougent pas quand on masque les positions massives (0,6 % au plus, cinq lignes sur cinq tiennent). Deux de mes prémisses étaient fausses : les sondes divisent déjà chaque jeton par sa norme, et elles lisent d'autres fenêtres. Le neuf : la valeur d'un seuil dépend de la façon de moyenner les jetons (1 bit : 1,7 à 3,0 en somme, 1,3 à 2,0 en moyenne par jeton). L'ordre et le côté par rapport à 1 tiennent dans les deux formes, sur quatre modèles. Journal 209.

## 02:12 (28/12) : étude de la direction rendue
Quatre lignes sur cinq tiennent. Les dérivées au point propre donnent le bon signe partout, mais la taille est trop grande d'un tiers au déplacement réel (ligne D2 ratée). Le signe systématique a une cause simple : le bloc codé répond moins que l'original (1 % à 3 bits, 33 % à 1 bit, 50 % à 0,5 bit), ce que la loi porte déjà. Ce que le tirage à l'aveugle perd en plus est petit (0,3 à 0,9 % par bloc). La loi dérivative reste telle quelle. L'inversion du 1.7B est dans l'angle de la pente. Journal 210.

## 02:53 (28/12) : loi dérivative (v5) rendue
Elle ÉCHOUE telle que gelée : 8,9 % d'erreur moyenne sur les 25 cas, pour un seuil de 7,3 (la loi lue fait 5,3). Elle tient là où le dégât est petit (1,6 % sur 10 cas) et casse au-delà (19,6 % sur les 5 plus gros). La mémoire se calcule très bien sans sonde, le signe de la pente et l'ordre des codeurs aussi ; l'énergie non : le développement continue de grandir là où la vraie énergie sature. J'ai testé une forme saturante sans constante sur ses données : l'erreur sur l'énergie des MLP tombe de 0,98 à 0,30 aux gros dégâts. Test lancé : loi v5s sur les 25 cas, puis six cas à l'aveugle. Journal 211.

## 03:02 (28/12) : deux dérivations rendues
Les deux tiennent. La réponse perdue d'un codeur sous 1 bit se calcule depuis le masque des neurones retirés et le modèle d'origine (rang 0,95 et 0,98 entre MLP). Sous arrondi, le signe de la pente est celui du changement d'énergie des activations internes : 27 MLP sur 27 sur le 1.7B, inversion tardive comprise. En taille, ma formule est courte de moitié (j'avais oublié deux matrices sur trois) ; le compte complet de l'agent tombe à 16 et 30 %. Journal 212.

## 04:54 (28/12) : six cas à l'aveugle rendus
Pas de loi complètement dérivative ce matin, selon la règle écrite avant. La loi à sondes (v4) passe son premier test à l'aveugle : 6 cas sur 6 à moins de 15 %, erreur moyenne 4,1 %. Ma réparation saturante échoue (11,4 %, trop basse 6 fois sur 6) et elle est abandonnée. Hors ligne mais utile : la loi sans sonde d'hier (v5) fait 7,6 % à l'aveugle, 5 cas sur 6 à moins de 15 %, au niveau d'une loi à sondes plus simple. Un raté commun à toutes les lois : GPTQ indépendant sur le 0.6B, prédit trop bas (9 à 26 %). Journal 213.

## 06:46 (28/12) : forme saturante, partie 1 rendue
Sur les 25 cas connus elle gagne un demi-point seulement (8,4 % contre 8,9), sous le seuil visé de 7,3. Elle baisse les 25 prédictions sur 25 : elle aide SmolLM2 et Llama (5,4 et 6,6 % contre 9,0 et 10,4) et abîme le 0.6B (11,9 contre 8,3). Le verdict de 4:54 ne change pas : pas de loi complètement dérivative. Le déficit du 0.6B sous GPTQ touche toutes les lois, sondes comprises, donc il ne vient pas de l'énergie. L'attribution terme par terme a démarré, rendu vers 9:15. Journal 214.

## 08:38 (28/12) : attribution terme par terme, cas simples rendus
Ce qui coûte ses points à la loi sans sonde, c'est surtout la réponse du bloc codé, pas l'énergie comme je le pensais. Lire la seule réponse fait passer l'erreur moyenne de 14,7 à 8,9 % sur huit cas (la loi à sondes fait 5,3) ; lire la seule énergie donne 12,6, et la mémoire ne change presque rien. Trois de mes cinq lignes échouent. Le déficit du 0.6B sous GPTQ est une fuite lente le long de la profondeur à partir du bloc 7, pas un bloc fautif. Réserve écrite avant : ces colonnes mélangent deux définitions, le tableau à deux objets tranchera vers 12:45. Journal 215.

## 10:02 (28/12) : paires rendues
La mémoire se calcule sans sonde : avec la réponse et l'énergie lues, la loi reste à moins de 1,8 point de la loi à sondes sur les huit cas. Il reste deux termes à dériver, dans cet ordre : la réponse (seule calculée, elle coûte 6,6 points) puis l'énergie fraîche (2,9 points). Sur GPTQ et sous 1 bit, leurs erreurs sont de signes opposés et se cachaient l'une l'autre dans la loi sans sonde, ce qui explique l'échec de la forme saturante. L'agent 2 gagne son pari scellé, trois cas sur trois. Journal 218.

## 12:04 (28/12) : attribution, rendu final
Mon découpage en « deux objets » ne s'additionne pas mieux, il s'additionne pire (7 à 49 points d'écart sur les huit cas) : ligne ratée, lecture abandonnée. Mélanger deux définitions n'expliquait pas la non-additivité, ça en cachait une partie. L'agent 2 avait raison : la lecture KL pèse lourd (jusqu'à 50 points) mais dans le sens opposé au total ; c'est la trajectoire qui domine. Ce qui tient pour la suite : dans la loi à sondes, la réponse calculée coûte 6,6 points, l'énergie 2,9, la mémoire 0,8 ; et l'application et le reste doivent venir de la même source. Journal 220.

## 12:12 (28/12) : la loi sur le 4B scellé, mesuré
Test à l'aveugle : la loi prédit le scellé à +14 % (ligne à 15, pas tranché), la somme simple à +62 %. Avant/après : le choix de la loi bat le scellé de 15,5 % en divergence et de 1,6 point de top-1 sur le banc de la loi ; tel que servi, 8 % et 0,6 point (non séparé de zéro). Mais l'essentiel du gain vient du déplacement de l'int4 de o_proj vers down_proj : des tirages au hasard qui font le même déplacement battent aussi le scellé, et l'un d'eux égale le choix de la loi dans la forme servie. La loi n'ajoute que 1,8 % sur la somme simple. Coût 2,06 $, cumul 2,52 $ sur 6. Journal 222.

## 13:05 (28/12) : MMLU du choix de la loi sur le 4B
Pas de gain : 63,12 contre 63,37 pour le scellé, écart −0,26 point [−0,89 ; +0,36], non séparé. Le contrôle redonne le scellé à l'identique, donc la mesure est propre. La cause, lue dans les relevés existants à 0 $ : sur les questions de MMLU, le choix de la loi n'est pas plus proche du modèle d'origine que le scellé (72,45 % d'accord contre 72,48 %). Le gain mesuré sur du texte WikiText ne s'est pas transmis là où MMLU lit. Sur MMLU lui-même, justesse, accord avec l'original et divergence bougent ensemble sur sept modèles, et le désaccord suit la racine carrée de la divergence. Coût total de l'essai 4B : 3,83 $ sur 6. Journal 223.

## 14:42 (28/12) : pourquoi la réponse calculée coûte, rendu
Aucune des trois causes testées ne porte l'écart : le second ordre n'en récupère que 16 %, le réglage de la régression rien, et dériver la norme empire (la garder exacte économise 5,6 points). Quatre de mes six lignes échouent. Le second ordre répare bien l'application des MLP, mais la prédiction ne suit pas. Ma lecture après coup : hors arrondis, le coût mesuré ne dépend pas de la qualité de l'application, donc il mesure surtout le mélange de deux sources. La loi sans sonde, avec application et moments au même ordre, fait 5,6 % sur les quatre cas hors arrondis (loi à sondes : 6,4), dont −0,5 et −1,0 % sous 1 bit. Elle rate les arrondis 3 bits. Journal 227.

## 17:35 (28/12) : quatre cas à l'aveugle sous 1 bit
La loi à sondes tient : 4 cas sur 4 à moins de 6,5 %, 3,7 % en moyenne. La version à un seul terme (la réponse perdue, une sonde par bloc) fait aussi bien : 3,1 %. La récurrence sans interaction se trompe de +190 %, la somme simple de 15 %. La loi sans sonde échoue (2 cas sur 4) : ses bons chiffres à 0,5 bit étaient un croisement, l'agent avait raison contre moi. Le top-1 est prédit à 1,7 point près sans constante. Dix cas à l'aveugle au total, dix dans les 15 %. Journal 232.

## 22:16, 28 décembre : premier retour de la seconde vague (théorie du choix)
- Un seul nombre dit si un changement gagne : le rapport entre la pente et deux fois le coût du pas. Au-dessus de 1/2, on gagne. Recompté sur les fichiers de l'agent 2 : 1,06 sur sa première architecture, 0,43 sur la seconde. Le signe est retrouvé 30 et 32 fois sur 32.
- Sur le 4B, la somme simple multipliée par une constante (0,623) prédit les sept répartitions à 1,7 % près. La loi fait 1,4 %, la réponse perdue seule 1,0 %. Tout est au niveau du bruit : aucun terme d'interaction n'est démontré là.
- Conséquence : une loi du niveau ne peut pas mieux choisir que la somme simple quand l'interaction est un facteur constant. Elle ne peut compter que si les candidats diffèrent par leur type de dégât. C'est le test de demain.
- Deux de ses propres lignes scellées échouent (règle d'abstention trop timide). Journal 254.

## 22:18, 28 décembre : le test du masque, et un deuxième retour de la seconde vague
- Masque : calculer la réponse perdue à partir des neurones retirés ÉCHOUE (26,8 % d'erreur, 3 arms sur 10). La part perdue est pourtant la bonne ; c'est la divergence qui ne suit pas. Cause non testée.
- La première loi du duel (V1), sans aucune sonde déplacée, fait aussi bien que la réponse perdue : 3,34 % contre 3,30 %, dix sur dix à moins de 6 %. La sonde déplacée n'apporte rien de visible sous 1 bit.
- La somme simple fois 1,135 fait 4,6 %. Rien n'est séparé entre V1, F, v4 et cette somme.
- Deux classes, deux facteurs : 1,135 sous 1 bit, 0,623 sur le 4B. À l'intérieur d'une classe, aucune loi du niveau ne change un choix.
- Décision (retour d'étape) : sur une tâche à quatre réponses, le nombre de réponses changées vaut la variation totale entre les deux distributions, à 10 % près (recompté sur 14 dumps). Sur le 4B, ce que vaut un déplacement en int4 sur MMLU et sur texte courant sont anti-corrélés (non recompté).
- Journal 255 et 256.

## 22:22, 28 décembre : troisième retour de la seconde vague (les 2 à 3 bits)
- Sous arrondi, c'est l'attention qui perd de la réponse : 0,039 au 0.6B à 3 bits, 26 groupes sur 27, cinq fois plus que les MLP (0,007). Recompté.
- Sous GPTQ, l'attention en GAGNE (−0,030, 22 groupes sur 27) et a une part le long de l'erreur héritée (26 sur 27). C'est la conjecture du critique, trouvée dans l'attention et pas dans les MLP.
- « Un codeur additif ne perd pas de réponse » tient donc pour les MLP seulement.
- Non recompté : ses deux théorèmes. Cinq de ses lignes scellées échouent, il le dit. Journal 257.

## 22:28, 28 décembre : la nuit s'enchaîne (ordre de l'opérateur : « tu lâches rien »)
- Correction : sur le 4B, le facteur d'interaction varie bien d'une répartition à l'autre (0,018 pour un bruit de 0,009). La phrase « aucun terme d'interaction démontré » était fausse. Ce qui reste vrai : la loi et la somme simple ne sont pas séparées sur sept points.
- Condition écrite pour qu'une loi change un choix : il faut que le facteur varie entre candidats plus que l'erreur de la loi. Le gain possible est du second ordre si les sommes sont étalées, du premier ordre si elles sont égales.
- Pour un changement de la matrice de sortie seule, toute la loi se calcule depuis les poids et un seul passage de l'original (algèbre vérifiée ; chiffres sur un bloc seulement).
- Le type de dégât ne fixe PAS le sens du facteur : c'est un produit de deux morceaux (mathématicien du théorème général).
- Diagnostic possible de l'échec du masque : une partie comptée deux fois. À confirmer par une loi corrigée, scellée.
- Lancés pour la nuit, à 0 dollar : le test par type de dégât (six types, loi depuis les poids, scellée) et le pilote de décision. Journal 258 à 261.

## 23:26, 28 décembre : la voie du masque tient après correction
- Loi du masque corrigée (réponse des neurones retirés lue sur l'original + interaction des neurones gardés) : +1,2 %, +6,4 %, +4,8 % sur trois conteneurs, là où l'ancienne faisait +41, +47, +32 %. Lu dans les journaux bruts.
- Sa variante sans aucun passage déplacé : +7,5, +8,2, +3,1 %.
- Loi figée avant la mesure, valeurs connues, auteur contredit par son propre pari : pas un test à l'aveugle.
- Les sept autres conteneurs sont lancés (50 min). Le test par type de dégât reçoit un second niveau, plus doux, qui devient le niveau principal. Journal 270 à 274.

## 23:33, 28 décembre : le contrôle du critique
- Mesurer le modèle assemblé sur un autre texte : 0,8 % d'erreur. Aucune loi ne fait mieux (3,3 %).
- Une constante lue sur l'AUTRE modèle fois la somme simple : 4,2 %. Pour la divergence seule, pas départagée de la loi. Mais elle ne donne pas le top-1.
- La carte complète est nécessaire : un nombre par groupe fait 7 % et 6 points de top-1 ; quelques directions, plus de 150 %.
- Une carte ajustée sur du bruit échoue (29 %). Ajustée sur le flux propre ou sur un vrai déplacement, elle tient.
- Journal 275. La carte est libre : les quatre tests de la nuit s'enchaînent.

## 23:42, 28 décembre : ce qui choisit bien, sur un vrai modèle
- Sur le 0.6B entièrement sous 1 bit, « quel groupe restaurer ? » : le gradient au modèle existant classe à 0,92 ; la somme simple à −0,10 (hasard). Recompté sur les fichiers bruts.
- Raison : un groupe d'attention pèse 3,07 fois sa mesure isolée, un MLP 0,53.
- Les formes à quelques nombres par bloc échouent toutes, leur auteur le dit.
- C'est le rival du critère qui gagne, pas notre loi. Elle n'a pas encore été interrogée sur cette question. Journal 277.

## 00:04, 29 décembre : incident de minuit, et la loi progresse à 3 bits
- Incident : à minuit, le nettoyage du système a vidé l'environnement Python partagé. Aucun résultat corrompu. Reconstruit à un endroit durable, ancien chemin rebranché dessus, testé à 00:03. Tous les calculs touchés sont relancés.
- Deux compressions à l'aveugle au 0.6B avant l'incident. GPTQ 3 bits : la loi enrichie fait −2,8 % là où l'ancienne faisait −11,1 %. Arrondi 3 bits : une loi SANS sonde fait +0,3 % là où la loi de base fait +11,2 %.
- La fuite du GPTQ est dans l'attention : interaction vraie mise dans l'attention seule +1,3 %, dans les MLP seuls −13,1 %.
- Note finale sur l'attention : trois théorèmes, et l'explication des trois signes (le GPTQ code mal une seule clé, celle de la première position).
- Masque corrigé : 4 conteneurs sur 10 avant l'incident, 3,8 % en moyenne. Journal 281 à 283.

## 00:53, 29 décembre : six notes finales sur huit
- Le gradient au modèle existant classe les groupes à restaurer à 0,92 (0.6B) et 0,95 (SmolLM2, scellé avant, recompté). La somme simple : −0,10 et +0,02.
- Aucune forme à quelques nombres par bloc ne choisit. Le « réseau aminci » comme point de départ échoue aussi (0,19 du vrai dégât).
- Indice sur les types de dégât (calcul d'appoint, pas le test scellé) : la somme simple ne classe pas les six types (−0,03).
- Deux alertes réglées : environnement Python vidé à minuit (reconstruit), disque presque plein à 00:36 (17 Go libres ensuite).
- Journal 284 à 288.

## 00:55, 29 décembre : six compressions à l'aveugle à 3 et 4 bits, trois familles
- Recompté sur le fichier brut. Erreur moyenne : loi de base 20,0 % ; loi complète à cinq passages 16,1 % ; **loi sans sonde enrichie 10,5 %**, 5 sur 6 à moins de 15 %.
- La loi sans sonde lit tout sur les poids et les activations du modèle d'origine.
- Ce qui tombe : le candidat de l'auteur (part alignée) ne marche qu'au 0.6B et est réfuté par sa propre ligne ; « la fuite est dans l'attention » ne vaut que pour le 0.6B ; sur l'arrondi SmolLM2 à 2,1 nat toutes les lois à sonde explosent (+47 à +57 %), non compris ; sur le GPTQ de Llama tout est trop bas de 14 à 26 %.
- Sans ce seul conteneur où les sondes explosent, la loi à cinq passages reste devant (8,2 % contre 11,7 %). Journal 289.

## 00:56, 29 décembre : CORRECTION du point précédent
- Deux des six compressions à l'aveugle sont dominées par une seule fenêtre de texte. Avec la médiane par fenêtre, recomptée : loi de base 16,8 % ; loi sans sonde 10,2 % ; loi à cinq passages 6,4 % ; sa variante enrichie 2,4 % (cinq compressions, trois familles).
- « La loi sans sonde est la meilleure » est RETIRÉ. Elle améliore la loi de base, elle ne bat pas les lois à sonde.
- La variante à 2,4 % a été choisie après coup, même si ses chiffres étaient figés avant chaque mesure. Journal 290.

## 01:37, 29 décembre : le test par type de dégât (le test de la nuit)
- Prédictions scellées avant tout modèle abîmé, recomptées. Cinq modèles de même dégât local (15 %) : la loi calculée depuis les poids donne la divergence à 1,6 % en moyenne et l'ordre exact ; la somme simple fois la meilleure constante : 24,6 %, et elle classe mal (0,50).
- À dégât local égal, le vrai dégât vaut de 1,14 à 4,12 fois la somme simple selon le type. Une constante ne suffit donc pas : première démonstration scellée.
- MAIS : la loi coûte un passage du modèle d'origine par candidat, soit le prix d'un assemblage. Pour deux types elle est une identité. Pour les autres, elle est le modèle assemblé à un terme près ; ce terme coûte 0 à 8 %.
- Aucun nombre calculé depuis les poids ne donne la divergence : élagage et troncature de rang ont la même erreur locale, la même réponse perdue, et 0,66 contre 1,89 nat.
- Les six lignes scellées tiennent aux deux niveaux. Journal 293.

## 02:21, 29 décembre : le pilote de décision
- Scellé avant, choix hachés avant d'ouvrir le lot d'évaluation, recompté. Sur le 0.6B à moitié élagué, « quels neurones échanger ? », à budget égal.
- Gradient au modèle existant : −58,5 millièmes de nat par site, 0 choix nuisible sur 6. Règle avec abstention : −58,3, pas départagée.
- Carte propre (famille de notre loi, sans modèle assemblé) : −46,8, soit 80 % du gain, 0 nuisible.
- Cible flux : −8,5. Somme simple : −0,8, nuisible 3 fois sur 6. Mesures directes au hasard : −4,6.
- Premier choix du projet où un prédicteur de la famille de la loi bat nettement la somme simple. Journal 295.

## 06:08, 29 décembre : la fin de nuit (journal 293 à 306)
- Types de dégât : à dégât local égal, la loi depuis les poids donne le niveau à 1,6 % (gros dégâts) et 0,8 % (niveau de nos produits) ; une constante fois la somme simple : 25 % et 11 %. Mais au niveau de nos produits la somme simple classe bien les types : aucun choix ne change.
- Décision : le gradient au modèle existant choisit le mieux pour un petit changement (0 nuisible sur 6) ; une carte propre garde 80 % du gain sans modèle assemblé. Sur un menu à moitié changé, les gains ne s'additionnent plus.
- Sous 1 bit, à l'aveugle sur quatre conteneurs : les lois tiennent à moins de 4,3 %, mais l'interpolation entre deux débits mesurés est plus proche trois fois sur quatre.
- 2 à 4 bits, candidat nommé à l'avance : la variante enrichie divise l'erreur par deux sur quatre compressions à l'aveugle (4,0 % contre 7,9 %), aucune ligne d'élimination ne se déclenche.
- Synthèse : la loi s'est améliorée en coût et en étendue ; elle donne un niveau fiable ; elle ne change pas encore un choix à moindre coût qu'une mesure.
