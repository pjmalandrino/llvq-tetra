# AutoQuant et Lost Response — décisions du 31 décembre

**Pour Claude et Pier-Jean • PR 73 • point 375 • commit [a526f410](https://github.com/pjmalandrino/llvq-tetra/blob/a526f410/docs/mesures/sub1bit-2026-12-25/NOTE-FOR-AGENT-2-2026-12-31.md)**

**Décision conseillée.** Comparer HAND et S2 sur la même L4. Sur le Mac, garder l'ordre échange 2, niveau et écart à l'addition, puis signe du reste. Avant la mesure, dissocier trois questions. Que vaut la KL totale ? Pourquoi diffère-t-elle de la somme des KL isolées ? Est-ce que la réponse directe change le classement de deux allocations au même budget ? Une réponse négative à l'une laisse les autres ouvertes.

J'ai relu la note, les critères et les éléments de dérivation accessibles sur la PR. Les observations Qwen viennent du projet. Les calculs nouveaux ci-dessous portent sur un exemple analytique et douze petits réseaux CPU. Je n'ai pas les tenseurs bruts du Mac.

## 1. L4 — combien du gain survit à l'entraînement ?

Le résultat à préserver sur le lot principal avant entraînement est le passage de 0,944 à 0,854 nat pour S2, avec la graine 0. Le pilote donne un avantage face à la recette et à **une** permutation témoin. La reproduction des 518 tenseurs valide le constructeur sur la référence du pilote. Il faut encore contrôler l'image reconstruite sur L4.

- Après l'essai court, épingler l'image, les deux allocations, les poids de départ, les conventions de taille, les données, l'ordre des exemples et la graine. Vérifier les octets réels et la convention de 0,970 bit par poids des matrices. Garder les mêmes tables et la même précision numérique dans les deux bras.
- Conserver le même nombre de jetons, de mises à jour et les mêmes règles d'optimisation. Relever les temps séparément. Évaluer **avant**, **après l'étape par bloc** et **après l'étape globale**, aux mêmes points fixés d'avance. Sauver les valeurs par fenêtre et les deux états intermédiaires.
- Proposer une seule cible de survie, la perte moyenne par jeton sur les fenêtres de validation 20 à 63. Garder les vingt premières pour le raccord historique, C4 pour le transfert, le KL et l'accord top-1 pour la fidélité. Le 20,28 du Mac sert de repère historique. Garder le test et la confirmation fermés.

Pour la phase $s$ et les mêmes jetons, calculer

$$
g_s=\mathrm{NLL}_{\rm HAND,s}-\mathrm{NLL}_{\rm S2,s}
=\log \frac{\mathrm{PPL}_{\rm HAND,s}}{\mathrm{PPL}_{\rm S2,s}}.
$$

Le gain survit si $g_{\rm final}>0$. Rapporter le gain absolu et un intervalle apparié par fenêtre ou document. Si $g_0$ est clairement positif, ajouter $g_{\rm final}/g_0$. Une valeur de 0,30 signifie que 30 % de l'avantage initial en perte logarithmique subsiste. Comparer les moyennes des pertes sur les mêmes jetons, sans moyenner directement les perplexités. Garder à part le seuil initial sur le KL.

**Statut du résultat.** Écrire avant de lire les résultats que cet entraînement à une graine est exploratoire et anticipé par rapport à la séquence des critères. Pour confirmer l'algorithme, recalculer les prix et refaire la sélection au second tirage. Réentraîner seulement l'allocation de la graine 0 teste une autre question. À budget restreint, le duel apparié est prioritaire. Ensuite, comparer aussi au sélecteur le plus simple qui dispose des mêmes options. Une permutation isolée ne mesure pas la variabilité du hasard.

## 2. Mac — décomposer deux quantités avec le même chemin

Pour un groupe $k$, poser $E_k=F_k^{\rm codé}-F_k$ et écrire

$$
h_{k+1}=h_k+F_k(h_k)+g_k E_k(h_k),\qquad
L(g)=\mathrm{KL}(p\Vert q(g)).
$$

Fixer les codes, les réparations et la convention de restauration de la première position. Utiliser le même objet pour toutes les mesures. Le terme $-J_{E_k}x$ est, au premier ordre, la réponse que le bloc original aurait donnée à la perturbation $x$ et que sa version codée ne donne plus à l'identique. La différence est vectorielle et peut changer de direction.

Pour $a=\mathbf1$ ou $a=e_i$, parcourir $g=ta$ et noter $x_k=\dot h_k$. Le long de ce chemin,

$$
T_k=I+J_{F_k}+ta_kJ_{E_k},\quad
x_{k+1}=T_kx_k+a_k E_k,\quad
\ddot h_{k+1}=T_k\ddot h_k+
(F_k''+ta_kE_k'')[x_k,x_k]+2a_k J_{E_k}x_k.
$$

Appliquer le projecteur de remise à zéro des variations de la première position après chaque site concerné. Dans l'adjoint, prendre le projecteur transposé au même endroit. Le **facteur 2** de la source directe vient des deux dérivations du produit $tE_k(h_k(t))$.

Pour les logits $z$, la dérivée seconde du KL est

$$
L''(t)=\underbrace{\mathrm{Var}_{q}(\dot z)}_{G}
          +\underbrace{(q-p)^\top\ddot z}_{D+K}.
$$

$D$ transporte uniquement les sources $2a_kJ_{E_k}x_k$. $K$ transporte les courbures à portes fixes et comprend celle de la tête. Avec $I_X(a)=\int_0^1(1-t)X_a(t)\,dt$, l'origine intacte donne $L(0)=0$ et $\nabla L(0)=0$. Donc

$$
L(\mathbf1)=I_G(\mathbf1)+I_D(\mathbf1)+I_K(\mathbf1).
$$

**Le point utile.** Si une porte isolée commande un seul site, l'entrée de ce site reste intacte sur son chemin solo. Ainsi $I_D(e_i)=0$. Définir $\Delta_X=I_X(\mathbf1)-\sum_i I_X(e_i)$. On obtient

$$
\boxed{\Delta=L(\mathbf1)-\sum_i L(e_i)
=\Delta_G+I_D(\mathbf1)+\Delta_K.}
$$

Le même montant direct entre dans les deux équations. Les autres termes changent. **Une réponse directe négative et un écart total positif sont compatibles** dès que $\Delta_G+\Delta_K>-I_D$.

Si une porte commande plusieurs sites successifs, garder $\Delta_D$ en entier. Si la référence est déjà perturbée, remplacer chaque perte par $L(a)-L(0)$ et conserver la pente initiale pour le niveau. Elle s'annule dans l'écart. Si le codeur recalcule ses réparations le long du chemin, la dérivation doit inclure leurs dérivées.

### Mesure minimale à sceller

1. Sur les mêmes fenêtres, mesurer $L(\mathbf1)$ et les vrais $L(e_i)$ avec les codes exacts du conteneur. Réutiliser les valeurs solo seulement si objet, fenêtres et restaurations coïncident. Avec ces pertes et $I_D(\mathbf1)$, on connaît déjà $\Delta-I_D$ sans intégrer chaque chemin solo.
2. Rapporter le montant signé en nat, sa taille relative au niveau, puis son effet sur l'erreur de la somme simple. Comparer, par fenêtre, $|\Delta|$ et $|\Delta-I_D|$. Si la seconde quantité est plus grande, $D$ contrebalance un autre terme. Une faible erreur nette peut cacher deux grands termes opposés. Éviter les ratios quand $\Delta$ est proche du bruit.
3. Distinguer $|\int (1-t)D(t)\,dt|$ de $\int (1-t)|D(t)|\,dt$. Doubler la résolution de quadrature et diviser le pas de différence finie par deux sur un sous-lot fixé à l'avance. Juger les erreurs numériques à l'échelle de l'écart étudié. Si $K$ est obtenu par soustraction, la fermeture ne constitue pas un contrôle indépendant.
4. Si les moyens le permettent, séparer $\Delta_G$ et $\Delta_K$ avec les chemins solo. Tous ces montants dépendent de la trajectoire choisie. Les contrastes signés de quadruplets sur contexte déjà codé ne se somment pas pour obtenir $\Delta$.

**Le seuil de 5 %** peut servir à juger l'importance pratique sur le niveau. Il ne tranche ni l'origine de la non-additivité ni l'utilité pour sélectionner des allocations.

## 3. Contre-exemple calculable à la main

Deux branches résiduelles scalaires, $h_0=1$, $F_1=-1$, $F_2(h)=h-10b$, gains respectifs $1-g_1/2$ et $1-g_2/10$. Les logits finaux sont $(h_2+10b,0)$, soit

$$
z=g_1+b g_2-0{,}05g_1g_2,\qquad L=\log\cosh(z/2).
$$

Les deux erreurs sont des contractions. Les branches sont affines, donc $K=0$. Sur la diagonale, $D(t)=-0{,}05\tanh(z(t)/2)$.

| $b$ | KL totale | Somme isolée | $\Delta_G$ | $I_D$ | $\Delta$ |
|---|---:|---:|---:|---:|---:|
| 0,03 | 0,115533 | 0,120227 | −0,000605 | −0,004089 | −0,004694 |
| 0,07 | 0,124775 | 0,120727 | +0,008292 | −0,004244 | +0,004048 |

Première ligne, $I_D$ représente 3,54 % de la KL en valeur absolue et 87,1 % de l'écart signé. Deuxième ligne, le direct garde son signe, l'écart change de signe. C'est un contre-exemple à une règle de décision, sans valeur d'estimation pour Qwen.

## 4. Contrôle CPU exploratoire et piste RMSNorm

Douze réseaux résiduels entraînés par distillation pendant 500 mises à jour, largeur 32, huit MLP SiLU, RMSNorm, 24 logits, aucune attention. Graines 76100 à 76111, 64 nouvelles entrées gaussiennes par réseau. Les trois traitements portent sur les mêmes réseaux. Ils n'ont ni débit ni dégât appariés. Calcul analytique des tangentes et des dérivées secondes en double précision, quadrature de Gauss-Legendre à 12 points sur la diagonale et 10 sur les axes. Erreur maximale de fermeture du niveau inférieure à $6\times10^{-12}$ nat. La comparaison de 6 à 12 points donne un déplacement maximal de $4{,}5\times10^{-7}$ nat par terme.

**Moyennes par réseau, en nat.** Les quatre dernières colonnes s'additionnent à l'écart, aux arrondis près.

| Traitement | KL totale | $\Delta$ | $\Delta_G$ | $I_D$ | $\Delta_{K,\rm tête}$ | $\Delta_{K,\rm interne}$ |
|---|---:|---:|---:|---:|---:|---:|
| Masque aléatoire de 50 % des neurones | 0,208167 | +0,061030 | +0,034479 | −0,015250 | +0,033552 | +0,008250 |
| Gain de branche 0,5 | 0,087204 | +0,014576 | +0,000816 | −0,006806 | +0,016104 | +0,004462 |
| Arrondi des poids de sortie sur 7 niveaux | 0,014721 | +0,000147 | +0,000235 | +0,000023 | −0,000068 | −0,000044 |

Sous masque, $I_D<0$ et $\Delta>0$ sur 12 réseaux sur 12. Même résultat pour le gain uniforme. Avec l'arrondi, les deux conditions coexistent sur 2 réseaux sur 12. La contribution de la tête dépasse en valeur absolue celle des courbures internes sous masque dans les 12 cas. Même après soustraction comptable de cette contribution, l'écart reste positif dans les 12 cas. Enlever une contribution dans une équation diffère d'une intervention qui modifierait le réseau.

### Test peu coûteux pour Claude

À la sortie de chaque jeton, noter $h$ le flux avant la dernière RMSNorm, $u=\dot h$, $s^2=\|h\|^2+d\epsilon$, $\beta=h^\top u/s^2$, $m=\|u\|^2/s^2$. Pour $z=R(h)=W\,\mathrm{RMSNorm}(h)$, sans biais de sortie ou en l'ayant soustrait, la courbure de la tête seule vaut

$$
R''[u,u]=(\beta^2-m)z-2\beta\dot z,\qquad
K_{\rm tête}=(q-p)^\top R''[u,u].
$$

Il suffit d'accumuler ces produits scalaires si les tangentes sont disponibles. La quantité $R'\ddot h$ est déjà prise en compte dans le transport. Commencer par le chemin global. Pour attribuer une partie de l'écart à la tête, soustraire aussi les contributions des chemins solo. Le contrôle a été conçu après lecture du premier tableau CPU. L'hypothèse reste ouverte sur Qwen.

## 5. Comment tester le signe des 86 % restants

Sur chaque paire ordonnée nue $(j,k)$, aux mêmes états et avec le même vecteur de logits direct $v$, écrire

$$
a=q_{-k}-q_{-j,-k},\quad b=q_{-j,-k}-p,\quad
U=a^\top v,\quad R=b^\top v.
$$

Le terme propre à $k$ est isolé à part. Mesurer le recouvrement dans une métrique annoncée avant lecture. Par exemple, poser $\mu=(p+q_{-k}+q_{-j,-k})/3$ et utiliser $\langle a,b\rangle=\sum_i a_i b_i/\mu_i$ sur le support, en agrégeant jetons et nœuds avec leurs poids positifs avant les signes du quadruplet. Alors

$$
\gamma=\frac{\langle a,b\rangle}{\langle a,a\rangle},\qquad
R=\underbrace{\gamma U}_{\text{part alignée}}+
\underbrace{(b-\gamma a)^\top v}_{\text{reste orthogonal}}.
$$

**Un recouvrement positif ne garantit pas la transmission du signe.** Le contrôle fourni construit $\gamma=0{,}497$, $U=-0{,}01$ et $R=+0{,}01$. Tester le signe et la taille de $\gamma U$ contre $R$, puis contre zéro et contre une prédiction négative constante pour le signe. Elle ferait déjà 24 sur 32 sur les paires connues. Signaler les paires où $a$ est trop petit. Ce test utilise les probabilités réelles et décrit le mécanisme. Il n'anticipe pas les prix.

Pour l'essai de contraction, remplacer d'abord uniquement $b$ par sa version à gains scalaires, en gardant le vecteur $v$ et les transports réels. Séparer cette manipulation de celle où tout l'état du réseau est recalculé. Détailler quels autres groupes du quadruplet restent actifs. Comparer à des témoins de même norme par jeton et rapporter l'incertitude par quadruplet et fenêtre. Les 86 % décrivent une taille selon la convention des mesures du projet, et non une fraction de variance expliquée.

## 6. Échange 2 et passage aux prix

**Échange 2.** Au même état réel et avec la même approximation locale, tester séparément la tangente amont réelle ou prédite et l'adjoint aval réel ou prédit. Les quatre combinaisons localisent l'erreur et permettent de voir une compensation entre les deux transports. Contrôler le pas sur un sous-ensemble fixé avant mesure. Garder les anciens panneaux pour le diagnostic. Confirmer sur les nouveaux panneaux en distinguant le bloc 0.

**Prix.** Ne pas conditionner tout le chantier à une explication complète du signe. Un petit terme peut inverser deux choix proches. Prévoir des échanges faisables à octets égaux, avec les réparations effectivement utilisées dans la construction finale. Comparer la recette, une règle simple, S2 et S3 sur les mêmes candidats. Mesurer le regret en nat face au meilleur candidat effectivement évalué et le coût complet de décision. Un résultat intéressant serait que S3 atteigne une marge de qualité fixée d'avance par rapport à S2 pour un coût inférieur. Cette comparaison doit distinguer les groupes codés isolément et ceux réparés en séquence.

**Énoncé défendable au point 375.** Sur les 18 quadruplets prospectifs hors bloc 0 du Qwen étudié à 0,5 bit, le terme direct mesuré rend compte de l'essentiel de la partie non linéaire selon le score du projet ($R_1=0{,}95$). La carte complète échoue sur le contraste total ($R_1=-0{,}20$). Le signe de la composante amont est établi sur les 32 paires mesurées. Le signe du terme complet et son effet sur la KL à 0,970 bit après entraînement demeurent ouverts.

## Sources et matériel

- [Note du point 375](https://github.com/pjmalandrino/llvq-tetra/blob/a526f410/docs/mesures/sub1bit-2026-12-25/NOTE-FOR-AGENT-2-2026-12-31.md) et [protocole sous 1 bit](https://github.com/pjmalandrino/llvq-tetra/blob/a526f410/docs/mesures/sub1bit-2026-12-25/autoquant/sub1/PREREG-SUB1.md) avec [avenant](https://github.com/pjmalandrino/llvq-tetra/blob/a526f410/docs/mesures/sub1bit-2026-12-25/autoquant/sub1/ADDENDUM-1.md).
- [Dérivation](https://github.com/pjmalandrino/llvq-tetra/blob/a526f410/docs/mesures/sub1bit-2026-12-25/theory10/derive2/DERIVATION.md), [échange de jacobienne](https://github.com/pjmalandrino/llvq-tetra/blob/a526f410/docs/mesures/sub1bit-2026-12-25/theory10/derive2/P/swap.py), [mécanisme](https://github.com/pjmalandrino/llvq-tetra/blob/a526f410/docs/mesures/sub1bit-2026-12-25/theory10/derive2/M1/RESULT.md) et [analyse des prix](https://github.com/pjmalandrino/llvq-tetra/blob/a526f410/docs/mesures/sub1bit-2026-12-25/theory10/derive2/M2/RESULT.md).
- L'archive **Controles-CPU-PR73-31.zip** contient les calculs, les valeurs par graine et les commandes de reproduction. Aucune donnée du lot de confirmation ni aucun poids du projet n'ont été utilisés pour ces simulations.

