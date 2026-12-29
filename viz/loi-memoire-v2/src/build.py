# Builds viz/loi-memoire-v2/index.html from template.html and charts.py. Run from this folder: python3 build.py ../index.html
import sys, re
sys.path.insert(0, __import__("os").path.dirname(__file__))
from charts import bars, legend, legend_named, diagram_stream, diagram_square, diagram_tension, INK, MUT

PCT = "erreur moyenne sur la perte finale, en %"
T5 = [(0, "0"), (1, "1"), (2, "2"), (3, "3"), (4, "4"), (5, "5")]
T40 = [(0, "0"), (10, "10"), (20, "20"), (30, "30"), (40, "40")]
T20 = [(0, "0"), (5, "5"), (10, "10"), (15, "15"), (20, "20")]

A1 = bars([
    ("Mesure directe sur 32 autres fenêtres", .83, "0,83", "riv", "Le modèle assemblé, lu sur 32 autres fenêtres : 0,83 %"),
    ("MC : loi du masque corrigée", 3.09, "3,09", "law", "MC : 3,09 %"),
    ("F : V1 plus une sonde déplacée", 3.30, "3,30", "law", "F : 3,30 %"),
    ("V1 : carte propre, aucune sonde déplacée", 3.34, "3,34", "law", "V1 : 3,34 %"),
    ("Constante de l’autre modèle × somme simple", 4.17, "4,17", "riv", "Une constante lue sur l’autre modèle, fois la somme simple : 4,17 %"),
    ("v4 : cinq passages par groupe", 4.18, "4,18", "law", "v4 : 4,18 %"),
    ("MCv : MC sans passage déplacé", 4.22, "4,22", "law", "MCv : 4,22 %"),
], 0, 5, T5, PCT, "Erreur moyenne sur la perte finale, dix bras connus sous 1 bit. Mesure directe sur d’autres fenêtres 0,83 %. MC 3,09. F 3,30. V1 3,34. Constante fois somme simple 4,17. v4 4,18. MCv 4,22.")

A2 = bars([
    ("MC : loi du masque corrigée", -0.37, "−0,37", "law", "MC : −0,37 %"),
    ("V1 : carte propre, aucune sonde déplacée", 1.58, "+1,58", "law", "V1 : +1,58 %"),
    ("Interpolation entre les deux débits voisins", 1.89, "+1,89", "riv", "Interpolation entre les deux débits voisins : +1,89 %"),
    ("MCv : MC sans passage déplacé", 2.13, "+2,13", "law", "MCv : +2,13 %"),
    ("1,135 × la somme simple", -2.88, "−2,88", "riv", "1,135 fois la somme simple : −2,88 %"),
    ("F : V1 plus une sonde déplacée", -5.55, "−5,55", "law", "F : −5,55 %"),
], -6.5, 3, [(-6, "−6"), (-4, "−4"), (-2, "−2"), (0, "0"), (2, "+2")], "erreur signée sur la perte finale, en %",
    "Un bras à l’aveugle, erreur signée. MC −0,37 %. V1 +1,58. Interpolation +1,89. MCv +2,13. 1,135 fois la somme simple −2,88. F −5,55.",
    left=42, right=42)

B1 = bars([
    ("LW : la loi nourrie par les poids", 1.64, "1,64", "law", "LW : 1,64 %"),
    ("La meilleure constante × la somme simple", 24.6, "24,6", "riv", "La meilleure constante fois la somme simple : 24,6 %"),
    ("1,135 × la somme simple", 25.4, "25,4", "riv", "1,135 fois la somme simple : 25,4 %"),
], 0, 40, T40, PCT, "Essai des classes, niveau principal. LW 1,64 %. Meilleure constante fois somme simple 24,6. 1,135 fois somme simple 25,4.")

B2 = bars([
    ("LW : la loi nourrie par les poids", 1.73, "1,73", "law", "LW : 1,73 %"),
    ("La meilleure constante × la somme simple", 30.8, "30,8", "riv", "La meilleure constante fois la somme simple : 30,8 %"),
    ("1,135 × la somme simple", 39.5, "39,5", "riv", "1,135 fois la somme simple : 39,5 %"),
], 0, 40, T40, PCT, "Essai des classes, niveau dur. LW 1,73 %. Meilleure constante fois somme simple 30,8. 1,135 fois somme simple 39,5.")

B3 = bars([
    ("Coupe de rang guidée par les activations", 1.14, "1,14", "riv", "Coupe de rang guidée par les activations : 1,14"),
    ("Bruit", 1.15, "1,15", "riv", "Bruit : 1,15"),
    ("Suppression de neurones", 1.43, "1,43", "riv", "Suppression de neurones : 1,43"),
    ("Élagage", 1.66, "1,66", "riv", "Élagage : 1,66"),
    ("Coupe de rang SVD", 4.12, "4,12", "riv", "Coupe de rang SVD : 4,12"),
], 0, 4.5, [(0, "0"), (1, "1"), (2, "2"), (3, "3"), (4, "4")], "perte finale divisée par la somme simple",
    "Perte finale divisée par la somme simple, cinq classes au niveau principal. Coupe guidée 1,14. Bruit 1,15. Suppression 1,43. Élagage 1,66. Coupe SVD 4,12.")

C1 = bars([
    ("K0 : la référence, interaction mise à zéro", 16.8, "16,8", "riv", "K0 : 16,8 %"),
    ("K0s : aucune sonde, erreur remise à l’échelle", 10.2, "10,2", "law", "K0s : 10,2 %"),
    ("v4 : cinq passages par groupe", 6.4, "6,4", "law", "v4 : 6,4 %"),
    ("v4c : la candidate scellée, tuée", 5.6, "5,6", "law", "v4c : 5,6 %"),
    ("v4b : v4 plus deux coefficients", 2.4, "2,4", "law", "v4b : 2,4 %"),
], 0, 22, T20, "erreur moyenne, médianes par fenêtre, en %",
    "Cinq bras prédits à l’aveugle à 3 et 4 bits, médianes par fenêtre. K0 16,8 %. K0s 10,2. v4 6,4. v4c 5,6. v4b 2,4.")

# Results that came back on the morning of 2026-12-29 (journal points 304 to 307).
A3 = bars([
    (["§0.6B à 0,7 bit : entre deux débits connus", "MC"], -0.37, "−0,37", "law", "0.6B à 0,7 bit, MC : −0,37 %"),
    ("Rival gratuit : interpolation", 1.89, "+1,89", "riv", "0.6B à 0,7 bit, interpolation : +1,89 %"),
    (["§0.6B à 0,4 bit : hors de la plage connue", "MC"], -3.12, "−3,12", "law", "0.6B à 0,4 bit, MC : −3,12 %"),
    ("Rival gratuit : extrapolation", 0.93, "+0,93", "riv", "0.6B à 0,4 bit, extrapolation : +0,93 %"),
    (["§SmolLM2 à 0,65 bit : second modèle", "MC"], 3.12, "+3,12", "law", "SmolLM2 à 0,65 bit, MC : +3,12 %"),
    ("Rival gratuit : interpolation", -1.54, "−1,54", "riv", "SmolLM2 à 0,65 bit, interpolation : −1,54 %"),
    (["§SmolLM2 à 0,7 bit : seule l’attention change", "MC"], 4.24, "+4,24", "law", "SmolLM2 à 0,7 bit, MC : +4,24 %"),
    ("Rival gratuit : interpolation", -0.59, "−0,59", "riv", "SmolLM2 à 0,7 bit, interpolation : −0,59 %"),
], -4.5, 5.5, [(-4, "−4"), (-2, "−2"), (0, "0"), (2, "+2"), (4, "+4")], "erreur signée sur la perte finale, en %",
    "Quatre bras à l’aveugle sous 1 bit, erreur signée de la loi du masque corrigée MC et du rival gratuit. 0.6B à 0,7 bit : MC −0,37 %, rival +1,89. 0.6B à 0,4 bit, hors de la plage connue : MC −3,12, rival +0,93. SmolLM2 à 0,65 bit : MC +3,12, rival −1,54. SmolLM2 à 0,7 bit : MC +4,24, rival −0,59.",
    left=42, right=42)

B4 = bars([
    ("LW : la loi nourrie par les poids", 0.82, "0,82", "law", "LW : 0,82 %"),
    ("La meilleure constante × la somme simple", 10.9, "10,9", "riv", "La meilleure constante fois la somme simple : 10,9 %"),
], 0, 40, T40, PCT, "Essai des classes, niveau des produits, trois candidats où la loi n’est pas une identité. LW 0,82 %. Meilleure constante fois somme simple 10,9 %.")

C3 = bars([
    ("K0 : la référence, interaction mise à zéro", 18.5, "18,5", "riv", "K0 : 18,5 %"),
    ("K0s : aucune sonde, erreur remise à l’échelle", 11.8, "11,8", "law", "K0s : 11,8 %"),
    ("v4 : cinq passages par groupe", 7.9, "7,9", "law", "v4 : 7,9 %"),
    ("v4b : v4 plus deux coefficients", 4.0, "4,0", "law", "v4b : 4,0 %"),
], 0, 22, T20, "erreur moyenne, médianes par fenêtre, en %",
    "Confirmation désignée d’avance, quatre bras à l’aveugle à 3 bits, médianes par fenêtre. K0 18,5 %. K0s 11,8. v4 7,9. v4b 4,0.")

W1 = bars([
    ("1 classe laissée d’origine", -.116, "−0,116", "pub", "1 classe : −0,116 nat"),
    ("3 classes", -.235, "−0,235", "pub", "3 classes : −0,235 nat"),
    ("6 classes", .045, "+0,045", "riv", "6 classes : +0,045 nat"),
    ("11 classes", .047, "+0,047", "riv", "11 classes : +0,047 nat"),
    ("16 classes", .018, "+0,018", "riv", "16 classes : +0,018 nat"),
], -.3, .12, [(-.2, "−0,2"), (-.1, "−0,1"), (0, "0"), (.1, "+0,1")], "écart de KL, en nat (négatif : gradient seul meilleur)",
    "Balayage du budget sur du texte courant : KL du choix par le gradient seul moins KL du choix par les dégâts d’une classe seule. 1 classe −0,116. 3 classes −0,235. 6 classes +0,045. 11 classes +0,047. 16 classes +0,018.",
    left=46, right=46)

P1 = bars([
    ("Gradient pris sur l’ancre", .56, "0,56", "pub", "Gradient pris sur l’ancre : regret 0,56"),
    ("Règle R : gradient, rétrécissement, vérification", .75, "0,75", "pub", "Règle R : regret 0,75"),
    ("12 mesures directes guidées", 5.05, "5,05", "riv", "12 mesures directes guidées : regret 5,05"),
    ("Carte propre, sans modèle assemblé", 12.24, "12,24", "law", "Carte propre : regret 12,24"),
    ("Reconstruction locale", 50.19, "50,19", "riv", "Reconstruction locale : regret 50,19"),
    ("Cible sur le flux", 50.61, "50,61", "riv", "Cible sur le flux : regret 50,61"),
    ("16 mesures directes au hasard", 54.52, "54,52", "riv", "16 mesures directes au hasard : regret 54,52"),
    ("Somme simple", 58.32, "58,32", "riv", "Somme simple : regret 58,32"),
], 0, 60, [(0, "0"), (20, "20"), (40, "40"), (60, "60")], "regret moyen, en millièmes de nat par site",
    "Essai de décision 1, regret moyen en millièmes de nat par site. Gradient 0,56. Règle R 0,75. Douze mesures directes guidées 5,05. Carte propre 12,24. Reconstruction locale 50,19. Cible sur le flux 50,61. Seize mesures au hasard 54,52. Somme simple 58,32.")

P2 = bars([
    ("Dégât d’une classe seule (original, texte courant)", .2071, "0,207", "riv", "Dégâts d’une classe seule, lus sur du texte courant : 0,207"),
    ("Mesure directe : restaurations (ancre, tâche)", .2137, "0,214", "riv", "Mesure directe sur la tâche : 0,214"),
    ("Prix du second ordre (original, texte courant)", .2245, "0,225", "pub", "Prix du second ordre lu sur l’original, texte courant : 0,225"),
    ("Dégât d’une classe seule (original, tâche)", .3043, "0,304", "riv", "Dégâts d’une classe seule, lus sur la tâche : 0,304"),
    (["Gradient moins un terme de coût, forme scellée", "(ancre, tâche)"], .3654, "0,365", "pub", "Gradient moins un terme de coût, forme scellée, à l’ancre, sur la tâche : 0,365"),
    (["Gradient moins un terme de coût, forme scellée", "(ancre, texte courant)"], .3680, "0,368", "pub", "Gradient moins un terme de coût, forme scellée, à l’ancre, sur du texte courant : 0,368"),
    ("Prix du second ordre (original, tâche)", .3729, "0,373", "pub", "Prix du second ordre lu sur l’original, sur la tâche : 0,373"),
    ("Restaurations mesurées (ancre, texte courant)", .3863, "0,386", "riv", "Restaurations mesurées à l’ancre, texte courant : 0,386"),
    ("Huit tirages au hasard : moyenne et étendue", .3865, "0,387", "riv", "Huit tirages au hasard : moyenne 0,387, de 0,238 à 0,522"),
], 0, .6, [(0, "0"), (.2, "0,2"), (.4, "0,4"), (.6, "0,6")], "KL sur les quatre lettres de réponse, en nat",
    "Essai de décision 2, KL sur la tâche selon le prix qui a servi à choisir. Dégâts d’une classe seule sur texte courant 0,207. Mesure directe sur la tâche 0,214. Second ordre à l’original sur texte courant 0,225. Dégâts d’une classe seule sur la tâche 0,304. Gradient moins un terme de coût, à l’ancre, sur la tâche 0,365. Le même sur texte courant 0,368. Second ordre à l’original sur la tâche 0,373. Restaurations mesurées sur texte courant 0,386. Hasard 0,387 en moyenne.",
    whisker=(8, .238, .522))

PAIR = [("Élagage", "0,149", "0,149", "0,66"), ("Coupe de rang SVD", "0,149", "0,149", "1,89")]
S1 = bars([("Élagage", .149, "0,149", "riv", "Élagage : 0,149"), ("Coupe de rang SVD", .149, "0,149", "riv", "Coupe de rang SVD : 0,149")],
          0, .2, [(0, "0"), (.1, "0,1"), (.2, "0,2")], "erreur propre par MLP", "Erreur propre : élagage 0,149, coupe de rang SVD 0,149.")
S2 = bars([("Élagage", .149, "0,149", "riv", "Élagage : 0,149"), ("Coupe de rang SVD", .149, "0,149", "riv", "Coupe de rang SVD : 0,149")],
          0, .2, [(0, "0"), (.1, "0,1"), (.2, "0,2")], "part de réponse perdue", "Part de réponse perdue : élagage 0,149, coupe de rang SVD 0,149.")
S3 = bars([("Élagage", .6623, "0,66", "riv", "Élagage : 0,66 nat"), ("Coupe de rang SVD", 1.8925, "1,89", "riv", "Coupe de rang SVD : 1,89 nat")],
          0, 2.2, [(0, "0"), (1, "1"), (2, "2")], "perte finale mesurée, en nat", "Perte finale mesurée : élagage 0,66 nat, coupe de rang SVD 1,89 nat.")

DEFS = (f'<svg viewBox="0 0 1 1" width="0" height="0" class="defs" aria-hidden="true" focusable="false"><defs>'
        f'<marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{INK}"/></marker>'
        f'<marker id="ahm" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{MUT}"/></marker>'
        f'</defs></svg>')

SUB = {
    "DEFS": DEFS, "D_STREAM": diagram_stream(), "D_SQUARE": diagram_square(), "D_TENSION": diagram_tension(),
    "A1": A1, "A2": A2, "B1": B1, "B2": B2, "B3": B3, "C1": C1, "P1": P1, "P2": P2, "S1": S1, "S2": S2, "S3": S3,
    "LEG3": legend(["law", "pub", "riv"]),
    "A3": A3, "B4": B4, "C3": C3, "W1": W1,
    "LEG_A3": legend_named([("law", "MC, la loi du masque corrigée"), ("riv", "le rival gratuit : relier ou prolonger deux débits voisins")]),
    "LEG_W1": legend_named([("pub", "le gradient seul, lu au modèle existant, choisit mieux"), ("riv", "les dégâts d’une classe seule, lus à l’original, choisissent mieux")]),
}

here = __import__("os").path.dirname(__file__)
tpl = open(here + "/template.html", encoding="utf-8").read()
head, body = tpl.split("</head>", 1)

# French typography in the body only: apostrophes and non-breaking spaces.
body = body.replace("'", "\u2019")
for a, b in ((" :", "\u00a0:"), (" ;", "\u00a0;"), (" ?", "\u00a0?"), (" !", "\u00a0!"), (" %", "\u00a0%"), ("« ", "«\u00a0"), (" »", "\u00a0»")):
    body = body.replace(a, b)
body = re.sub(r"(?<=\d) (?=\d{3}(?!\d))", "\u00a0", body)
for w in ("essai 1", "essai 2", "régime 3", "Essai 1", "Essai 2", "Régime 1", "Régime 2", "Régime 3", "théorème W", "0.6B à", "1 bit", "3 bits"):
    body = body.replace(w, w.replace(" ", "\u00a0"))
for k, v in SUB.items():
    assert "[[" + k + "]]" in body, k
    body = body.replace("[[" + k + "]]", v)
left = re.findall(r"\[\[[A-Z0-9_]+\]\]", body)
assert not left, left
out = head + "</head>" + body
open(sys.argv[1], "w", encoding="utf-8").write(out)
print("written", sys.argv[1], len(out.encode("utf-8")), "bytes")
