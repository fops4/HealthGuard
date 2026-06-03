"""
=============================================================
  TEST — Prédiction de Maladies par Symptômes
  Charge les modèles déjà sauvegardés dans models/
=============================================================
Usage :
  python test_diagnostic_medical.py          # simulation 6 cas
  python test_diagnostic_medical.py -i       # mode interactif
=============================================================
"""

import os
import sys
import json
import textwrap
import numpy as np
import joblib

# ── Chemins ────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR   = os.path.join(BASE_DIR, "models")
PATH_SVM     = os.path.join(MODELS_DIR, "svm_final.pkl")
PATH_XGB     = os.path.join(MODELS_DIR, "xgboost_backup.pkl")
PATH_DT      = os.path.join(MODELS_DIR, "decision_tree.pkl")
PATH_MLP     = os.path.join(MODELS_DIR, "mlp_models.pkl")
PATH_SCALER  = os.path.join(MODELS_DIR, "mlp_scaler.pkl")
PATH_LE      = os.path.join(MODELS_DIR, "label_encoder.pkl")
PATH_META    = os.path.join(MODELS_DIR, "metadata.json")

# ── Couleurs ANSI ──────────────────────────────────────────
G   = "\033[92m"
R   = "\033[91m"
Y   = "\033[93m"
B   = "\033[94m"
C   = "\033[96m"
W   = "\033[97m"
DIM = "\033[2m"
RST = "\033[0m"
BOLD= "\033[1m"

def banner(title, color=C):
    w = 60
    print(f"\n{color}{BOLD}{'═'*w}\n  {title}\n{'═'*w}{RST}")

def ok(msg):   print(f"  {G}✔  {RST}{msg}")
def fail(msg): print(f"  {R}✘  {RST}{msg}")
def warn(msg): print(f"  {Y}⚠  {RST}{msg}")

# ══════════════════════════════════════════════════════════
#  CHARGEMENT DES MODÈLES
# ══════════════════════════════════════════════════════════

def load_models():
    banner("CHARGEMENT DES MODÈLES SAUVEGARDÉS")
    try:
        svm    = joblib.load(PATH_SVM);    ok(f"SVM           chargé  ({PATH_SVM})")
        xgb    = joblib.load(PATH_XGB);    ok(f"XGBoost       chargé  ({PATH_XGB})")
        dt     = joblib.load(PATH_DT);     ok(f"Decision Tree chargé  ({PATH_DT})")
        mlp    = joblib.load(PATH_MLP);    ok(f"MLP           chargé  ({PATH_MLP})")
        scaler = joblib.load(PATH_SCALER); ok(f"Scaler MLP    chargé  ({PATH_SCALER})")
        le     = joblib.load(PATH_LE);     ok(f"LabelEncoder  chargé  ({PATH_LE})")
        with open(PATH_META) as f:
            meta = json.load(f)
        feature_cols = meta["feature_cols"]
        ok(f"Metadata      chargée — {len(feature_cols)} symptômes, {len(meta['classes'])} maladies")
    except FileNotFoundError as e:
        fail(f"Fichier manquant : {e}")
        fail("Vérifiez que le dossier 'models/' est au même niveau que ce script.")
        sys.exit(1)

    # Wrapper MLP pour appliquer le scaler automatiquement
    class MLPWrapper:
        def __init__(self, model, scaler):
            self.model  = model
            self.scaler = scaler
        def predict(self, X):
            return self.model.predict(self.scaler.transform(X))
        def predict_proba(self, X):
            return self.model.predict_proba(self.scaler.transform(X))

    models = {
        "Decision Tree": dt,
        "SVM"          : svm,
        "XGBoost"      : xgb,
        "MLP"          : MLPWrapper(mlp, scaler),
    }
    return models, le, feature_cols


# ══════════════════════════════════════════════════════════
#  SIMULATION — 6 CAS CLINIQUES
# ══════════════════════════════════════════════════════════

CAS_CLINIQUES = [
    {
        "id"       : "CAS 1 — Dengue",
        "vrai"     : "Dengue",
        "note"     : "Fièvre, éruption cutanée, douleurs articulaires, douleur derrière les yeux",
        "symptomes": ["skin_rash", "chills", "joint_pain", "vomiting", "fatigue",
                      "high_fever", "headache", "nausea", "loss_of_appetite",
                      "pain_behind_the_eyes", "back_pain", "malaise",
                      "muscle_pain", "red_spots_over_body"],
    },
    {
        "id"       : "CAS 2 — Diabète",
        "vrai"     : "Diabetes ",
        "note"     : "Fatigue, faim excessive, polyurie, vision floue, perte de poids",
        "symptomes": ["fatigue", "weight_loss", "restlessness", "lethargy",
                      "irregular_sugar_level", "blurred_and_distorted_vision",
                      "obesity", "excessive_hunger", "increased_appetite", "polyuria"],
    },
    {
        "id"       : "CAS 3 — Tuberculose",
        "vrai"     : "Tuberculosis",
        "note"     : "Toux persistante, crachats sanglants, fièvre, sueurs nocturnes, perte de poids",
        "symptomes": ["chills", "vomiting", "fatigue", "weight_loss", "cough",
                      "high_fever", "breathlessness", "sweating", "loss_of_appetite",
                      "mild_fever", "yellowing_of_eyes", "swelled_lymph_nodes",
                      "malaise", "phlegm", "chest_pain", "blood_in_sputum"],
    },
    {
        "id"       : "CAS 4 — Crise cardiaque",
        "vrai"     : "Heart attack",
        "note"     : "Douleur thoracique, essoufflement, vomissements, transpiration",
        "symptomes": ["vomiting", "breathlessness", "sweating", "chest_pain"],
    },
    {
        "id"       : "CAS 5 — Hypothyroïdie",
        "vrai"     : "Hypothyroidism",
        "note"     : "Fatigue, prise de poids, mains froides, dépression, thyroïde gonflée",
        "symptomes": ["fatigue", "weight_gain", "cold_hands_and_feets", "mood_swings",
                      "lethargy", "dizziness", "puffy_face_and_eyes", "enlarged_thyroid",
                      "brittle_nails", "swollen_extremeties", "depression",
                      "irritability", "abnormal_menstruation"],
    },
    {
        "id"       : "CAS 6 — Typhoïde",
        "vrai"     : "Typhoid",
        "note"     : "Fièvre élevée, maux de ventre, constipation, aspect toxique",
        "symptomes": ["chills", "vomiting", "fatigue", "high_fever", "headache",
                      "nausea", "constipation", "abdominal_pain", "diarrhoea",
                      "toxic_look_(typhos)", "belly_pain"],
    },
]


def encode_symptoms(symptomes, feature_cols):
    vec = np.zeros((1, len(feature_cols)))
    valid, invalid = [], []
    for s in symptomes:
        if s in feature_cols:
            vec[0, feature_cols.index(s)] = 1
            valid.append(s)
        else:
            invalid.append(s)
    return vec, valid, invalid


def run_simulation(models, le, feature_cols):
    banner("SIMULATION — 6 CAS CLINIQUES")
    score = {m: 0 for m in models}

    for cas in CAS_CLINIQUES:
        print(f"\n  {B}{BOLD}{'─'*55}")
        print(f"  {cas['id']}{RST}")
        print(f"  {DIM}{cas['note']}{RST}")
        print(f"  Symptômes : {', '.join(cas['symptomes'])}")
        print(f"  Attendu   : {W}{BOLD}{cas['vrai']}{RST}\n")

        vec, _, _ = encode_symptoms(cas["symptomes"], feature_cols)

        for mname, model in models.items():
            pred    = le.classes_[model.predict(vec)[0]]
            correct = pred.strip().lower() == cas["vrai"].strip().lower()
            mark    = f"{G}✔  CORRECT{RST}" if correct else f"{R}✘  INCORRECT{RST}"
            proba_str = ""
            if hasattr(model, "predict_proba"):
                p = model.predict_proba(vec)[0].max()
                proba_str = f"  {DIM}(confiance : {p:.1%}){RST}"
            print(f"    {mname:<18} → {BOLD}{pred}{RST}  {mark}{proba_str}")
            if correct:
                score[mname] += 1

    # Score final
    n = len(CAS_CLINIQUES)
    print(f"\n  {C}{BOLD}{'─'*45}\n  SCORE FINAL  (/{n} cas)\n  {'─'*45}{RST}")
    for mname, s in score.items():
        bar   = "█" * s + "░" * (n - s)
        color = G if s == n else (Y if s >= 1 else R)
        print(f"  {mname:<18}  {color}{bar}  {s}/{n}{RST}")


# ══════════════════════════════════════════════════════════
#  MODE INTERACTIF
# ══════════════════════════════════════════════════════════

def run_interactive(models, le, feature_cols):
    banner("MODE INTERACTIF — Entrez vos symptômes", color=Y)
    print(f"  {DIM}Symptômes séparés par des virgules.")
    print(f"  'liste' → tous les symptômes disponibles  |  'quitter' → sortir{RST}\n")

    while True:
        raw = input(f"  {Y}Symptômes > {RST}").strip()
        if raw.lower() == "quitter":
            break
        if raw.lower() == "liste":
            print(textwrap.fill(", ".join(sorted(feature_cols)),
                                width=70, initial_indent="  ", subsequent_indent="  "))
            continue

        syms = [s.strip() for s in raw.split(",")]
        vec, valid, invalid = encode_symptoms(syms, feature_cols)

        if invalid:
            warn(f"Non reconnu(s) : {invalid}")
        if not valid:
            fail("Aucun symptôme valide."); continue

        ok(f"Reconnus : {valid}\n")
        for mname, model in models.items():
            pred = le.classes_[model.predict(vec)[0]]
            proba_str = ""
            if hasattr(model, "predict_proba"):
                p = model.predict_proba(vec)[0].max()
                proba_str = f"  {DIM}(confiance : {p:.1%}){RST}"
            print(f"    {mname:<18} → {BOLD}{pred}{RST}{proba_str}")
        print()


# ══════════════════════════════════════════════════════════
#  POINT D'ENTRÉE
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":
    models, le, feature_cols = load_models()

    if "-i" in sys.argv or "--interactive" in sys.argv:
        run_interactive(models, le, feature_cols)
    else:
        run_simulation(models, le, feature_cols)

    banner("TERMINÉ", color=G)