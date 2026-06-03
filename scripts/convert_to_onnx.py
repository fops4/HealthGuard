"""
=============================================================
  ÉTAPE 1 — Conversion des modèles .pkl → .onnx
=============================================================
  Placer ce script dans le même dossier que models/
  puis exécuter : python convert_to_onnx.py

  Génère :
    models/xgboost.onnx
    models/mlp.onnx
=============================================================
"""

import os
import json
import numpy as np
import joblib
import onnxruntime as rt

# ── Chemins ────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR   = os.path.join(BASE_DIR, "models")
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 55)
print("  CONVERSION MODÈLES → ONNX")
print("=" * 55)

# ── Chargement métadonnées ─────────────────────────────────
with open(f"{OUTPUT_DIR}/metadata.json") as f:
    meta = json.load(f)
feature_cols = meta["feature_cols"]
n_features   = len(feature_cols)
n_classes    = len(meta["classes"])
print(f"\n  Features  : {n_features}")
print(f"  Classes   : {n_classes}")

# ══════════════════════════════════════════════════════════
#  1. XGBoost → ONNX
# ══════════════════════════════════════════════════════════
print("\n[1] XGBoost → ONNX")
try:
    xgb_model = joblib.load(f"{OUTPUT_DIR}/xgboost_backup.pkl")

    from onnxmltools import convert_xgboost
    from onnxmltools.convert.common.data_types import FloatTensorType

    initial_type = [("float_input", FloatTensorType([None, n_features]))]
    onnx_xgb = convert_xgboost(xgb_model, initial_types=initial_type)

    path_out = f"{OUTPUT_DIR}/xgboost.onnx"
    with open(path_out, "wb") as f:
        f.write(onnx_xgb.SerializeToString())

    size_kb = os.path.getsize(path_out) / 1024
    print(f"  ✔  Sauvegardé → {path_out}  ({size_kb:.0f} KB)")

    # Vérification rapide
    import onnxruntime as rt
    sess = rt.InferenceSession(path_out)
    dummy = np.zeros((1, n_features), dtype=np.float32)
    out   = sess.run(None, {"float_input": dummy})
    print(f"  ✔  Vérification OK — output shape: {np.array(out[1]).shape}")

except Exception as e:
    print(f"  ✘  Erreur : {e}")

# ══════════════════════════════════════════════════════════
#  2. MLP (calibré + scaler) → ONNX
# ══════════════════════════════════════════════════════════
print("\n[2] MLP + Scaler → ONNX")
try:
    from sklearn.pipeline import Pipeline
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    mlp_model = joblib.load(f"{OUTPUT_DIR}/mlp_models.pkl")
    scaler    = joblib.load(f"{OUTPUT_DIR}/mlp_scaler.pkl")

    # Construire un pipeline scaler → mlp pour conversion unifiée
    # Le CalibratedClassifierCV est supporté directement
    from sklearn.pipeline import Pipeline
    pipeline = Pipeline([
        ("scaler", scaler),
        ("mlp",    mlp_model),
    ])

    initial_type = [("float_input", FloatTensorType([None, n_features]))]
    onnx_mlp = convert_sklearn(
        pipeline,
        initial_types=initial_type,
        options={"zipmap": False}
    )

    path_out = f"{OUTPUT_DIR}/mlp.onnx"
    with open(path_out, "wb") as f:
        f.write(onnx_mlp.SerializeToString())

    size_kb = os.path.getsize(path_out) / 1024
    print(f"  ✔  Sauvegardé → {path_out}  ({size_kb:.0f} KB)")

    # Vérification rapide
    sess  = rt.InferenceSession(path_out)
    dummy = np.zeros((1, n_features), dtype=np.float32)
    out   = sess.run(None, {"float_input": dummy})
    print(f"  ✔  Vérification OK — output shape: {np.array(out[1]).shape}")

except Exception as e:
    print(f"  ✘  Erreur : {e}")

# ══════════════════════════════════════════════════════════
#  3. Exporter metadata.json enrichi pour le frontend
# ══════════════════════════════════════════════════════════
print("\n[3] Export metadata enrichi pour le frontend")
try:
    meta_frontend = {
        "feature_cols": feature_cols,
        "classes"     : meta["classes"],
        "n_features"  : n_features,
        "n_classes"   : n_classes,
        "models"      : ["xgboost", "mlp"],
    }
    path_out = f"{OUTPUT_DIR}/metadata_frontend.json"
    with open(path_out, "w") as f:
        json.dump(meta_frontend, f, indent=2)
    print(f"  ✔  Sauvegardé → {path_out}")
except Exception as e:
    print(f"  ✘  Erreur : {e}")

print("\n" + "=" * 55)
print("  CONVERSION TERMINÉE")
print("  Copier models/*.onnx et models/metadata_frontend.json")
print("  dans frontend/public/models/")
print("=" * 55)