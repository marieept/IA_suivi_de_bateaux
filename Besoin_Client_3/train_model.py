# train_model.py

import pandas as pd
import os
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import numpy as np

# Création du dossier de sortie si besoin
os.makedirs("models", exist_ok=True)

def entrainer_et_sauvegarder(X, y, nom_base):
    """
    Entraîne deux modèles (RL + RF) et sauvegarde les fichiers .pkl
    """
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Régression Linéaire
    rl_model = MultiOutputRegressor(LinearRegression())
    rl_model.fit(X_train, y_train)
    y_pred_rl = rl_model.predict(X_test)
    r2_rl = r2_score(y_test, y_pred_rl)
    rmse_rl = np.sqrt(mean_squared_error(y_test, y_pred_rl))
    print(f"[RL - {nom_base}] R2: {r2_rl:.4f} | RMSE: {rmse_rl:.6f}")
    joblib.dump(rl_model, f"models/rl_{nom_base}.pkl")

    # Random Forest
    rf_model = MultiOutputRegressor(RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
    rf_model.fit(X_train, y_train)
    y_pred_rf = rf_model.predict(X_test)
    r2_rf = r2_score(y_test, y_pred_rf)
    rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
    print(f"[RF - {nom_base}] R2: {r2_rf:.4f} | RMSE: {rmse_rf:.6f}")
    joblib.dump(rf_model, f"models/ranfor_{nom_base}.pkl")

if __name__ == "__main__":
    horizons = [5, 10, 15, 60]
    for h in horizons:
        fichier = f"donnees_tplus{h}.csv"
        if not os.path.exists(fichier):
            print(f"Fichier {fichier} introuvable. Lance d'abord preprocessing.py")
            continue

        df = pd.read_csv(fichier)
        X = df[["LAT", "LON", "SOG", "COG", "Heading", "Draft"]]
        y = df[[f"LAT_t+{h}", f"LON_t+{h}"]]
        entrainer_et_sauvegarder(X, y, f"{h}min")

    print("\nTous les modèles ont été entraînés et sauvegardés dans le dossier 'models'.")
