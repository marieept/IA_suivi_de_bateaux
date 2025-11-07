# predict_position.py

import argparse
import joblib
import numpy as np
import os
import sys
from sklearn.preprocessing import StandardScaler

def check_arguments():
    parser = argparse.ArgumentParser(description="Prédire la position d'un navire à partir d'un modèle entraîné.")
    parser.add_argument('--sog', type=float, required=True, help='Speed Over Ground')
    parser.add_argument('--cog', type=float, required=True, help='Course Over Ground')
    parser.add_argument('--heading', type=float, required=True, help='True Heading')
    parser.add_argument('--latitude', type=float, required=True, help='Latitude actuelle')
    parser.add_argument('--longitude', type=float, required=True, help='Longitude actuelle')
    parser.add_argument('--minutes', type=int, choices=[5, 10, 15, 60], default=15, help='Horizon de prédiction (minutes)')
    parser.add_argument('--modele', choices=['rl', 'ranfor'], default='ranfor', help='Type de modèle à utiliser')
    return parser.parse_args()

def prepare_features(sog, cog, heading, minutes):
    cog_sin = np.sin(np.deg2rad(cog))
    cog_cos = np.cos(np.deg2rad(cog))
    heading_sin = np.sin(np.deg2rad(heading))
    heading_cos = np.cos(np.deg2rad(heading))
    return np.array([[sog, cog_sin, cog_cos, heading_sin, heading_cos, minutes]])

def load_model(minutes, modele):
    nom_fichier = f"models/{modele}_{minutes}min.pkl"
    if not os.path.exists(nom_fichier):
        print(f"Erreur : Modèle {nom_fichier} introuvable.")
        sys.exit(1)
    return joblib.load(nom_fichier)

def main():
    args = check_arguments()

    model = load_model(args.minutes, args.modele)
    features = prepare_features(args.sog, args.cog, args.heading, args.minutes)

    if args.modele == "rl":
        scaler = StandardScaler()
        features = scaler.fit_transform(features)  # Attention : à ajuster si scaler est sauvegardé

    prediction = model.predict(features)

    delta_lat = prediction[0, 0]
    delta_lon = prediction[0, 1]
    lat_pred = args.latitude + delta_lat
    lon_pred = args.longitude + delta_lon

    print(f"\n--- Prédiction à t+{args.minutes} minutes ---")
    print(f"Déplacement prédit : \n  ΔLAT = {delta_lat:.6f} | ΔLON = {delta_lon:.6f}")
    print(f"Position prédite : \n  Latitude  = {lat_pred:.6f} \n  Longitude = {lon_pred:.6f}")

if __name__ == "__main__":
    main()
