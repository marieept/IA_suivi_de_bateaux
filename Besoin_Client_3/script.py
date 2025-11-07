import joblib #charger les modèles sauvegardées au format pickle
import numpy as np
import os #gérer les chemins de fichiers
from sklearn.preprocessing import StandardScaler
import argparse #gérer les arguments passés en ligne de commande
import pandas as pd

def prepare_features(sog, cog, heading, minutes):
    """
Prépare les variables d'entrées à partir des paramètres du navire.

Retourne un tableau numpy de forme (1,6) prêt à être utilisé par le modèle
    """
    cog_rad = np.deg2rad(cog) #convertit en radian
    heading_rad = np.deg2rad(heading)
    
    #créer un tableau numpy avec les caractéristiques pour le modèle
    features = np.array([[
        sog,
        np.sin(cog_rad),
        np.cos(cog_rad),
        np.sin(heading_rad),
        np.cos(heading_rad),
        minutes]])
    
    return features

def load_model(minutes, modele_type):
    """
Charge un modèle sauvegardé dans le dossier model en fonction des minutes
et du type de modèle choisi.

Erreur si le fichier n'existe pas.
    """
    
    #formater le nom du fichier modèle selon le type et la durée
    model_name = f"{modele_type}_{minutes}min.pkl"
    
    #construire le chemin vers le fichier modèle dans le doosier models
    path = os.path.join("models", model_name)
    
    #vérifier si le fichier existe
    if not os.path.exists(path):
        raise FileNotFoundError(f"Modèle non trouvé : {path}")
    
    model = joblib.load(path) #charge le modèle avec joblib
    
    return model #retourne le modèle chargé

def predict_position(model, features, lat0, lon0, scale=False):
    """
Prédit la position future du navire à partir des varaibles d'entrées
et de la position actuelle

Retourne la latitude et la longitude
    """
    if scale:
        scaler = StandardScaler() 
        features = scaler.fit_transform(features) #normalise les données
        
    features_df = pd.DataFrame(features, columns=model.feature_names_in_) #dataframe attendu par sklearn
    delta = model.predict(features_df) #prédiction du déplacement (delta lat, delta lon)
    
    lat_pred = lat0 + delta[0, 0] #calcul de la latitude future
    lon_pred = lon0 + delta[0, 1] #calcule de la longitude future
    
    return lat_pred, lon_pred

def main():
    parser = argparse.ArgumentParser(description="Prédiction de position d’un navire")
    parser.add_argument("--sog", type=float, required=True, help="Vitesse sur le fond")
    parser.add_argument("--cog", type=float, required=True, help="Cap sur le fond")
    parser.add_argument("--heading", type=float, required=True, help="Heading vrai")
    parser.add_argument("--latitude", type=float, required=True, help="Latitude actuelle")
    parser.add_argument("--longitude", type=float, required=True, help="Longitude actuelle")
    parser.add_argument("--minutes", type=int, choices=[5, 10, 15, 60], default=15, help="Horizon de prédiction (minutes)")
    parser.add_argument("--modele", choices=["rl", "ranfor"], default="ranfor", help="Modèle à utiliser")
    args = parser.parse_args()

    print(f"\n Paramètres saisis : t+{args.minutes} min, modèle : {args.modele}")

    #préparation des variables d'entrées pour le modèle
    features = prepare_features(args.sog, args.cog, args.heading, args.minutes)
    
    #chargement du modèle correspondant aux minutes et au type choisi
    model = load_model(args.minutes, args.modele)

    #prédiction de la position future, avec mise à l'échelle si nécessaire
    lat_pred, lon_pred = predict_position(model, features, args.latitude, args.longitude, scale=(args.modele == "rl"))

    #affichage des résultats
    print("\n Position prédite :")
    print(f"Latitude  : {lat_pred:.6f}")
    print(f"Longitude : {lon_pred:.6f}")

#point d'entrée du script
if __name__ == "__main__":
    main()