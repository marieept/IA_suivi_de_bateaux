#Importation des bibliothèques
import pickle
import numpy as np
import pandas as pd
#______________________________________________________________________________

#Chargement des modèles sauvegardés
with open("pkl/scaler_kmeans.pkl","rb") as f:
    scaler = pickle.load(f) #scaler pour normaliser les données
    
with open("pkl/kmeans_k6.pkl","rb") as f:
    kmeans= pickle.load(f) #modèle kmeans entrainé avec 6 clusters
    
# Saisie des spécificités du navire
sog = float(input("Entrer la vitesse (SOG) du navire : "))
cog = float(input("Entrer le cap réel (COG) du navire : "))
heading = float(input("Entrer le heading (Heading) du navire : "))
    
# Créer un DataFrame avec les données saisies
navire_df = pd.DataFrame([[sog, cog, heading]], columns=['SOG', 'COG', 'Heading'])

# Application de la normalisation sur les données du navire
navire_scaled = scaler.transform(navire_df)
# Prédiction du cluster d'appartenance avec le modèle KMeans
cluster = kmeans.predict(navire_scaled)[0] #retourne un tableau donc on récupère la valeur du tableau

# Afficher le numéro du cluster auquel appartient le navire
print(f"Le navire appartient au cluster numéro : {cluster}")