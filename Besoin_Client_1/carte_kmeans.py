#Importation des bibliothèques
import pandas as pd
import numpy as np
import pickle
from sklearn.cluster import KMeans
import plotly.express as px #visualisation interactive sur une carte

#______________________________________________________________________________

# Chargement du fichier
df = pd.read_csv("export_IA.csv")

# Colonnes sélectionnées pour le clustering
colonnes = ['SOG', 'COG', 'Heading']
df_clustering = df[colonnes]

# Chargement du scaler existant
with open("pkl/scaler_kmeans.pkl", "rb") as f:
    scaler = pickle.load(f)

# Normalisation des données
X = scaler.transform(df_clustering)

#Entrainement du modèle KMeans avec k=6
kmeans = KMeans(n_clusters=6, random_state=0)
labels= kmeans.fit_predict(X)

#Sauvegarder le modèle KMeans entraîné
with open("pkl/kmeans_k6.pkl","wb") as f:
    pickle.dump(kmeans, f)

#On initialise la colonne cluster avec -1 par défaut
df['cluster']=-1

#On ajoute les clusters de chaque ligne
df.loc[df_clustering.index, 'cluster']=labels

#On exporte le dataframe en csv
df.to_csv("csv/data_clusters.csv", index=False)

#On convertit le cluster en entier
df["cluster"]= df["cluster"].astype(int)

#Calcul des moyennes par cluster
moyennes = df.groupby("cluster")[["SOG","COG","Heading"]].mean()

print(moyennes)

#Dictionnaire des interprétations des clusters
cluster_inter = {
    0: "Très lent et cap Nord-Ouest",
    1: "Très lent et cap Est",
    2: "Rapide et cap Est",
    3: "Rapide et cap Ouest",
    4: "Lent et cap Est",
    5: "Très lent et cap Ouest"
}

#On ajoute la colonne à partir du dictionnaire
df["légende"]=df["cluster"].map(cluster_inter)

#On convertit la colonne de temps et on trie
df["BaseDateTime"]=pd.to_datetime(df["BaseDateTime"])
df = df.sort_values(by=["MMSI", "BaseDateTime"])

#On affiche le nombre d'éléments dans chaque cluster
print(df['cluster'].value_counts())

#Affichage de la carte interactive
fig = px.scatter_map(
    df,
    lat="LAT",
    lon="LON",
    color="légende", #couleur selon le cluster avec légende
    zoom=3,
    hover_name="VesselName",
    title="Clustering des bateaux avec Kmeans (k=6)"
)

fig.show()