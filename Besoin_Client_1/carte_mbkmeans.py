#Importation des bibliothèques
import pandas as pd
import numpy as np
import pickle
from sklearn.cluster import MiniBatchKMeans
import plotly.express as px

#______________________________________________________________________________

# Chargement du fichier
df = pd.read_csv("export_IA.csv")

# Colonnes sélectionnées pour le clustering
colonnes = ['SOG', 'COG', 'Heading']
df_clustering = df[colonnes]

# Chargement du scaler existant
with open("pkl/scaler_mbkmeans.pkl", "rb") as f:
    scaler = pickle.load(f)

# Normalisation des données
X = scaler.transform(df_clustering)

#Entrainement du modèle MiniBatchKMeans avec k=8
mbkmeans = MiniBatchKMeans(n_clusters=8, random_state=0)
labels= mbkmeans.fit_predict(X)

#Sauvegarder le modèle MiniBatchKMeans entraîné
with open("pkl/mbkmeans_k8.pkl","wb") as f:
    pickle.dump(mbkmeans, f)

#On initialise la colonne cluster avec -1 par défaut
df['cluster']=-1 

#On ajoute les clusters de chaque ligne
df.loc[df_clustering.index, 'cluster']=labels

#On exporte le dataframe en csv
df.to_csv("csv/data_clusters_mb.csv", index=False)

#On convertit le cluster en entier
df["cluster"]= df["cluster"].astype(int)

#Calcul des moyennes par cluster
moyennes = df.groupby("cluster")[["SOG","COG","Heading"]].mean()

print(moyennes)

#Dictionnaire des interprétations des clusters
cluster_inter = {
    0: "Lent et cap Sud",
    1: "Très lent et cap Est, dérive Ouest",
    2: "Rapide et cap Est",
    3: "Très lent et cap Sud-Est, dérive Nord-Ouest",
    4: "Lent et cap Est",
    5: "Rapide et cap Ouest",
    6: "Très lent et cap Ouest",
    7: "Lent et cap Nord-Est"
}

#On ajoute la colonne à partir du dictionnaire
df["légende"]=df["cluster"].map(cluster_inter)

#On convertit la colonne de temps et on trie
df["BaseDateTime"]=pd.to_datetime(df["BaseDateTime"])
df = df.sort_values(by=["MMSI", "BaseDateTime"])

#Affichage de la carte
fig = px.scatter_map(
    df,
    lat="LAT",
    lon="LON",
    color="légende", #couleur selon le cluster avec légende
    zoom=3,
    hover_name="VesselName",
    title="Clustering des bateaux avec MiniBatchKmeans (k=8)"
)

fig.show()
