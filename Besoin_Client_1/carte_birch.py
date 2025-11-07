#Importation des bibliothèques
import pandas as pd
import numpy as np
import pickle
from sklearn.cluster import Birch
import plotly.express as px
#______________________________________________________________________________

# Chargement du fichier
df = pd.read_csv("export_IA.csv")

# Colonnes sélectionnées pour le clustering
colonnes = ['SOG', 'COG', 'Heading']
df_clustering = df[colonnes]

# Chargement du scaler existant
with open("pkl/scaler_birch.pkl", "rb") as f:
    scaler = pickle.load(f)

# Normalisation des données
X = scaler.transform(df_clustering)

#Entrainement du modèle Birch avec k=8
birch = Birch(n_clusters=8)
labels= birch.fit_predict(X)

#Sauvegarder le modèle Birch entraîné
with open("pkl/birch_k8.pkl","wb") as f:
    pickle.dump(birch, f)

#On initialise la colonne cluster avec -1 par défaut
df['cluster']=-1

#On ajoute les clusters de chaque ligne
df.loc[df_clustering.index, 'cluster']=labels

#On exporte le dataframe en csv
df.to_csv("csv/data_clusters_birch.csv", index=False)

#On convertit le cluster en entier
df["cluster"]= df["cluster"].astype(int)

#Calcul des moyennes par cluster
moyennes = df.groupby("cluster")[["SOG","COG","Heading"]].mean()

print(moyennes)

#Dictionnaire des interprétations des clusters
cluster_inter = {
    0: "Rapide et cap Ouest",
    1: "Lent et cap Est",
    2: "Très lent et cap Ouest",
    3: "Lent et cap Nord-Est",
    4: "Rapide et cap Sud-Est",
    5: "Lent et cap Ouest",
    6: "Rapide et cap Nord-Ouest",
    7: "Très rapide et cap Est"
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
    color="légende",
    zoom=3,
    hover_name="VesselName",
    title="Clustering des bateaux avec Birch (k=8)"
)

fig.show()

