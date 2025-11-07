#Importation des bibliothèques
import pandas as pd
from sklearn.preprocessing import StandardScaler #pour normaliser les données
import pickle
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import matplotlib.pyplot as plt

#______________________________________________________________________________
# 1. Préparation des données

#Charger le fichier 
df = pd.read_csv("export_IA.csv")

#Sélection des colonnes numériques
df_numeric = df.select_dtypes(include=np.number)

#Sélectionner les colonnes utiles au clustering
colonnes = ['SOG', 'COG', 'Heading']
df_clustering = df[colonnes]

# Échantillonnage aléatoire
df_clustering = df_clustering.sample(n=20000, random_state=0)

#Afficher les statistiques de base et la matrice de corrélation
descr = df_clustering.describe()
corr = df_clustering.corr()

print("Statistiques descriptives des variables :")
print(descr, '\n')

print("Matrice de corrélation")
print(corr, '\n')

#Normaliser les données pour que chaque variable ait la même échelle
scaler = StandardScaler()
X = scaler.fit_transform(df_clustering)

#On sauvegarde le scaler dans un fichier
with open("pkl/scaler_mbkmeans.pkl", "wb") as f:
    pickle.dump(scaler,f)

# Fonction pour calculer la moyenne des métriques sur plusieurs essais
def moyenne_metrics(X, k, essais=5):
    #Listes des scores de Silhouette, indice de Calinski-Harabasz et Davies-Bouldin
    silhouettes=[]
    calinski=[]
    davies=[]
    
    for seed in range(essais):
        mbkmeans = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=1024)#nouveau modèle à chaque fois
        labels = mbkmeans.fit_predict(X)
        
        #Calculer les trois métriques et les ajouter aux listes
        silhouettes.append(silhouette_score(X,labels))
        calinski.append(calinski_harabasz_score(X,labels))
        davies.append(davies_bouldin_score(X,labels))
        
    return np.mean(silhouettes), np.mean(calinski), np.mean(davies)

# Listes pour stocker les scores selon le nombre de clusters
sil_scores = []
calinski_scores = []
davies_scores = []

#Intervalle de k à tester
k_range = range(2, 11)

print("Calcul des scores moyens pour k de 2 à 10 :")
for k in k_range:
    sil, cal, dav = moyenne_metrics(X, k, essais=5)#calcul des métriques moyennes
    sil_scores.append(sil)
    calinski_scores.append(cal)
    davies_scores.append(dav)
    
    #On affiche les résultats pour chaque k
    print(f"k = {k} → Silhouette: {sil:.4f}, Calinski-Harabasz: {cal:.4f}, Davies-Bouldin: {dav:.4f}")

# Affichage des scores
plt.figure(figsize=(12, 6))

    #Courbe du Silhouette score
plt.subplot(1, 3, 1)
plt.plot(k_range, sil_scores, marker='o', color='b')
plt.title("Silhouette Score (plus haut mieux)")
plt.xlabel("Nombre de clusters")
plt.ylabel("Score")
plt.grid(True)

    #Courbe de l'indice de Calinski-Harabasz
plt.subplot(1, 3, 2)
plt.plot(k_range, calinski_scores, marker='o', color='g')
plt.title("Calinski-Harabasz Index (plus haut mieux)")
plt.xlabel("Nombre de clusters")
plt.grid(True)

    #Courbe de l'indice de Davies-Bouldin
plt.subplot(1, 3, 3)
plt.plot(k_range, davies_scores, marker='o', color='r')
plt.title("Davies-Bouldin Index (plus bas mieux)")
plt.xlabel("Nombre de clusters")
plt.grid(True)

    #Affichage des 3 graphiques
plt.tight_layout()
plt.show()
