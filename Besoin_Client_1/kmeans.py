#Importation des bibliothèques
import pandas as pd #pour la manipumation des données
from sklearn.preprocessing import StandardScaler #pour normaliser les données
import pickle #pour sauvegarder le scaler
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score #pour les métriques
import matplotlib.pyplot as plt
import seaborn as sns

#______________________________________________________________________________
# 1. Préparation des données

#Charger le fichier 
df = pd.read_csv("export_IA.csv")

#Sélectionner les colonnes numériques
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
with open("pkl/scaler_kmeans.pkl", "wb") as f:
    pickle.dump(scaler,f)

# Fonction pour calculer la moyenne des métriques sur plusieurs essais
def moyenne_metrics(X, k, essais=5):
    #Listes des scores de Silhouette, indice de Calinski-Harabasz et Davies-Bouldin
    silhouettes=[]
    calinski=[]
    davies=[]
    
    for seed in range(essais):
        kmeans = KMeans(n_clusters=k, random_state=seed) #nouveau modèle à chaque fois
        labels = kmeans.fit_predict(X) #clustering
        
        #Calculer les trois métriques et les ajouter aux listes
        silhouettes.append(silhouette_score(X,labels))
        calinski.append(calinski_harabasz_score(X,labels))
        davies.append(davies_bouldin_score(X,labels))
        
    return np.mean(silhouettes), np.mean(calinski), np.mean(davies)

# Listes pour stocker les scores selon le nombre de clusters
sil_scores = []
calinski_scores = []
davies_scores = []
inertie=[] #somme des distances intra-clusters

#Intervalle de k à tester
k_range = range(2, 11)

print("Calcul des scores moyens pour k de 2 à 10 :")
for k in k_range:
    sil, cal, dav = moyenne_metrics(X, k, essais=5) #calcul des métriques moyennes
    sil_scores.append(sil)
    calinski_scores.append(cal)
    davies_scores.append(dav)
    
    #Méthode du coude
    kmeans = KMeans(n_clusters=k, random_state=0).fit(X)
    inertie.append(kmeans.inertia_)
    
    #On affiche les résultats pour chaque k
    print(f"k = {k} → Silhouette: {sil:.4f}, Calinski-Harabasz: {cal:.4f}, Davies-Bouldin: {dav:.4f}, Inertie: {kmeans.inertia_:.2f}")

# Création du box plot pour les variables SOG, COG et Heading
plt.figure(figsize=(10, 6))
sns.boxplot(data=df_clustering, orient="h", palette="Set2")
plt.title("Boxplot des variables SOG, COG et Heading")
plt.xlabel("Valeurs normalisées")
plt.tight_layout()
plt.show()

# Affichage des scores
plt.figure(figsize=(16, 4))

    #Courbe du Silhouette score
plt.subplot(1, 4, 1)
plt.plot(k_range, sil_scores, marker='o', color='b')
plt.title("Silhouette Score (plus haut mieux)")
plt.xlabel("Nombre de clusters")
plt.ylabel("Score")
plt.grid(True)

    #Courbe de l'indice de Calinski-Harabasz
plt.subplot(1, 4, 2)
plt.plot(k_range, calinski_scores, marker='o', color='g')
plt.title("Calinski-Harabasz Index (plus haut mieux)")
plt.xlabel("Nombre de clusters")
plt.grid(True)

    #Courbe de l'indice de Davies-Bouldin
plt.subplot(1, 4, 3)
plt.plot(k_range, davies_scores, marker='o', color='r')
plt.title("Davies-Bouldin Index (plus bas mieux)")
plt.xlabel("Nombre de clusters")
plt.grid(True)

    #Courbe de la méthode du coude
plt.subplot(1, 4, 4)
plt.plot(k_range, inertie, marker='o', color='purple')
plt.title("Méthode du coude")
plt.xlabel("Nombre de clusters")
plt.ylabel("Inertie")
plt.grid(True)

    #Affichage des 4 graphiques
plt.tight_layout()
plt.show()