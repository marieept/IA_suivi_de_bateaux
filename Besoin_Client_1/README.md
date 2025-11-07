# Projet Outils Numériques & Cycle

## Membres
Marie EPINAT - Lisa PASSIEUX - Asma RASSIL

## Répartition du travail
Marie EPINAT

## Besoin Client 1 : Prédiction de Cluster d'un Navire avec KMeans

### Contexte
Projet de 3e année ISEN Ouest (Big Data, IA, Web)

**Date:** Juin 2025

---

## Objectifs

Ce script permet de prédire à quel **cluster** un navire appartient, à partir de ses caractéristiques :
- Vitesse (SOG),
- Cap réel (COG),
- Orientation (Heading)

Le modèle utilisé est **KMeans**, entraîné sur des données AIS nettoyées et normalisées.

---

## Exécution

### Prérequis
- Bibliothèques Python : pickle, numpy, pandas, scikit-learn
- Les fichiers suivants doivent être présents :
    * scaler_kmeans.pkl (le scaler pour normaliser les données)
    * kmeans_k6.pkl (le modèle KMeans entraîné avec 6 clusters)

### Etapes
1. **Se placer dans le dossier** :
    projetIA_groupe5/Besoin_Client_1

2. **Lancer le script Python** :
    ```python script.py```

2. **Saisir dans la console** :
    - SOG (Vitesse)
    - COG (Cap)
    - Heading (Orientation)

3. **Résultats** :
    Le script affiche le numéro du cluster auquel appartient le navire.

---

Exemple d'exécution :

- Entrer la vitesse (SOG) du navire : 13.4
- Entrer le cap réel (COG) du navire : 227.4
- Entrer le heading (Heading) du navire : 227

Le navire appartient au cluster numéro : 3