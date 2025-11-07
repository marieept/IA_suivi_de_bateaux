# Projet Outils Numériques & Cycle

## Membres
Marie EPINAT - Lisa PASSIEUX - Asma RASSIL

## Répartition du travail
Asma RASSIL

## Besoin Client 3 : Prédiction de Position d’un Navire

### Contexte  
Projet de 3e année ISEN Ouest (Big Data, IA, Web)  

**Date :** Juin 2025

---

## Objectifs

Ce script permet de prédire la **position future (latitude, longitude)** d’un navire après un certain délai, à partir de ses données de navigation actuelles :

- Vitesse sur le fond (SOG),
- Cap sur le fond (COG),
- Heading vrai,
- Position actuelle (latitude, longitude),
- Horizon de temps (en minutes),
- Modèle de prédiction utilisé (`ranfor` = RandomForest, `rl` = modèle RL).

Le modèle prédit le déplacement (delta latitude et delta longitude) par rapport à la position actuelle.

---

## Exécution

### Prérequis
- Bibliothèques Python :  
  `joblib`, `numpy`, `pandas`, `scikit-learn`  
- Modèles sauvegardés dans le dossier `models/` sous forme de fichiers pickle, nommés selon la convention :  
  `<modele>_<minutes>min.pkl`  
  Par exemple : `ranfor_15min.pkl`

---

### Utilisation

1. Se placer dans le dossier du projet :  
   `projetIA_groupe5/Besoin_Client_3`

2. Lancer la prédiction en ligne de commande :  

```bash
python main.py --sog <vitesse> --cog <cap> --heading <heading> --latitude <lat> --longitude <lon> [--minutes <5|10|15|60>] [--modele <rl|ranfor>]
