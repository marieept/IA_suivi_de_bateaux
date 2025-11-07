
# Projet Outils Numériques & Cycle

## Membres
Marie EPINAT - Lisa PASSIEUX - Asma RASSIL

## Répartition du travail
Lisa PASSIEUX

## Besoin Client 2 : Prédiction du type de navire

### Contexte
Projet de 3e année ISEN Ouest (Big Data, IA, Web)

**Date:** Juin 2025

---

## Objectifs

Ce script permet de prédire automatiquement le **type d’un navire** à partir de ses caractéristiques (`Width`, `Heading`, `Length`, `Draft`), en s’appuyant sur un **modèle d’intelligence artificielle préalablement entraîné**.

---

## Bibliothèques utilisées
- `pandas`
- `scikit-learn`
- `joblib`

---

## Documents requis
- `scaler.pkl`
- `model.pkl`
- `script.py`

---

## Étapes à suivre

1. Lancer le script Python  
   → soit dans le terminal avec la commande :  
   ```bash
   python script.py
   ```
   → soit en appuyant sur le bouton "Run" (triangle ▷)

2. Saisir les caractéristiques du navire lorsqu’elles sont demandées dans le terminal :  
   **Exemple :**
   ```
   === Prédiction du type de navire ===
   Largeur du navire (Width) : 30
   Cap du navire (Heading) : 30
   Longueur du navire (Length) : 100
   Tirant d'eau du navire (Draft) : 30
   ```

3. Lire la prédiction affichée :  
   **Exemple :**
   ```
   Type de navire prédit : 70
   ```

4. Le modèle estime que cette prédiction est correcte avec **83 % de confiance**.

---
