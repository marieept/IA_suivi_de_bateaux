# -*- coding: utf-8 -*-
"""
Created on Fri Jun 20 10:40:44 2025

@author: asma
"""

# preprocessing.py

import pandas as pd
from datetime import timedelta

def charger_et_nettoyer_donnees(fichier_csv):
    """
    Charge les données AIS à partir d'un fichier CSV et effectue un nettoyage de base.
    """
    df = pd.read_csv(fichier_csv)
    df = df.dropna(subset=["MMSI"])
    df = df[df["SOG"] > 0]
    df = df[df["Heading"].between(0, 360)]
    df = df[df["Draft"] > 0]
    df["BaseDateTime"] = pd.to_datetime(df["BaseDateTime"])
    df = df.sort_values(by=["MMSI", "BaseDateTime"])
    return df

def construire_donnees_tplus(df, delta_minutes=5, tolerance_secondes=60):
    """
    Construit un DataFrame contenant les paires (t, t+delta_minutes) par navire (MMSI).
    """
    resultats = []
    for mmsi, groupe in df.groupby("MMSI"):
        groupe = groupe.reset_index(drop=True)
        for i in range(len(groupe)):
            t = groupe.loc[i, "BaseDateTime"]
            cible = t + timedelta(minutes=delta_minutes)
            candidats = groupe[groupe["BaseDateTime"] >= cible]
            if not candidats.empty:
                j = (candidats["BaseDateTime"] - cible).abs().idxmin()
                ecart = abs((candidats.loc[j, "BaseDateTime"] - cible).total_seconds())
                if ecart <= tolerance_secondes:
                    resultats.append({
                        "LAT": groupe.loc[i, "LAT"],
                        "LON": groupe.loc[i, "LON"],
                        "SOG": groupe.loc[i, "SOG"],
                        "COG": groupe.loc[i, "COG"],
                        "Heading": groupe.loc[i, "Heading"],
                        "Draft": groupe.loc[i, "Draft"],
                        "MMSI": groupe.loc[i, "MMSI"],
                        f"LAT_t+{delta_minutes}": candidats.loc[j, "LAT"],
                        f"LON_t+{delta_minutes}": candidats.loc[j, "LON"]
                    })
    return pd.DataFrame(resultats)

if __name__ == "__main__":
    # Exemple d'utilisation :
    df_nettoye = charger_et_nettoyer_donnees("export_IA.csv")
    df_tplus5 = construire_donnees_tplus(df_nettoye, delta_minutes=5)
    df_tplus5.to_csv("donnees_tplus5.csv", index=False)

    df_tplus10 = construire_donnees_tplus(df_nettoye, delta_minutes=10)
    df_tplus10.to_csv("donnees_tplus10.csv", index=False)

    df_tplus15 = construire_donnees_tplus(df_nettoye, delta_minutes=15)
    df_tplus15.to_csv("donnees_tplus15.csv", index=False)

    print("Fichiers de données enregistrés : donnees_tplus5.csv, donnees_tplus10.csv, donnees_tplus15.csv")
