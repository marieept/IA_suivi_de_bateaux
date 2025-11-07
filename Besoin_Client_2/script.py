import pandas as pd
import joblib

# Charger le scaler et le modèle préalablement enregistrés
scaler = joblib.load("scaler.pkl")
model = joblib.load("model.pkl")

print("=== Prédiction du type de navire ===")

# Demander à l'utilisateur de rentrer les 4 caractéristiques
try:
    width = float(input("Largeur du navire (Width) : "))
    heading = float(input("Cap du navire (Heading) : "))
    length = float(input("Longueur du navire (Length) : "))
    draft = float(input("Tirant d'eau du navire (Draft) : "))
except ValueError:
    print("Erreur : Veuillez entrer des valeurs numériques valides.")
    exit()

# Créer un DataFrame avec les valeurs saisies
data_input = pd.DataFrame([{
    'Width': width,
    'Heading': heading,
    'Length': length,
    'Draft': draft
}])

# Appliquer la même normalisation qu’à l’entraînement
data_scaled = scaler.transform(data_input)

# Prédiction
prediction = model.predict(data_scaled)

print(f"\n Type de navire prédit : {int(prediction[0])}")
