# AnshulAgarwal_25SCS1003003048_IILMGN
import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np
import io

# --- 1. Provided Data as a String ---
data = """Community_ID,Region,Dominant_Ecosystem,Plant_Species_Documented,Elder_Healers_Count,Youth_Training_Programs,Migration_Rate,Deforestation_Rate,Climate_Change_Index,Language_Shift_Index,Knowledge_Retention_Score,Knowledge_Loss_Risk
C1,Himalayan Foothills,Montane Forest,120,15,3,8,5,7,6,78,Medium
C2,Central India Plateau,Dry Deciduous Forest,95,9,1,15,9,8,8,52,High
C3,Western Ghats,Tropical Evergreen,180,22,4,5,4,6,4,84,Low
C4,Indo-Gangetic Plains,Riverine Agroforest,70,6,0,20,7,7,9,40,High
C5,Northeast Hills,Subtropical Forest,160,18,3,7,6,7,5,76,Medium
C6,Thar Desert,Desert Scrub,55,5,0,18,8,9,8,38,High
C7,Coastal Andhra,Coastal Mangrove,90,8,2,10,6,8,7,60,Medium
C8,Central Bihar,Alluvial Agroecosystem,65,4,1,12,5,7,7,55,Medium
C9,Nilgiris,Shola-Grassland Mosaic,140,16,4,4,3,5,3,88,Low
C10,Western Rajasthan,Arid Grassland,45,3,0,22,9,9,9,32,High
C11,Odisha Highlands,Moist Deciduous Forest,110,11,2,9,6,7,6,68,Medium
C12,Eastern Himalaya,Cloud Forest,190,24,5,3,2,5,2,92,Low
C13,Sundarbans,Deltaic Mangrove,85,7,1,13,7,8,8,50,High
C14,Deccan Plateau,Dry Agroecosystem,75,5,1,11,6,7,7,58,Medium
C15,Western Coast,Tropical Semi-Evergreen,130,13,3,6,4,6,5,80,Low
"""

# Load the data into a DataFrame
df = pd.read_csv(io.StringIO(data))

# --- 2. Model Training ---
# Define the features (X) and the target (y).
# We are predicting Knowledge_Retention_Score using a few key factors.
features = [
    'Elder_Healers_Count',
    'Youth_Training_Programs',
    'Migration_Rate',
    'Language_Shift_Index'
]

X = df[features]
y = df['Knowledge_Retention_Score']

# Train the Linear Regression model
model = LinearRegression()
model.fit(X, y)

print("--- Model Training Complete ---")
print(f"Model R-squared: {model.score(X, y):.2f} (Trained on the provided 15 communities)")
print("-" * 35)

# --- 3. Prediction Function ---

def predict_score_for_year():
    """
    Takes a year as input, and uses the model to predict the Knowledge Retention Score.
    
    NOTE: Since the 'year' is not in the training data, we are using the 'Year' as a proxy
    for the 'Language_Shift_Index' (with a simple modification) to demonstrate the I/O.
    The other features are held constant at their average values for a hypothetical 'baseline' community.
    """
    try:
        # Get the user input for the year
        user_year = input("Enter the year you want a prediction for (e.g., 2028): ")
        year = int(user_year)

        # ----------------------------------------------------------------------
        # Create a single prediction sample based on the user's input.
        # For demonstration, we'll assume a "baseline" community with average characteristics,
        # but the Language_Shift_Index is inversely scaled by the difference from a 'baseline year' (e.g., 2025).
        # This is a conceptual example to connect the 'year' input to a model feature.
        # ----------------------------------------------------------------------
        baseline_year = 2025
        
        # Calculate the feature values for the prediction:
        # 1. Use the mean for the static, baseline factors
        elder_healers = df['Elder_Healers_Count'].mean()
        youth_programs = df['Youth_Training_Programs'].mean()
        migration_rate = df['Migration_Rate'].mean()
        
        # 2. Adjust a feature based on the year input
        # Hypothetical: Higher future year means greater language shift (higher index)
        # We cap the language shift index at a maximum of 9 (as seen in the data)
        language_shift_index_proxy = min(9, df['Language_Shift_Index'].mean() + (year - baseline_year) / 2)
        
        # Prepare the input for the model (must be a 2D array or DataFrame)
        new_data = pd.DataFrame([[
            elder_healers,
            youth_programs,
            migration_rate,
            language_shift_index_proxy
        ]], columns=features)

        # Generate the prediction
        predicted_score = model.predict(new_data)[0]

        # Ensure the score is within a realistic range [0, 100]
        final_score = np.clip(predicted_score, 0, 100)
        
        # Determine the risk level based on the predicted score
        if final_score >= 75:
            risk = "Low"
        elif final_score >= 55:
            risk = "Medium"
        else:
            risk = "High"

        # Output the result
        print(f"\nPrediction for the year {year}:")
        print(f"=====================================")
        print(f"Predicted Knowledge Retention Score: {final_score:.2f}")
        print(f"Associated Knowledge Loss Risk: {risk}")
        print(f"-------------------------------------")
        print(f"(Based on a hypothetical community with baseline values, where the year {year} influences the Language Shift Index.)")

    except ValueError:
        print("\nInvalid input. Please enter a numerical year.")
    except Exception as e:
        print(f"\nAn error occurred: {e}")

# Run the function to prompt the user
if __name__ == "__main__":
    predict_score_for_year()
