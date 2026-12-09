
import pandas as pd
import joblib
from pathlib import Path
from sklearn.linear_model import LinearRegression

# Locate project folders
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "historical_prices.csv"
MODEL_FILE = BASE_DIR / "ml_model" / "crop_models.pkl"

# Load historical data
data = pd.read_csv(DATA_FILE)
data["date"] = pd.to_datetime(data["date"])

# Store one model for each crop
crop_models = {}

for crop in data["crop"].unique():

    crop_data = data[
        (data["crop"].str.lower() == crop.lower()) &
        (data["market"] == "Indore Mandi")
    ].copy()

    crop_data = crop_data.sort_values("date")

    if len(crop_data) < 2:
        print("Not enough data for:", crop)
        continue

    # Convert dates into numbers
    start_date = crop_data["date"].min()

    crop_data["days"] = (
        crop_data["date"] - start_date
    ).dt.days

    X = crop_data[["days"]]
    y = crop_data["price"]

    # Train model
    model = LinearRegression()
    model.fit(X, y)

    # Save model and date information
    crop_models[crop.lower()] = {
        "model": model,
        "start_date": start_date,
        "last_date": crop_data["date"].max()
    }

    print(crop, "model trained successfully!")

# Save all crop models together
joblib.dump(crop_models, MODEL_FILE)

print("\nALL CROP MODELS TRAINED!")
print("Total models:", len(crop_models))
print("Saved at:", MODEL_FILE)
