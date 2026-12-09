
from flask import Flask, render_template, request
import pandas as pd
import joblib
from pathlib import Path
import requests

MANDI_API_URL = "https://api.dharun.dev/v1/mandi"


def get_live_mandi_prices(crop, state="Madhya Pradesh"):
    try:
        crop_mapping = {
            "Soybean": "Soyabean",
            "Wheat": "Wheat",
            "Rice": "Rice",
            "Tomato": "Tomato",
            "Onion": "Onion",
            "Potato": "Potato"
        }

        api_crop = crop_mapping.get(crop, crop)

        params = {
            "commodity": api_crop,
            "state": state,
            "limit": 50
        }

        response = requests.get(
            MANDI_API_URL,
            params=params,
            timeout=10
        )

        response.raise_for_status()

        data = response.json().get("data", [])

        return data if data else None

    except (requests.RequestException, ValueError):
        return None


app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "data" / "mandi_prices.csv"
MODEL_FILE = BASE_DIR / "ml_model" / "crop_models.pkl"

WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


def get_weather():
    try:
        params = {
            "latitude": 23.2599,
            "longitude": 77.4126,
            "current": [
                "temperature_2m",
                "relative_humidity_2m",
                "precipitation",
                "wind_speed_10m"
            ],
            "timezone": "Asia/Kolkata"
        }

        response = requests.get(
            WEATHER_URL,
            params=params,
            timeout=10
        )

        response.raise_for_status()
        data = response.json()
        current = data["current"]

        return {
            "temperature": current["temperature_2m"],
            "humidity": current["relative_humidity_2m"],
            "rainfall": current["precipitation"],
            "wind_speed": current["wind_speed_10m"]
        }

    except (requests.RequestException, KeyError, TypeError, ValueError):
        return None



# PAGE 1: FARMER INPUT PAGE
HISTORY_FILE = BASE_DIR / "data" / "historical_prices.csv"


@app.route("/")
def dashboard():
    df = pd.read_csv(DATA_FILE)
    history_df = pd.read_csv(HISTORY_FILE)

    total_crops = history_df["crop"].nunique()
    total_markets = df["market"].nunique()
    weather = get_weather()
    crop_data = history_df.copy()
    crop_data["date"] = pd.to_datetime(crop_data["date"])

    crop_data = crop_data.sort_values("date")

    chart_labels = sorted(
        crop_data["date"].dt.strftime("%d %b %Y").unique(),
        key=lambda date: pd.to_datetime(date, format="%d %b %Y")
    )

    chart_crops = {}

    for crop_name in crop_data["crop"].unique():
        selected = crop_data[crop_data["crop"] == crop_name]

        chart_crops[crop_name] = [
          float(selected[selected["date"].dt.strftime("%d %b %Y") == date]["price"].iloc[0])
            if not selected[selected["date"].dt.strftime("%d %b %Y") == date].empty
            else None
            for date in chart_labels
        ]

    return render_template(
        "dashboard.html",
        total_crops=total_crops,
        total_markets=total_markets,
        chart_labels=chart_labels,
        chart_crops=chart_crops, 
        weather=weather
    )
@app.route("/input")
def home():
    return render_template("index.html")


# PAGE 2: RESULTS PAGE
@app.route("/results", methods=["POST"])
def results():

    crop = request.form.get("crop")
    quantity = float(request.form.get("quantity"))
    location = request.form.get("location")

    # Fetch latest available mandi prices
    live_prices = get_live_mandi_prices(crop)
    price_source = "live" if live_prices else "demo"
    result = None
    markets = []
    predictions = []

    
    # MARKET COMPARISON
    df = pd.read_csv(DATA_FILE)

    if live_prices:
        # Use latest available real mandi prices
        crop_data = pd.DataFrame(live_prices)

        crop_data["price_per_quintal"] = crop_data["modal_price"]

        # Use saved transport costs where market names match
        transport_data = df[
            df["crop"].str.lower() == crop.lower()
        ][["market", "transport_cost_per_quintal"]]

        crop_data = crop_data.merge(
            transport_data,
            on="market",
            how="left"
        )

        crop_data["transport_cost_per_quintal"] = (
            crop_data["transport_cost_per_quintal"].fillna(0)
        )

    else:
        # Use CSV prices if live data is unavailable
        crop_data = df[
            df["crop"].str.lower() == crop.lower()
        ].copy()

    if not crop_data.empty:

        crop_data["gross_amount"] = (
            crop_data["price_per_quintal"] * quantity
        )

        crop_data["transport_amount"] = (
            crop_data["transport_cost_per_quintal"] * quantity
        )

        crop_data["net_amount"] = (
            crop_data["gross_amount"]
            - crop_data["transport_amount"]
        )

        crop_data = crop_data.sort_values(
            by="net_amount",
            ascending=False
        )

        markets = crop_data.to_dict(orient="records")

        result = {
            "crop": crop,
            "quantity": quantity,
            "location": location,
            "best_market": markets[0]["market"],
            "best_earning": markets[0]["net_amount"]
        }


    # AI PRICE PREDICTION
    if MODEL_FILE.exists():

        crop_models = joblib.load(MODEL_FILE)

        selected_crop = crop.lower()

        if selected_crop in crop_models:

            bundle = crop_models[selected_crop]

            model = bundle["model"]

            start_date = pd.to_datetime(
                bundle["start_date"]
            )

            last_date = pd.to_datetime(
                bundle["last_date"]
            )

            future_dates = pd.date_range(
                start=last_date + pd.Timedelta(days=1),
                periods=7
            )

            future_days = (
                future_dates - start_date
            ).days

            future_input = pd.DataFrame({
                "days": future_days
            })

            predicted_prices = model.predict(future_input)

            for date, price in zip(
                future_dates, predicted_prices
            ):

                predictions.append({
                    "date": date.strftime("%d %b %Y"),
                    "price": round(float(price), 2)
                })

    return render_template(
        "results.html",
        result=result,
        markets=markets,
        predictions=predictions, price_source=price_source,
    )


if __name__ == "__main__":
    app.run(debug=True)
