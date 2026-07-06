import requests
import streamlit as st


API_URL = st.sidebar.text_input("API URL", "http://localhost:8000")

st.set_page_config(page_title="Real Estate Price Predictor", page_icon="🏠", layout="wide")
st.title("Real Estate Price Prediction System")

with st.form("prediction-form"):
    left, right = st.columns(2)
    with left:
        area = st.number_input("Area (sq ft)", min_value=100.0, max_value=20000.0, value=1200.0)
        bedrooms = st.slider("Bedrooms", 1, 10, 3)
        bathrooms = st.slider("Bathrooms", 1, 10, 2)
        age = st.slider("Property age", 0, 100, 5)
    with right:
        location = st.selectbox("Location", ["Bangalore", "Mumbai", "Delhi", "Hyderabad", "Pune", "Chennai"])
        property_type = st.selectbox("Property type", ["Apartment", "Villa", "Independent House", "Studio"])
        floor = st.slider("Floor", 0, 80, 4)
        facing = st.selectbox("Facing", ["East", "West", "North", "South", "North-East", "South-West"])
        amenities_score = st.slider("Amenities score", 0.0, 10.0, 6.0, 0.5)

    submitted = st.form_submit_button("Predict Price")

if submitted:
    payload = {
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "age": age,
        "location": location,
        "property_type": property_type,
        "floor": floor,
        "facing": facing,
        "amenities_score": amenities_score,
    }
    try:
        response = requests.post(f"{API_URL}/api/v1/predict", json=payload, timeout=10)
        response.raise_for_status()
        result = response.json()
        st.metric("Predicted price", f"₹{result['predicted_price']:,.0f}")
        interval = result["confidence_interval"]
        st.write(f"Confidence interval: ₹{interval['lower_bound']:,.0f} - ₹{interval['upper_bound']:,.0f}")
        st.json(result)
    except requests.RequestException as exc:
        st.error(f"Prediction failed: {exc}")

st.divider()
st.subheader("System Health")
try:
    health = requests.get(f"{API_URL}/api/v1/health", timeout=5).json()
    st.json(health)
except requests.RequestException:
    st.warning("API is not reachable. Start FastAPI before using the dashboard.")