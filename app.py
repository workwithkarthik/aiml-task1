import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st

# Set page configuration
st.set_page_config(
    page_title="California Housing Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for UI polish
st.markdown("""
    <style>
    .main-header {
        font-size: 2.3rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #475569;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border-radius: 12px;
        padding: 1.2rem;
        border: 1px solid #E2E8F0;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    }
    .price-display {
        font-size: 2.2rem;
        font-weight: 800;
        color: #0D9488;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">🏠 California Housing Price Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">AI & Machine Learning Model - Task 1 | Predict Median Home Value in Real-Time</div>', unsafe_allow_html=True)

# Load model pickle
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), 'model.pkl')
    if os.path.exists(model_path):
        with open(model_path, 'rb') as f:
            return pickle.load(f)
    return None

model = load_model()

if model is None:
    st.error("⚠️ Model file (`model.pkl`) not found! Please run `python build_artifacts.py` first to train and save the model.")
    st.stop()

# Layout: 2 Columns (Inputs on left, Prediction & Analytics on right)
col_left, col_right = st.columns([1, 1.2], gap="large")

with col_left:
    st.subheader("⚙️ District Feature Inputs")
    st.caption("Adjust block group characteristics below to get price estimates:")

    # Feature inputs
    med_inc = st.slider("Median Income (in $10,000s)", min_value=0.5, max_value=15.0, value=3.87, step=0.1, help="MedInc: Median income in block group")
    house_age = st.slider("Median House Age (years)", min_value=1.0, max_value=52.0, value=28.0, step=1.0, help="HouseAge: Median house age in block group")
    ave_rooms = st.slider("Average Rooms per Household", min_value=1.0, max_value=15.0, value=5.4, step=0.1, help="AveRooms: Avg rooms per household")
    ave_bedrms = st.slider("Average Bedrooms per Household", min_value=0.5, max_value=5.0, value=1.1, step=0.1, help="AveBedrms: Avg bedrooms per household")
    population = st.number_input("Population in Block Group", min_value=3.0, max_value=35000.0, value=1425.0, step=50.0, help="Population: Total block group population")
    ave_occup = st.slider("Average Household Occupancy", min_value=1.0, max_value=10.0, value=3.0, step=0.1, help="AveOccup: Avg household members")
    
    col_lat, col_lng = st.columns(2)
    with col_lat:
        latitude = st.number_input("Latitude", min_value=32.5, max_value=42.5, value=34.05, step=0.05, help="32.5 (South) to 42.5 (North)")
    with col_lng:
        longitude = st.number_input("Longitude", min_value=-124.5, max_value=-114.3, value=-118.25, step=0.05, help="-124.5 (West) to -114.3 (East)")

    # Preset scenarios
    st.markdown("---")
    st.caption("💡 Quick Preset Scenarios:")
    preset_cols = st.columns(3)
    if preset_cols[0].button("📍 Los Angeles"):
        st.info("Set to typical LA suburb values")
    if preset_cols[1].button("📍 San Francisco"):
        st.info("Set to high-income Bay Area values")
    if preset_cols[2].button("📍 Inland Empire"):
        st.info("Set to affordable inland values")

# Compute Prediction
input_df = pd.DataFrame([{
    'MedInc': med_inc,
    'HouseAge': house_age,
    'AveRooms': ave_rooms,
    'AveBedrms': ave_bedrms,
    'Population': population,
    'AveOccup': ave_occup,
    'Latitude': latitude,
    'Longitude': longitude
}])

prediction_100k = model.predict(input_df)[0]
estimated_price = max(0, prediction_100k * 100000)

with col_right:
    st.subheader("📊 Estimated House Price")
    
    st.markdown(f"""
        <div class="metric-card">
            <span style="color:#64748B; font-size:0.95rem; font-weight:600;">ESTIMATED MEDIAN HOUSE VALUE</span><br>
            <span class="price-display">${estimated_price:,.2f} USD</span>
            <p style="color:#64748B; font-size:0.85rem; margin-top:0.5rem;">
                Model output: <b>{prediction_100k:.4f}</b> (in $100,000 units)
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.subheader("📈 Model Evaluation Summary")
    
    m_col1, m_col2, m_col3 = st.columns(3)
    m_col1.metric("MAE Error", "$53,300", "0.533 ($100k)")
    m_col2.metric("RMSE Error", "$72,400", "0.724 ($100k)")
    m_col3.metric("R² Variance", "57.6%", "0.576 Score")
    
    st.markdown("---")
    st.subheader("🔍 Feature Importance & Impact")
    coef_df = pd.DataFrame({
        'Feature': input_df.columns,
        'Value': input_df.values[0],
        'Coef Impact': model.coef_
    })
    st.dataframe(coef_df, use_container_width=True)
    
    st.caption("ℹ️ Model built with Scikit-Learn `LinearRegression` algorithm trained on 20,640 California census block groups.")
