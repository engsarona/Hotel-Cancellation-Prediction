import streamlit as st 
import joblib
import numpy as np

# 1. Page Configuration
st.set_page_config(
    page_title="Hotel Booking Intelligence Platform",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Custom CSS for Advanced Styling & Modern Color Palette
st.markdown("""
    <style>
    /* Global Background & Font Styling */
    .main {
        background-color: #F8FAFC;
    }
    
    /* Sidebar Custom Styling */
    section[data-testid="stSidebar"] {
        background-color: #0F172A !important;
        color: #F8FAFC;
    }
    section[data-testid="stSidebar"] * {
        color: #E2E8F0 !important;
    }
    
    /* Headers & Titles Gradient Style */
    h1 {
        color: #1E3A8A !important;
        font-weight: 800 !important;
        letter-spacing: -0.5px;
    }
    h2, h3 {
        color: #1E293B !important;
        font-weight: 700 !important;
    }
    
    /* Custom Card Containers */
    div[data-testid="stForm"], div[data-testid="stContainer"] {
        border-radius: 12px !important;
        border: 1px solid #E2E8F0 !important;
        background-color: #FFFFFF !important;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03) !important;
    }
    
    /* Primary Action Button (Custom Blue Accent) */
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        font-size: 16px !important;
        border-radius: 8px !important;
        border: none !important;
        padding: 0.6rem 1.5rem !important;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25) !important;
        transition: all 0.3s ease !important;
    }
    div.stButton > button:first-child:hover {
        background: linear-gradient(135deg, #1D4ED8 0%, #1E40AF 100%) !important;
        box-shadow: 0 6px 16px rgba(37, 99, 235, 0.4) !important;
        transform: translateY(-1px);
    }
    
    /* Custom Progress Bar Color */
    div.stProgress > div > div > div > div {
        background-color: #2563EB !important;
    }
    
    /* Tabs Styling */
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
        color: #64748B !important;
    }
    button[aria-selected="true"] {
        color: #2563EB !important;
        border-bottom-color: #2563EB !important;
    }
    </style>
""", unsafe_allow_html=True)

# 3. Model Loading with Caching
@st.cache_resource
def load_model():
    try:
        return joblib.load("gb_booking_model.pkl")
    except Exception as e:
        return None

model = load_model()

# 4. Sidebar Configuration
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2983/2983067.png", width=70)
    st.title("System Info")
    st.info("**Model Architecture:**\nGradient Boosting Classifier\n\n**Target Accuracy:** ~88%")
    st.markdown("---")
    st.markdown("### 💡 Quick Insights")
    st.caption("• Higher Lead Time significantly increases cancellation probability.\n• Special requests strongly correlate with booking retention.")

# 5. Main Header
st.title("🏨 Hotel Booking Cancellation Predictor")
st.markdown("AI-powered analytics platform for predicting reservation cancellations and managing occupancy risk.")

st.markdown("---")

if model is None:
    st.error("⚠️ Model file `gb_booking_model.pkl` not found. Please verify the file path and reload.")
else:
    # Navigation Tabs
    tab_single, tab_about = st.tabs(["🎯 Single Prediction", "ℹ️ Model Info & Guidelines"])

    with tab_single:
        # Input Form Container
        with st.container(border=True):
            st.subheader("📌 Reservation Parameters")
            
            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("**🗓️ Stay & Timing**")
                lead_time = st.slider("Lead Time (Days)", 0, 500, 50, help="Number of days between booking date and arrival date")
                total_nights = st.slider("Total Nights", 1, 20, 3)

            with col2:
                st.markdown("**💰 Financials & Guests**")
                avg_price = st.number_input("Avg Price Per Room ($)", 0.0, 500.0, 100.0, step=5.0)
                total_guests = st.slider("Total Guests", 1, 10, 2)

            with col3:
                st.markdown("**⭐ Customer Profile**")
                special_requests = st.slider("Special Requests", 0, 5, 1)
                repeated_guest_label = st.radio("Is Repeated Guest?", ["No", "Yes"], horizontal=True)
                repeated_guest = 1 if repeated_guest_label == "Yes" else 0

        st.markdown("")
        
        # Action Button
        predict_btn = st.button("🔮 Analyze & Predict Risk", type="primary", use_container_width=True)

        # 6. Prediction Display Section
        if predict_btn:
            input_data = np.array([[
                lead_time,
                avg_price,
                special_requests,
                total_guests,
                total_nights,
                repeated_guest
            ]])

            prediction = model.predict(input_data)[0]
            prob = model.predict_proba(input_data)[0][1]

            st.markdown("")
            with st.container(border=True):
                st.subheader("📊 Risk Assessment Report")
                
                res_col1, res_col2 = st.columns([1, 2])

                with res_col1:
                    # Reverted to match original mapping:
                    # prediction == 1 -> Not Canceled
                    # prediction != 1 -> Canceled
                    if prediction == 1:
                        st.success("✅ **Prediction: Not Canceled**")
                        st.metric(label="Retention Probability", value=f"{prob*100:.1f}%")
                    else:
                        st.error("🚨 **Prediction: Canceled**")
                        st.metric(label="Cancellation Probability", value=f"{(1-prob)*100:.1f}%")

                with res_col2:
                    st.markdown("**Probability Gauge:**")
                    st.progress(float(prob if prediction == 1 else (1 - prob)))
                    
                    if prediction == 1:
                        st.info("👉 **Status:** Stable booking (Not Canceled). No immediate action required.")
                    else:
                        st.warning("👉 **Recommended Action:** Cancellation risk detected. Consider requesting deposit or confirmation.")

    with tab_about:
        st.markdown("""
        ### About the Predictive Model
        This interface leverages a **Gradient Boosting Classifier** trained on historical hotel reservation datasets to forecast potential cancellations before arrival.
        
        **Key Feature Importance Drivers:**
        1. **Lead Time:** Advance planning window length.
        2. **Average Daily Rate (ADR):** Pricing impact on customer commitment.
        3. **Special Requests:** Higher counts reflect strong customer intent to stay.
        """)