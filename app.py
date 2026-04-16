import streamlit as st
import numpy as np
import joblib
import pandas as pd
import time
import plotly.graph_objects as go

# ------------------ LOAD MODEL ------------------
model = joblib.load("Random_search.pkl")

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="AI House Price Predictor", layout="wide")

# ------------------ SESSION STATE ------------------
if "history" not in st.session_state:
    st.session_state.history = []

# ------------------ TITLE ------------------
st.title("🏠 AI Powered Real Estate Predictor Pro")
st.markdown("---")

# ------------------ LAYOUT ------------------
col1, col2 = st.columns([1,1])

# ------------------ INPUT SECTION ------------------
with col1:
    st.subheader("📥 Property Details")

    bedroom = st.slider("Bedrooms", 0, 10, 2)
    bathroom = st.slider("Bathrooms", 0, 10, 2)
    living_area = st.slider("Living Area (sq ft)", 500, 10000, 2000)
    condition = st.slider("Condition", 1, 5, 3)
    school = st.slider("Nearby Schools", 0, 10, 2)

    location = st.selectbox(
        "📍 Select City Tier",
        ["Tier 1 (Metro)", "Tier 2", "Tier 3"]
    )

    # Location multiplier
    loc_multiplier = {
        "Tier 1 (Metro)": 1.5,
        "Tier 2": 1.2,
        "Tier 3": 0.9
    }

    x = [[bedroom, bathroom, living_area, condition, school]]

    if st.button("🚀 Predict Price"):
        with st.spinner("Analyzing property with AI..."):
            time.sleep(1)

            base_price = model.predict(np.array(x))[0]
            final_price = int(base_price * loc_multiplier[location])

            # Confidence simulation
            low = int(final_price * 0.9)
            high = int(final_price * 1.1)

            st.success(f"💰 Estimated Price: ₹ {final_price:,}")
            st.info(f"📊 Range: ₹ {low:,} - ₹ {high:,}")

            # Store history
            st.session_state.history.append({
                "Area": living_area,
                "Condition": condition,
                "Price": final_price
            })

            # ------------------ SMART INSIGHTS ------------------
            st.subheader("🧠 AI Insights")

            if living_area > 4000:
                st.write("✔ Large living area significantly increases price")
            if condition >= 4:
                st.write("✔ Good condition boosts value")
            if school >= 3:
                st.write("✔ Nearby schools add demand")
            if bedroom < 2:
                st.write("⚠ Fewer bedrooms may reduce value")

# ------------------ VISUALIZATION ------------------
with col2:
    st.subheader("📊 Market Trend Visualization")

    if len(st.session_state.history) > 0:
        df = pd.DataFrame(st.session_state.history)

        fig = go.Figure()
        fig.add_trace(go.Scatter3d(
            x=df["Area"],
            y=df["Condition"],
            z=df["Price"],
            mode='markers',
            marker=dict(size=5, color=df["Price"], colorscale='Viridis')
        ))

        fig.update_layout(
            scene=dict(
                xaxis_title='Area',
                yaxis_title='Condition',
                zaxis_title='Price'
            ),
            height=450
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("No predictions yet")

# ------------------ DOWNLOAD SECTION ------------------
st.markdown("---")
st.subheader("📥 Export Data")

if len(st.session_state.history) > 0:
    df = pd.DataFrame(st.session_state.history)
    csv = df.to_csv(index=False).encode('utf-8')

    st.download_button(
        label="Download Prediction History",
        data=csv,
        file_name="house_predictions.csv",
        mime="text/csv"
    )

# ------------------ FOOTER ------------------
st.markdown("---")
st.markdown("🚀 Built with Streamlit + Machine Learning | Advanced Portfolio Project")