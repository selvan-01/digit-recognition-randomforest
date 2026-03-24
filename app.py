# ============================================================
# 🧠 Digit Recognition (Glassmorphism UI + Random Forest)
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# -----------------------------
# 🌟 Page Config
# -----------------------------
st.set_page_config(
    page_title="Digit AI Glass UI",
    page_icon="🧠",
    layout="wide"
)

# -----------------------------
# 🎨 Glassmorphism CSS
# -----------------------------
st.markdown("""
<style>

/* Background Gradient */
.stApp {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    color: white;
}

/* Glass Card */
.glass {
    background: rgba(255, 255, 255, 0.08);
    border-radius: 20px;
    padding: 20px;
    backdrop-filter: blur(15px);
    -webkit-backdrop-filter: blur(15px);
    border: 1px solid rgba(255,255,255,0.2);
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}

/* Title */
.title {
    font-size: 40px;
    font-weight: bold;
    text-align: center;
    color: #38bdf8;
}

/* Button */
.stButton>button {
    background: linear-gradient(90deg, #06b6d4, #3b82f6);
    color: white;
    border-radius: 12px;
    padding: 10px 20px;
    border: none;
    font-weight: bold;
}

.stButton>button:hover {
    background: linear-gradient(90deg, #3b82f6, #06b6d4);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(10px);
}

/* Metric */
[data-testid="stMetricValue"] {
    color: #22c55e;
    font-size: 28px;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# 🧾 Title Section
# -----------------------------
st.markdown('<div class="title">🧠 Digit Recognition AI</div>', unsafe_allow_html=True)
st.markdown("### 🚀 Glassmorphism UI + Machine Learning")

# -----------------------------
# 📂 Load Dataset
# -----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("digit.csv")

data = load_data()

# -----------------------------
# 🎯 Split Data
# -----------------------------
X = data.iloc[:, 1:]
Y = data.iloc[:, 0]

X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.25, random_state=0
)

# -----------------------------
# 🤖 Train Model
# -----------------------------
@st.cache_resource
def train_model():
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    return model

model = train_model()

# -----------------------------
# 🎛️ Sidebar
# -----------------------------
st.sidebar.header("⚙️ Controls")
index = st.sidebar.slider("Select Digit Sample", 0, len(X_test)-1, 10)

# -----------------------------
# 🔮 Prediction Section
# -----------------------------
st.markdown('<div class="glass">', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.subheader("🖼️ Input Digit")
    fig, ax = plt.subplots()
    ax.imshow(X_test.iloc[index].values.reshape(28, 28), cmap='gray')
    ax.axis('off')
    st.pyplot(fig)

with col2:
    st.subheader("📊 Prediction")

    if st.button("🚀 Predict Now"):
        prediction = model.predict([X_test.iloc[index]])[0]
        actual = y_test.iloc[index]

        st.success(f"🔢 Predicted: {prediction}")
        st.info(f"🎯 Actual: {actual}")

st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------
# 📈 Accuracy Section
# -----------------------------
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="glass">', unsafe_allow_html=True)

st.subheader("📈 Model Performance")
st.metric("Accuracy", f"{accuracy*100:.2f}%")

st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------
# 🧾 Footer
# -----------------------------
st.markdown("<br>", unsafe_allow_html=True)
st.caption("💎 Glassmorphism UI | Streamlit | Random Forest | ML Project")