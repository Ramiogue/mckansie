import streamlit as st
import pandas as pd
import joblib

# ==============================
# LOAD MODEL + LABEL ENCODER
# ==============================
@st.cache_resource
def load_model_and_encoder():
    model = joblib.load("bp_lightgbm_model.pkl")
    label_encoder = joblib.load("bp_label_encoder.pkl")
    return model, label_encoder

lgbm, le = load_model_and_encoder()

# ==============================
# DIET RECOMMENDATION FUNCTION
# ==============================
def get_diet_strategy(bp_category, current_features=None):
    """
    Return a structured diet recommendation dictionary
    based on predicted BP category: 'high', 'low', or 'normal'.
    """
    if bp_category == "high":
        return {
            "goal": "Reduce sodium & support heart health",
            "summary": (
                "Your blood pressure is likely to be on the high side tomorrow. "
                "Focus on low-sodium, DASH-style meals for the next 24 hours."
            ),
            "sodium_target": "Aim for around 1500–2000 mg sodium today (unless your doctor said otherwise).",
            "focus_foods": [
                "Fresh vegetables and salads",
                "Fruits: bananas, oranges, berries",
                "Beans and lentils",
                "Unsalted nuts and seeds",
                "Whole grains: oats, brown rice, wholewheat bread",
                "Lean proteins: chicken, fish, tofu"
            ],
            "limit_foods": [
                "Processed meats: polony, sausage, bacon",
                "Instant noodles, packet soups, stock cubes",
                "Takeaway fried foods",
                "Chips, crisps, salted snacks",
                "Very salty sauces (e.g. soy sauce)"
            ],
            "tips": [
                "Taste food before adding salt – try herbs, garlic, lemon or spices instead.",
                "Check food labels and choose 'reduced salt' or 'no added salt' options.",
                "Drink mainly water or unsweetened drinks throughout the day."
            ]
        }

    elif bp_category == "low":
        return {
            "goal": "Avoid drops in blood pressure",
            "summary": (
                "Your blood pressure may be on the low side tomorrow. "
                "Focus on hydration and avoid long gaps without food."
            ),
            "sodium_note": (
                "You may include a bit more salt than usual (if your doctor has not restricted salt)."
            ),
            "focus_foods": [
                "Soups and broths (not extremely salty, but not salt-free)",
                "Whole grains: oats, rice, pasta, potatoes",
                "Fruits and vegetables",
                "Protein with each meal: eggs, beans, lean meat, yoghurt"
            ],
            "limit_foods": [
                "Skipping meals or extreme fasting",
                "Very heavy meals that make you feel faint afterwards"
            ],
            "tips": [
                "Drink water regularly through the day.",
                "Eat small, frequent meals instead of one huge meal.",
                "Stand up slowly if you’ve been sitting or lying down."
            ]
        }

    else:  # "normal"
        return {
            "goal": "Maintain stable blood pressure",
            "summary": (
                "Your blood pressure looks stable for tomorrow. "
                "Keep up a balanced, heart-friendly way of eating."
            ),
            "sodium_target": "Aim for around 2000 mg sodium or as advised by your doctor.",
            "focus_foods": [
                "Half plate vegetables and fruit",
                "Quarter plate whole grains (rice, pap, pasta, wholewheat bread)",
                "Quarter plate lean protein (chicken, fish, beans, eggs)",
                "Healthy fats: olive oil, avocado, unsalted nuts"
            ],
            "limit_foods": [
                "Very salty processed foods",
                "Sugary drinks and sweets (keep as occasional treats)",
                "Deep-fried takeaway meals"
            ],
            "tips": [
                "Stay hydrated: aim for pale yellow urine.",
                "Keep moving: walks, light exercise, or activity breaks during the day.",
                "Try to keep roughly consistent meal times."
            ]
        }

# ==============================
# STREAMLIT UI
# ==============================
st.title("Smartwatch BP Coach 🩺🥗")
st.write(
    "Predict **tomorrow's blood pressure category** from smartwatch-style data "
    "and get a tailored 24-hour diet plan."
)

st.sidebar.header("Today's inputs")

avg_hr = st.sidebar.number_input("Average heart rate today (bpm)", 40, 140, 80)
resting_hr = st.sidebar.number_input("Resting heart rate (bpm)", 40, 120, 70)
hrv = st.sidebar.number_input("HRV (ms)", 10, 150, 60)
steps = st.sidebar.number_input("Steps today", 0, 40000, 8000)
sleep_hours = st.sidebar.number_input("Sleep hours last night", 0.0, 14.0, 7.0, step=0.5)
stress_level = st.sidebar.slider("Stress level (0–10)", 0.0, 10.0, 5.0, step=0.5)
sodium_mg = st.sidebar.number_input("Estimated sodium intake today (mg)", 0, 8000, 2500)
potassium_mg = st.sidebar.number_input("Estimated potassium intake today (mg)", 0, 6000, 3000)

if st.button("Predict BP & Get Diet Plan"):
    # 1) Build a single-row DataFrame with the same feature columns used in training
    feature_cols = [
        "avg_hr", "resting_hr", "hrv", "steps",
        "sleep_hours", "stress_level", "sodium_mg", "potassium_mg"
    ]

    x = pd.DataFrame([{
        "avg_hr": avg_hr,
        "resting_hr": resting_hr,
        "hrv": hrv,
        "steps": steps,
        "sleep_hours": sleep_hours,
        "stress_level": stress_level,
        "sodium_mg": sodium_mg,
        "potassium_mg": potassium_mg
    }], columns=feature_cols)

    # 2) Predict class
    pred_int = lgbm.predict(x)[0]
    pred_label = le.inverse_transform([pred_int])[0]

    st.subheader("Prediction for Tomorrow")

    if pred_label == "high":
        st.markdown("### 🟥 Predicted BP: **HIGH**")
    elif pred_label == "low":
        st.markdown("### 🟦 Predicted BP: **LOW**")
    else:
        st.markdown("### 🟩 Predicted BP: **NORMAL**")

    # 3) Get diet recommendation strategy
    strategy = get_diet_strategy(pred_label, current_features=x.iloc[0].to_dict())

    st.subheader("Diet plan for the next 24 hours")
    st.write(f"**Goal:** {strategy['goal']}")

    # Some categories use sodium_target, some sodium_note
    if "sodium_target" in strategy:
        st.write(f"**Sodium guidance:** {strategy['sodium_target']}")
    elif "sodium_note" in strategy:
        st.write(f"**Sodium guidance:** {strategy['sodium_note']}")

    st.write(f"**Summary:** {strategy['summary']}")

    st.markdown("**Focus on these foods:**")
    for f in strategy["focus_foods"]:
        st.markdown(f"- {f}")

    if "limit_foods" in strategy:
        st.markdown("**Limit these foods:**")
        for f in strategy["limit_foods"]:
            st.markdown(f"- {f}")

    st.markdown("**Tips:**")
    for t in strategy["tips"]:
        st.markdown(f"- {t}")

    st.info(
        "⚠️ This tool is for educational/demo purposes only and is **not** a medical device. "
        "Always follow advice from your doctor or healthcare provider."
    )
