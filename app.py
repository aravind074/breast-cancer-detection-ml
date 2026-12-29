import joblib, streamlit as st
bundle = joblib.load("reports/model.joblib")
st.title("Breast Cancer Detection — ML Demo")
st.warning("Educational demo only. Not for medical diagnosis.")
values = [st.number_input(f, value=0.0) for f in bundle["features"]]
if st.button("Predict"):
    prob = bundle["model"].predict_proba([values])[0]
    st.write({n: f"{p:.1%}" for n, p in zip(bundle["target_names"], prob)})
