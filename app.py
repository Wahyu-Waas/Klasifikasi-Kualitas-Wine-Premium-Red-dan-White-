import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Wine Quality Control Assistant", layout="wide")

# Muat model
artifact = joblib.load('model_wine.joblib')
model = artifact['model']
threshold = artifact['threshold']
features = artifact['features']

st.title("🍷 Wine Quality Control (QC) Assistant")
st.write("Prototype sistem prediksi kualitas wine (**Premium** vs **Regular**) berbasis parameter fisikokimia laboratorium.")

tab1, tab2 = st.tabs(["Prediksi Satu Sampel", "Prediksi Batch (CSV)"])

with tab1:
    st.subheader("Input Parameter Fisikokimia")
    col1, col2, col3 = st.columns(3)

    with col1:
        wine_label = st.selectbox("Jenis Wine", ["Red Wine", "White Wine"])
        wine_type = 0 if wine_label == "Red Wine" else 1
        fixed_acidity = st.number_input("Fixed Acidity", 3.0, 16.0, 7.2)
        volatile_acidity = st.number_input("Volatile Acidity", 0.05, 1.60, 0.30)
        citric_acid = st.number_input("Citric Acid", 0.0, 1.7, 0.32)

    with col2:
        residual_sugar = st.number_input("Residual Sugar", 0.5, 66.0, 5.4)
        chlorides = st.number_input("Chlorides", 0.005, 0.62, 0.045, format="%.4f")
        free_so2 = st.number_input("Free Sulfur Dioxide", 1.0, 290.0, 30.0)
        total_so2 = st.number_input("Total Sulfur Dioxide", 6.0, 440.0, 115.0)

    with col3:
        density = st.number_input("Density", 0.9850, 1.0400, 0.9940, format="%.4f")
        pH = st.number_input("pH", 2.7, 4.1, 3.2)
        sulphates = st.number_input("Sulphates", 0.2, 2.0, 0.50)
        alcohol = st.number_input("Alcohol (%)", 8.0, 15.0, 11.5)

    if st.button("Prediksi Kualitas Wine", type="primary"):
        input_data = pd.DataFrame([[
            fixed_acidity, volatile_acidity, citric_acid, residual_sugar,
            chlorides, free_so2, total_so2, density, pH, sulphates, alcohol, wine_type
        ]], columns=features)

        prob = model.predict_proba(input_data)[0, 1]
        pred = 1 if prob >= threshold else 0

        st.divider()
        if pred == 1:
            st.success(f"### Hasil Prediksi: **PREMIUM (High Quality)**")
        else:
            st.warning(f"### Hasil Prediksi: **REGULAR**")
        st.metric("Probabilitas Kualitas Premium", f"{prob*100:.1f}%")
        st.caption(f"Threshold keputusan model: {threshold*100:.0f}%")

with tab2:
    st.subheader("Upload Data Batch (CSV)")
    st.write("Unggah file CSV dengan kolom yang sama seperti `wine_combined_clean.csv` (tanpa kolom target atau dengan kolom target).")
    uploaded = st.file_uploader("Pilih file CSV", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        if all(col in batch_df.columns for col in features):
            probs = model.predict_proba(batch_df[features])[:, 1]
            batch_df['Prob_Premium'] = (probs * 100).round(2)
            batch_df['Prediksi'] = ['Premium' if p >= threshold else 'Regular' for p in probs]
            st.dataframe(batch_df.head(20))
            st.download_button(
                "Unduh Hasil Prediksi (CSV)",
                batch_df.to_csv(index=False).encode('utf-8'),
                "hasil_prediksi_wine.csv",
                "text/csv"
            )
        else:
            st.error(f"Kolom tidak lengkap. Kolom wajib: {features}")
