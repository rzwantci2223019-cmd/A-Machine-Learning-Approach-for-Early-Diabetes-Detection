import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import base64
from pathlib import Path

# 1. Page Configuration
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🧬",
    layout="centered"
)

# 2. Premium Custom CSS with full RTL support
# Try to load Rabar font; fall back to Noto Sans Arabic if not found
FONT_PATH = Path(__file__).parent / "Rabar_021.ttf"

if FONT_PATH.exists():
    font_data = base64.b64encode(FONT_PATH.read_bytes()).decode("utf-8")
    font_face_css = f"""
    @font-face {{
        font-family: 'Rabar';
        src: url(data:font/ttf;base64,{font_data}) format('truetype');
        font-weight: normal;
        font-style: normal;
    }}
    """
    font_family = "'Rabar', 'Noto Sans Arabic', 'Segoe UI', Tahoma, sans-serif"
else:
    font_face_css = ""
    font_family = "'Noto Sans Arabic', 'Segoe UI', Tahoma, sans-serif"

css = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Arabic:wght@400;600;700;800&display=swap');

{font_face_css}

* {{
    font-family: {font_family} !important;
}}

.stApp {{
    direction: rtl;
    text-align: right;
    background: linear-gradient(135deg, #f0f4f8 0%, #e8edf5 100%);
    color: #1a202c;
}}

.stNumberInput, .stSlider, .stSelectbox {{
    direction: ltr;
}}

h1 {{
    text-align: center !important;
    font-weight: 800 !important;
    padding: 20px;
    color: #1a365d !important;
    direction: rtl;
}}

h2, h3, h4 {{
    color: #1a365d !important;
}}

.stApp p,
.stApp label,
.stApp li,
.stMarkdown,
[data-testid="stWidgetLabel"] p {{
    color: #243447 !important;
}}

[data-testid="stWidgetLabel"] p {{
    font-weight: 600 !important;
}}

div[data-baseweb="input"] {{
    border-radius: 10px !important;
    background-color: #ffffff !important;
    border: 1px solid #cbd5e0 !important;
}}

div[data-baseweb="input"] input {{
    color: #1a202c !important;
    background-color: #ffffff !important;
}}

div[data-baseweb="input"] button {{
    color: #1a202c !important;
    background-color: #edf2f7 !important;
}}

.stButton>button {{
    width: 100%;
    background: linear-gradient(135deg, #3182ce 0%, #2b6cb0 100%);
    color: white !important;
    font-size: 22px !important;
    font-weight: 700 !important;
    padding: 14px 24px;
    border-radius: 12px;
    border: none;
    box-shadow: 0 4px 14px rgba(49, 130, 206, 0.4);
    transition: all 0.3s ease;
}}
.stButton>button:hover {{
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(49, 130, 206, 0.6);
    background: linear-gradient(135deg, #2b6cb0 0%, #2c5282 100%);
}}

.stAlert > div {{
    direction: rtl;
    text-align: right;
}}

[data-testid="stAlert"] * {{
    color: #1a202c !important;
}}

[data-testid="stMetricValue"],
[data-testid="stMetricLabel"] {{
    color: #1a202c !important;
}}
</style>
"""
st.markdown(css, unsafe_allow_html=True)

# Title
st.markdown("# سیستەمی زیرەکی پێشبینیکردنی شەکرە")
st.markdown("تکایە زانیارییە پزیشکییەکانی نەخۆش بە وردی پڕبکەرەوە بۆ وەرگرتنی ئەنجامێکی دروست.")

# Columns where 0 means missing (must match training preprocessing)
ZERO_MISSING_COLS = ['Glucose', 'BP(Diastolic)', 'Skin Thickness(mm)', 'Insulin', 'BMI']

# Load model
@st.cache_resource
def load_model():
    try:
        data = joblib.load('diabetes_voting_pipeline.pkl')
        if isinstance(data, dict):
            model     = data['model']
            threshold = data.get('threshold', 0.33)
            features  = data.get('features', None)
        else:
            model, threshold, features = data, 0.33, None
        return model, threshold, features
    except FileNotFoundError:
        st.error("⚠️ Model file 'diabetes_voting_pipeline.pkl' not found. Please run train_model.py first.")
        return None, 0.33, None
    except Exception as e:
        st.error(f"Error loading the pipeline: {e}")
        return None, 0.33, None

pipeline, model_threshold, model_features = load_model()

# 3. Input fields
st.markdown("### 🩺 زانیارییە پزیشکییەکان:")
col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies - ژمارەی دووگیانی", min_value=0, max_value=20, value=0, step=1)
    glucose = st.number_input("Glucose - ڕێژەی شەکر", min_value=0.0, max_value=300.0, value=120.0, step=1.0)
    insulin = st.number_input("Insulin - ئەنسۆلین", min_value=0.0, max_value=900.0, value=80.0, step=1.0)
    dpf = st.number_input("DPF - بۆماوەیی شەکرە", min_value=0.0, max_value=3.0, value=0.5, step=0.01)

with col2:
    bp = st.number_input("BP Diastolic - فشاری خوێن", min_value=0.0, max_value=150.0, value=70.0, step=1.0)
    bmi = st.number_input("BMI - پێوەری کێش", min_value=0.0, max_value=70.0, value=25.0, step=0.1)
    age = st.number_input("Age - تەمەن", min_value=1, max_value=120, value=30, step=1)
    skin_thickness = st.number_input("Skin Thickness - ئەستووری پێست", min_value=0.0, max_value=100.0, value=20.0, step=1.0)

st.markdown("")

# --- Helper: Risk factor analysis ---
def analyze_risk_factors(pregnancies, glucose, bmi, insulin, age, dpf, skin_thickness, bp):
    """Analyze each feature against medical thresholds and return risk factors."""
    risks = []
    
    if pregnancies > 6:
        risks.append(("🤰", "ژمارەی دووگیانی زۆرە", f"ژمارەی دووگیانی {pregnancies} جار بووە، لە دوای 6 جار ئەگەری شەکرە زیاد دەبێت", "#e53e3e"))
    elif pregnancies > 3:
        risks.append(("🤰", "ژمارەی دووگیانی مامناوەند", f"ژمارەی دووگیانی {pregnancies} جار بووە", "#dd6b20"))
    
    if glucose > 140:
        risks.append(("🩸", "شەکری خوێن بەرزە", f"ڕێژەی شەکر {glucose} لە ئاستی ئاسایی (70-140) بەرزترە", "#e53e3e"))
    elif glucose > 100:
        risks.append(("🩸", "شەکری خوێن لە سنوورە", f"ڕێژەی شەکر {glucose} نزیکی سنووری مەترسییە (100-140)", "#dd6b20"))
    
    if bmi > 30:
        risks.append(("⚖️", "قەڵەوی زیاد (BMI بەرز)", f"BMI = {bmi} کە لە 30 بەرزترە و ئەمە نیشانەی قەڵەوییە", "#e53e3e"))
    elif bmi > 25:
        risks.append(("⚖️", "کێش لە ئاسایی زیاترە", f"BMI = {bmi} کە لە 25 بەرزترە", "#dd6b20"))
    
    if insulin > 166:
        risks.append(("💉", "ئەنسۆلین بەرزە", f"ئەنسۆلین {insulin} لە ئاستی ئاسایی (16-166) بەرزترە", "#e53e3e"))
    
    if age > 45:
        risks.append(("🎂", "تەمەنی مەترسیدار", f"تەمەن {age} ساڵە، لە دوای 45 ساڵی ئەگەری شەکرە زیاد دەبێت", "#dd6b20"))
    
    if dpf > 0.8:
        risks.append(("🧬", "مێژووی خێزانی بەرز", f"DPF = {dpf} کە نیشانەی بەرزی بۆماوەیی شەکرەیە لە خێزاندا", "#e53e3e"))
    elif dpf > 0.5:
        risks.append(("🧬", "مێژووی خێزانی مامناوەند", f"DPF = {dpf} کە نیشانەی هەندێک بۆماوەیی شەکرەیە", "#dd6b20"))
    
    if skin_thickness > 40:
        risks.append(("📏", "ئەستووری پێست بەرزە", f"ئەستووری پێست {skin_thickness}mm لە ئاسایی بەرزترە", "#dd6b20"))
    
    if bp > 90:
        risks.append(("❤️", "فشاری خوێن بەرزە", f"فشاری خوێن {bp} لە ئاستی ئاسایی (60-90) بەرزترە", "#e53e3e"))
    elif bp > 80:
        risks.append(("❤️", "فشاری خوێن لە سنوورە", f"فشاری خوێن {bp} نزیکی سنووری مەترسییە", "#dd6b20"))
    
    return risks

# 4. Prediction Logic
if st.button("پشکنین و پێشبینیکردن 🔍"):
    if pipeline is not None:
        input_data = {
            'Pregnancies': [pregnancies],
            'Glucose': [glucose],
            'BMI': [bmi],
            'Insulin': [insulin],
            'Age': [age],
            'DiabetesPedigreeFunction': [dpf],
            'Skin Thickness(mm)': [skin_thickness],
            'BP(Diastolic)': [bp]
        }
        
        df_input = pd.DataFrame(input_data)
        
        try:
            # Replace 0s with NaN in clinically impossible columns to match training preprocessing.
            # The IterativeImputer inside each sub-pipeline handles the imputation.
            df_pred = df_input.copy()
            for col in ZERO_MISSING_COLS:
                if col in df_pred.columns:
                    df_pred[col] = df_pred[col].replace(0, float('nan'))

            prob_positive = pipeline.predict_proba(df_pred)[:, 1][0]
            threshold = model_threshold
            
            st.markdown("---")
            
            # ── Result Variables ──
            binary_result = 1 if prob_positive >= threshold else 0
            
            if binary_result == 1:
                percentage = prob_positive * 100
                result_color = "#e53e3e"
                result_icon = "⚠️"
                result_text = "ئەگەری زۆرە نەخۆشەکە تووشبووی شەکرەی جۆری ٢ بێت."
                result_label = "مەترسیدار"
            else:
                confidence = (1 - prob_positive) * 100
                percentage = prob_positive * 100
                result_color = "#38a169"
                result_icon = "✅"
                result_text = "نەخۆشەکە سەلامەتە و نیشانەکانی شەکرەی تێدا نییە."
                result_label = "سەلامەت"
            
            # ── Result Banner ──
            if binary_result == 1:
                st.error(f"{result_icon} **{result_label} [1]** — {result_text}")
            else:
                st.success(f"{result_icon} **{result_label} [0]** — {result_text}")
            
            # ── Metrics Row ──
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("ئەگەری تووشبوون", f"{percentage:.1f}%")
            m2.metric("ڕێژەی سەلامەتی", f"{(1 - prob_positive) * 100:.1f}%")
            m3.metric("پۆلێنکردنی دووانی", f"{binary_result}")
            m4.metric("سنووری بڕیاردان", f"{threshold * 100:.0f}%")
            
            # ── Gauge Chart (Simple & Clean) ──
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob_positive * 100,
                number={'suffix': "%", 'font': {'size': 48, 'color': result_color}},
                gauge={
                    'axis': {'range': [0, 100], 'dtick': 20, 'tickfont': {'size': 13}},
                    'bar': {'color': result_color, 'thickness': 0.25},
                    'bgcolor': "#edf2f7",
                    'borderwidth': 0,
                    'steps': [
                        {'range': [0, 20], 'color': '#c6f6d5'},
                        {'range': [20, 40], 'color': '#f0fff4'},
                        {'range': [40, 60], 'color': '#fefcbf'},
                        {'range': [60, 80], 'color': '#fed7d7'},
                        {'range': [80, 100], 'color': '#feb2b2'},
                    ],
                    'threshold': {
                        'line': {'color': "#2d3748", 'width': 3},
                        'thickness': 0.8,
                        'value': threshold * 100
                    }
                }
            ))

            fig.update_layout(
                margin=dict(l=40, r=40, t=30, b=10),
                height=280,
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig, width='stretch')
            
            # ── Risk Factor Analysis ──
            risks = analyze_risk_factors(pregnancies, glucose, bmi, insulin, age, dpf, skin_thickness, bp)
            
            if risks:
                st.markdown("### 🔎 هۆکارەکانی مەترسی:")
                for icon, title, desc, color in risks:
                    if color == "#e53e3e":
                        st.error(f"{icon} **{title}**: {desc}")
                    else:
                        st.warning(f"{icon} **{title}**: {desc}")
            else:
                st.info("✅ هەموو زانیارییەکان لە ئاستی ئاسایی و سەلامەتدان.")
            
            # ── Feature Summary ──
            st.markdown("### 📋 کورتەی زانیارییەکانی نەخۆش:")
            
            summary_df = pd.DataFrame({
                'تایبەتمەندی': ['ژمارەی دووگیانی (Pregnancies)', 'شەکری خوێن (Glucose)', 'BMI', 'ئەنسۆلین (Insulin)', 'تەمەن (Age)', 'بۆماوەیی (DPF)', 'ئەستووری پێست (mm)', 'فشاری خوێن (BP)'],
                'بەها': [pregnancies, glucose, bmi, insulin, age, dpf, skin_thickness, bp]
            })
            st.dataframe(summary_df, width='stretch', hide_index=True)
            
            # ── Disclaimer ──
            st.info("💡 **تێبینی:** ئەمە تەنها پێشبینییەکی سەرەتاییە بە زیرەکی دەستکرد. تکایە بۆ دڵنیابوونەوە سەردانی پزیشکی پسپۆڕ بکە.")
                
        except Exception as e:
            st.error(f"An error occurred during prediction. Details: {e}")
    else:
        st.error("The model could not be loaded. Please ensure 'diabetes_voting_pipeline.pkl' is in the same directory.")
