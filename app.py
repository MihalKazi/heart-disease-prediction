"""
DIU Heart Disease Prediction System
Daffodil International University — Department of Computer Science & Engineering
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from datetime import datetime
import os
import io

from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

RISK_THRESHOLD = 0.3  # conservative: flags borderline cases

st.set_page_config(
    page_title="DIU Heart Disease Prediction",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Segoe UI', system-ui, sans-serif;
}
.block-container {
    padding-top: 2rem !important;
    padding-bottom: 3rem !important;
    max-width: 1100px;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #f0f4f9;
    border-right: 1px solid #d0dce9;
}
.sidebar-logo {
    text-align: center;
    padding: 1.5rem 0 1rem;
}
.sidebar-logo .uni  { font-size: 0.75rem; color: #5a7a9a; letter-spacing: 0.8px; text-transform: uppercase; }
.sidebar-logo .dept { font-size: 0.7rem;  color: #8aaac8; margin-top: 3px; }

/* ── Input labels — bigger ── */
.stTextInput label,
.stNumberInput label,
.stSelectbox label,
.stSlider label {
    font-size: 0.95rem !important;
    font-weight: 500 !important;
    color: #2c3e50 !important;
    margin-bottom: 2px !important;
}
/* Input boxes */
.stTextInput input,
.stNumberInput input {
    font-size: 1rem !important;
    padding: 0.5rem 0.75rem !important;
    border-radius: 6px !important;
    border: 1px solid #c8d8ea !important;
}
.stSelectbox div[data-baseweb="select"] > div {
    font-size: 1rem !important;
    border-radius: 6px !important;
    border: 1px solid #c8d8ea !important;
    min-height: 44px !important;
}

/* ── Section dividers ── */
.section-title {
    font-size: 0.8rem;
    font-weight: 700;
    color: #5a7a9a;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    padding: 0.5rem 0 0.4rem;
    border-bottom: 2px solid #ddeaf8;
    margin: 1.5rem 0 1rem;
}

/* ── Page header ── */
.page-header {
    padding: 1rem 0 1rem;
    border-bottom: 3px solid #1a3a5c;
    margin-bottom: 2rem;
}
.page-header h2 { font-size: 1.6rem; font-weight: 700; color: #1a3a5c; margin: 0; }
.page-header p  { font-size: 1rem; color: #6b8caa; margin: 0.3rem 0 0; }

/* ── Result cards ── */
.result-card {
    border-radius: 10px;
    padding: 1.75rem 2rem;
    margin: 1.5rem 0;
}
.result-high {
    background: linear-gradient(135deg, #fff0f0, #fff5f5);
    border: 1px solid #f5c6c6;
    border-left: 7px solid #c0392b;
}
.result-low {
    background: linear-gradient(135deg, #f0faf4, #f5fdf8);
    border: 1px solid #b8e8c8;
    border-left: 7px solid #27ae60;
}
.result-title { font-size: 1.5rem; font-weight: 700; margin: 0 0 0.4rem; }
.result-high .result-title { color: #922b21; }
.result-low  .result-title { color: #1e8449; }
.result-sub  { font-size: 1rem; color: #555; margin: 0; line-height: 1.6; }

/* ── Metric tiles ── */
[data-testid="metric-container"] {
    background: #f8fafc;
    border: 1px solid #dde8f4;
    border-radius: 10px;
    padding: 1rem 1.25rem;
}
[data-testid="metric-container"] [data-testid="stMetricLabel"] {
    font-size: 0.85rem !important;
    color: #6b8caa !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-size: 1.8rem !important;
    color: #1a3a5c !important;
    font-weight: 700 !important;
}

/* ── Disclaimer ── */
.disclaimer {
    background: #fffbea;
    border: 1px solid #f0d060;
    border-left: 4px solid #d4a017;
    border-radius: 6px;
    padding: 0.75rem 1.1rem;
    font-size: 0.9rem;
    color: #7a6000;
    margin: 0 0 1.5rem;
}

/* ── Submit button ── */
.stFormSubmitButton button {
    background: #1a3a5c !important;
    color: white !important;
    font-size: 1.05rem !important;
    font-weight: 600 !important;
    padding: 0.65rem 2rem !important;
    border-radius: 8px !important;
    border: none !important;
    margin-top: 1rem !important;
}
.stFormSubmitButton button:hover {
    background: #2a5490 !important;
}

/* ── Patient info caption ── */
.pt-info-bar {
    background: #eaf1fb;
    border: 1px solid #c5d8f6;
    border-radius: 6px;
    padding: 0.6rem 1rem;
    font-size: 0.95rem;
    color: #2c4a6e;
    margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ──────────────────────────────────────────────────────────────────

@st.cache_resource
def load_model():
    try:
        model  = joblib.load('models/model.pkl')
        scaler = joblib.load('models/scaler.pkl')
        return model, scaler
    except FileNotFoundError:
        return None, None

def predict(model, scaler, data_dict):
    """Returns (prediction: int, risk_score: float)"""
    df = pd.DataFrame([data_dict])
    scaled = scaler.transform(df)
    prob = model.predict_proba(scaled)[0]
    return int(prob[1] > RISK_THRESHOLD), round(float(prob[1]), 4)

def risk_label(score):
    if score >= 0.7:  return "Very High", "#c0392b"
    if score >= 0.5:  return "High",      "#e67e22"
    if score >= 0.3:  return "Moderate",  "#f1c40f"
    return                   "Low",       "#27ae60"

def clean_batch_csv(df):
    expected = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal']
    drop_targets = ['target','condition','heart_disease','label','class','output','result']
    df = df.drop(columns=[c for c in drop_targets if c in df.columns], errors='ignore')
    missing = [c for c in expected if c not in df.columns]
    if missing:
        st.error(f"Missing columns: {', '.join(missing)}")
        return None
    extra = [c for c in df.columns if c not in expected]
    if extra:
        df = df.drop(columns=extra)
    return df[expected]

def generate_pdf(patient_data, prediction, risk_score, pt_info=None):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter,
                            rightMargin=60, leftMargin=60, topMargin=60, bottomMargin=40)
    styles = getSampleStyleSheet()

    def style(name, **kw):
        return ParagraphStyle(name, parent=styles['Normal'], **kw)

    S = {
        'uni':    style('uni',    fontSize=9,  textColor=colors.HexColor('#5a7a9a'), alignment=TA_CENTER),
        'title':  style('title',  fontSize=18, fontName='Helvetica-Bold',
                        textColor=colors.HexColor('#1a3a5c'), alignment=TA_CENTER, spaceAfter=4),
        'sub':    style('sub',    fontSize=10, textColor=colors.HexColor('#6b8caa'), alignment=TA_CENTER, spaceAfter=20),
        'h2':     style('h2',     fontSize=12, fontName='Helvetica-Bold',
                        textColor=colors.HexColor('#1a3a5c'), spaceBefore=16, spaceAfter=6),
        'body':   style('body',   fontSize=10, leading=15, spaceAfter=4),
        'disc':   style('disc',   fontSize=8,  textColor=colors.grey, alignment=TA_CENTER, spaceBefore=20),
        'result_high': style('rh', fontSize=15, fontName='Helvetica-Bold',
                             textColor=colors.HexColor('#922b21'), alignment=TA_CENTER, spaceAfter=4),
        'result_low':  style('rl', fontSize=15, fontName='Helvetica-Bold',
                             textColor=colors.HexColor('#1e8449'), alignment=TA_CENTER, spaceAfter=4),
    }

    label, _ = risk_label(risk_score)
    result_text = "⚠ HIGH RISK — Heart Disease Likely" if prediction == 1 else "✓ LOW RISK — Heart Disease Unlikely"
    result_style = S['result_high'] if prediction == 1 else S['result_low']

    feature_names = {
        'age':'Age (years)', 'sex':'Sex', 'cp':'Chest Pain Type',
        'trestbps':'Resting Blood Pressure (mmHg)', 'chol':'Serum Cholesterol (mg/dL)',
        'fbs':'Fasting Blood Sugar > 120 mg/dL', 'restecg':'Resting ECG',
        'thalach':'Max Heart Rate Achieved', 'exang':'Exercise-Induced Angina',
        'oldpeak':'ST Depression (Exercise)', 'slope':'ST Slope',
        'ca':'Major Vessels (Fluoroscopy)', 'thal':'Thalassemia'
    }
    def fmt(k, v):
        maps = {
            'sex':     {0:'Female', 1:'Male'},
            'cp':      {0:'Typical Angina', 1:'Atypical Angina', 2:'Non-anginal Pain', 3:'Asymptomatic'},
            'fbs':     {0:'No', 1:'Yes'},
            'restecg': {0:'Normal', 1:'ST-T Abnormality', 2:'LV Hypertrophy'},
            'exang':   {0:'No', 1:'Yes'},
            'slope':   {0:'Upsloping', 1:'Flat', 2:'Downsloping'},
            'thal':    {0:'Normal', 1:'Fixed Defect', 2:'Reversible Defect', 3:'Unknown'},
        }
        return maps[k].get(int(v), str(v)) if k in maps else str(v)

    story = [
        Paragraph("Daffodil International University", S['uni']),
        Paragraph("Department of Computer Science &amp; Engineering", S['uni']),
        Spacer(1, 8),
        HRFlowable(width="100%", thickness=1, color=colors.HexColor('#1a3a5c')),
        Spacer(1, 10),
        Paragraph("Heart Disease Risk Assessment Report", S['title']),
        Paragraph(f"Generated: {datetime.now().strftime('%d %B %Y, %I:%M %p')}", S['sub']),
        HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#d0dce9')),
        Spacer(1, 16),
        Paragraph(result_text, result_style),
        Paragraph(f"Risk Score: {risk_score:.0%}  |  Risk Level: {label}", S['sub']),
        Spacer(1, 16),
        HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#d0dce9')),
    ]

    # Patient identity block
    if pt_info:
        story.append(Paragraph("Patient Details", S['h2']))
        id_data = [
            ['Patient Name', pt_info.get('name', '—')],
            ['Patient ID',   pt_info.get('id',   '—')],
            ['Contact',      pt_info.get('phone','—')],
            ['Report Date',  datetime.now().strftime('%d %B %Y')],
        ]
        id_tbl = Table(id_data, colWidths=[2*inch, 4*inch])
        id_tbl.setStyle(TableStyle([
            ('FONTNAME',     (0,0), (0,-1), 'Helvetica-Bold'),
            ('FONTSIZE',     (0,0), (-1,-1), 9),
            ('TEXTCOLOR',    (0,0), (0,-1),  colors.HexColor('#1a3a5c')),
            ('ROWBACKGROUNDS',(0,0),(-1,-1), [colors.white, colors.HexColor('#f4f8ff')]),
            ('GRID',         (0,0), (-1,-1), 0.5, colors.HexColor('#d0dce9')),
            ('LEFTPADDING',  (0,0), (-1,-1), 8),
            ('TOPPADDING',   (0,0), (-1,-1), 5),
            ('BOTTOMPADDING',(0,0), (-1,-1), 5),
        ]))
        story.append(id_tbl)
        story.append(Spacer(1, 8))

    story += [
        HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#d0dce9')),
        Paragraph("Clinical Parameters", S['h2']),
    ]

    tdata = [['Parameter', 'Value']]
    for k, v in patient_data.items():
        if k in feature_names:
            tdata.append([feature_names[k], fmt(k, v)])

    tbl = Table(tdata, colWidths=[3.2*inch, 2.8*inch])
    tbl.setStyle(TableStyle([
        ('BACKGROUND',   (0,0), (-1,0),  colors.HexColor('#1a3a5c')),
        ('TEXTCOLOR',    (0,0), (-1,0),  colors.white),
        ('FONTNAME',     (0,0), (-1,0),  'Helvetica-Bold'),
        ('FONTSIZE',     (0,0), (-1,-1), 9),
        ('ROWBACKGROUNDS',(0,1),(-1,-1), [colors.white, colors.HexColor('#f4f8ff')]),
        ('GRID',         (0,0), (-1,-1), 0.5, colors.HexColor('#d0dce9')),
        ('LEFTPADDING',  (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
        ('TOPPADDING',   (0,0), (-1,-1), 5),
        ('BOTTOMPADDING',(0,0), (-1,-1), 5),
    ]))
    story.append(tbl)

    recs_high = [
        "Consult a cardiologist or physician as soon as possible.",
        "Do not ignore symptoms such as chest pain, shortness of breath, or fatigue.",
        "Follow prescribed medications and treatment plans strictly.",
        "Adopt a heart-healthy diet: low sodium, low saturated fat, more vegetables.",
        "Engage in light to moderate exercise only as approved by your doctor.",
        "Monitor blood pressure and cholesterol regularly.",
        "Avoid smoking and limit alcohol intake.",
    ]
    recs_low = [
        "Continue regular health check-ups with your doctor.",
        "Maintain a balanced diet rich in fruits, vegetables, and whole grains.",
        "Stay physically active — at least 150 minutes of moderate exercise per week.",
        "Monitor blood pressure and cholesterol at routine intervals.",
        "Avoid smoking and excessive alcohol consumption.",
        "Manage stress through healthy activities such as exercise or mindfulness.",
    ]
    recs = recs_high if prediction == 1 else recs_low

    story += [
        Spacer(1, 12),
        HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#d0dce9')),
        Paragraph("Recommendations", S['h2']),
    ]
    for r in recs:
        story.append(Paragraph(f"• {r}", S['body']))



    doc.build(story)
    buf.seek(0)
    return buf


# ── Pages ─────────────────────────────────────────────────────────────────────

def page_single(model, scaler):
    st.markdown("""
    <div class="page-header">
        <h2>🫀 Patient Risk Assessment</h2>
        <p>Enter patient clinical parameters to assess heart disease risk.</p>
    </div>""", unsafe_allow_html=True)



    with st.form("prediction_form"):
        st.markdown('<div class="section-title">Patient Information</div>', unsafe_allow_html=True)
        pi1, pi2, pi3 = st.columns(3)
        with pi1:
            pt_name = st.text_input("Patient Name", placeholder="Full name")
        with pi2:
            pt_id = st.text_input("Patient ID", placeholder="e.g. 024222000XXXXX")
        with pi3:
            pt_phone = st.text_input("Contact Number", placeholder="e.g. 01XXXXXXXXX")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown('<div class="section-title">Demographics</div>', unsafe_allow_html=True)
            age = st.number_input("Age (years)", 18, 100, 50)
            sex = st.selectbox("Sex", [1, 0], format_func=lambda x: "Male" if x == 1 else "Female")
            
            st.markdown('<div class="section-title">Cardiac Symptoms</div>', unsafe_allow_html=True)
            cp = st.selectbox("Chest Pain Type", [0,1,2,3],
                format_func=lambda x: ["Typical Angina","Atypical Angina","Non-anginal Pain","Asymptomatic"][x])
            thalach = st.number_input("Max Heart Rate Achieved (bpm)", 60, 220, 150)
            exang = st.selectbox("Exercise-Induced Angina", [0,1], format_func=lambda x: "No" if x==0 else "Yes")
            
            st.markdown('<div class="section-title">Blood Pressure &amp; Sugar</div>', unsafe_allow_html=True)
            trestbps = st.number_input("Resting Blood Pressure (mmHg)", 80, 220, 120)
            fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0,1], format_func=lambda x: "No" if x==0 else "Yes")
            
        with col2:
            st.markdown('<div class="section-title">Cholesterol &amp; ECG</div>', unsafe_allow_html=True)
            chol = st.number_input("Serum Cholesterol (mg/dL)", 100, 600, 240)
            restecg = st.selectbox("Resting ECG Result", [0,1,2],
                format_func=lambda x: ["Normal","ST-T Wave Abnormality","LV Hypertrophy"][x])
            
            st.markdown('<div class="section-title">Exercise Stress Test</div>', unsafe_allow_html=True)
            oldpeak = st.number_input("ST Depression (Exercise vs Rest)", 0.0, 6.0, 1.0, step=0.1)
            slope = st.selectbox("Peak Exercise ST Slope", [0,1,2],
                format_func=lambda x: ["Upsloping","Flat","Downsloping"][x])
            
            st.markdown('<div class="section-title">Advanced Investigations</div>', unsafe_allow_html=True)
            ca = st.selectbox("Major Vessels (0–4, by fluoroscopy)", [0,1,2,3,4])
            thal = st.selectbox("Thalassemia", [0,1,2,3],
                format_func=lambda x: ["Normal","Fixed Defect","Reversible Defect","Unknown"][x])
            
        submitted = st.form_submit_button("Assess Risk", type="primary", use_container_width=True)

    if submitted:
        patient = dict(age=age, sex=sex, cp=cp, trestbps=trestbps, chol=chol,
                       fbs=fbs, restecg=restecg, thalach=thalach, exang=exang,
                       oldpeak=oldpeak, slope=slope, ca=ca, thal=thal)
        pt_info = dict(name=pt_name or "—", id=pt_id or "—", phone=pt_phone or "—")
        pred, score = predict(model, scaler, patient)
        st.session_state['last_result'] = dict(patient=patient, pred=pred, score=score)
        st.session_state['pt_info'] = pt_info
        st.session_state.pop('pdf', None)

    # Results persist across reruns
    if st.session_state.get('last_result'):
        r     = st.session_state['last_result']
        pred  = r['pred']
        score = r['score']
        label, color = risk_label(score)

        if pred == 1:
            st.markdown(f"""
            <div class="result-card result-high">
                <div>
                    <p class="result-title">⚠ High Risk of Heart Disease</p>
                    <p class="result-sub">Risk level: <strong>{label}</strong> &nbsp;·&nbsp;
                    Recommend immediate clinical evaluation.</p>
                </div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-card result-low">
                <div>
                    <p class="result-title">✓ Low Risk of Heart Disease</p>
                    <p class="result-sub">Risk level: <strong>{label}</strong> &nbsp;·&nbsp;
                    Continue routine health monitoring.</p>
                </div>
            </div>""", unsafe_allow_html=True)

        pi = st.session_state.get('pt_info', {})
        if any(v != "—" for v in pi.values()):
            st.caption(f"🧑 **{pi.get('name','—')}**  |  ID: {pi.get('id','—')}  |  📱 {pi.get('phone','—')}")

        fig, ax = plt.subplots(figsize=(6, 0.6))
        fig.patch.set_alpha(0); ax.set_facecolor('none')
        for i, (w, c) in enumerate(zip([0.3,0.2,0.2,0.3], ['#27ae60','#f1c40f','#e67e22','#c0392b'])):
            ax.barh(0, w, left=sum([0.3,0.2,0.2,0.3][:i]), color=c, height=0.4)
        ax.axvline(score, color='#1a1a1a', linewidth=2.5, ymin=0.1, ymax=0.9)
        ax.set_xlim(0,1); ax.axis('off')
        ax.set_title(f"Risk Score: {score:.0%}", fontsize=9, color='#444', pad=4)
        st.pyplot(fig, use_container_width=False); plt.close()

        with st.expander("📋 Clinical Recommendations", expanded=True):
            recs = ([
                "Refer to cardiologist immediately.",
                "ECG, echocardiogram, and stress test advised.",
                "Review and optimise medications (antihypertensives, statins).",
                "Strict dietary modification: low sodium, low saturated fat.",
                "Smoking cessation and alcohol reduction mandatory.",
            ] if pred == 1 else [
                "Schedule routine follow-up in 6–12 months.",
                "Maintain healthy diet and regular physical activity.",
                "Annual lipid panel and blood pressure monitoring.",
                "Patient advised to report any new cardiac symptoms promptly.",
            ])
            for rec in recs:
                st.write(f"• {rec}")

        st.markdown("---")
        col_a, col_b = st.columns([1, 3])
        with col_a:
            if st.button("Generate PDF Report"):
                with st.spinner("Generating…"):
                    buf = generate_pdf(r['patient'], r['pred'], r['score'],
                                       st.session_state.get('pt_info'))
                    if buf:
                        st.session_state['pdf'] = buf.getvalue()
        if st.session_state.get('pdf'):
            with col_b:
                st.download_button(
                    "⬇ Download Report (PDF)",
                    data=st.session_state['pdf'],
                    file_name=f"DIU_HeartRisk_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf"
                )

def page_batch(model, scaler):
    st.markdown("""
    <div class="page-header">
        <h2>📂 Batch Patient Assessment</h2>
        <p>Upload a CSV file to assess risk for multiple patients at once.</p>
    </div>""", unsafe_allow_html=True)

    with st.expander("Required CSV columns"):
        st.code("age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal")
        st.caption("Target/label columns are removed automatically if present.")

    uploaded = st.file_uploader("Upload CSV", type="csv", label_visibility="collapsed")
    if not uploaded:
        return

    df_raw = pd.read_csv(uploaded)
    st.write(f"**{len(df_raw)} records uploaded**")
    st.dataframe(df_raw.head(5), use_container_width=True)

    df = clean_batch_csv(df_raw)
    if df is None:
        return

    if df.isnull().sum().sum() > 0:
        df = df.ffill().bfill()

    if st.button("Run Assessment", type="primary"):
        with st.spinner("Analysing…"):
            scaled = scaler.transform(df)
            probs  = model.predict_proba(scaled)
            scores = probs[:, 1]
            preds  = (scores > RISK_THRESHOLD).astype(int)

        results = df.copy()
        results.insert(0, 'patient_id', range(1, len(results)+1))
        results['risk_score']  = (scores * 100).round(1)
        results['risk_level']  = [risk_label(s)[0] for s in scores]
        results['assessment']  = ['High Risk' if p==1 else 'Low Risk' for p in preds]

        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Patients", len(results))
        c2.metric("High Risk",  int(preds.sum()),
                  f"{preds.mean():.0%} of total")
        c3.metric("Low Risk",   int((~preds.astype(bool)).sum()),
                  f"{1-preds.mean():.0%} of total")

        # Colour rows by assessment
        def row_color(row):
            return ['background-color: #fff0f0' if row['assessment']=='High Risk'
                    else 'background-color: #f0faf4'] * len(row)

        display = results[['patient_id','age','sex','assessment','risk_score','risk_level']]
        st.dataframe(display.style.apply(row_color, axis=1), use_container_width=True)

        # Charts
        col_a, col_b = st.columns(2)
        with col_a:
            fig, ax = plt.subplots(figsize=(4,4))
            counts = pd.Series(preds).map({0:'Low Risk',1:'High Risk'}).value_counts()
            ax.pie(counts, labels=counts.index, autopct='%1.0f%%',
                   colors=['#b8e8c8','#f5c6c6'], startangle=90,
                   wedgeprops={'edgecolor':'white','linewidth':2})
            ax.set_title("Risk Distribution", fontsize=11, color='#1a3a5c', pad=12)
            st.pyplot(fig); plt.close()
        with col_b:
            fig, ax = plt.subplots(figsize=(5,3.5))
            ax.hist(scores, bins=20, color='#1a3a5c', alpha=0.75, edgecolor='white')
            ax.axvline(RISK_THRESHOLD, color='#c0392b', linestyle='--', linewidth=1.5, label='Threshold')
            ax.set_xlabel('Risk Score', fontsize=9)
            ax.set_ylabel('Patients', fontsize=9)
            ax.set_title('Risk Score Distribution', fontsize=11, color='#1a3a5c')
            ax.legend(fontsize=8)
            ax.spines[['top','right']].set_visible(False)
            st.pyplot(fig); plt.close()

        # Download
        st.markdown("---")
        csv = results.to_csv(index=False)
        st.download_button("⬇ Download Results CSV", csv,
                           f"DIU_BatchResults_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                           "text/csv")


def page_insights():
    st.markdown("""
    <div class="page-header">
        <h2>📊 Dataset Insights</h2>
        <p>Statistical overview of the training dataset.</p>
    </div>""", unsafe_allow_html=True)

    try:
        df = pd.read_csv('data/heart_disease.csv')
    except FileNotFoundError:
        st.error("Dataset not found at `data/heart_disease.csv`.")
        return

    # Summary row
    c1, c2, c3, c4 = st.columns(4)
    tc = df['target'].value_counts()
    c1.metric("Total Records",   len(df))
    c2.metric("Features",        len(df.columns)-1)
    c3.metric("With Disease",    int(tc.get(1,0)), f"{tc.get(1,0)/len(df):.0%}")
    c4.metric("Without Disease", int(tc.get(0,0)), f"{tc.get(0,0)/len(df):.0%}")

    st.markdown("---")
    palette = {0: '#4a90d9', 1: '#e05252'}
    p_colors = [palette[0], palette[1]]

    row1a, row1b = st.columns(2)

    with row1a:
        fig, ax = plt.subplots(figsize=(4.5, 4))
        tc.plot(kind='bar', ax=ax, color=p_colors, edgecolor='white', width=0.5)
        ax.set_xticklabels(['No Disease','Heart Disease'], rotation=0, fontsize=9)
        ax.set_ylabel('Patients', fontsize=9)
        ax.set_title('Disease Distribution', fontsize=11, color='#1a3a5c', pad=10)
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig); plt.close()

    with row1b:
        fig, ax = plt.subplots(figsize=(4.5, 4))
        for label, grp in df.groupby('target'):
            ax.hist(grp['age'], bins=18, alpha=0.65, color=palette[label],
                    label='Heart Disease' if label==1 else 'No Disease', edgecolor='white')
        ax.set_xlabel('Age', fontsize=9)
        ax.set_ylabel('Count', fontsize=9)
        ax.set_title('Age Distribution by Status', fontsize=11, color='#1a3a5c', pad=10)
        ax.legend(fontsize=8)
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig); plt.close()

    row2a, row2b = st.columns(2)

    with row2a:
        fig, ax = plt.subplots(figsize=(4.5, 4))
        gd = pd.crosstab(df['sex'], df['target'])
        gd.index = ['Female','Male']
        gd.columns = ['No Disease','Heart Disease']
        gd.plot(kind='bar', ax=ax, color=p_colors, edgecolor='white', width=0.55)
        ax.set_xticklabels(gd.index, rotation=0, fontsize=9)
        ax.set_ylabel('Count', fontsize=9)
        ax.set_title('Disease by Gender', fontsize=11, color='#1a3a5c', pad=10)
        ax.legend(fontsize=8)
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig); plt.close()

    with row2b:
        fig, ax = plt.subplots(figsize=(4.5, 4))
        cp_map = {0:'Typical Angina', 1:'Atypical\nAngina', 2:'Non-anginal\nPain', 3:'Asymptomatic'}
        cd = pd.crosstab(df['cp'], df['target'])
        cd.index = [cp_map[i] for i in cd.index]
        cd.columns = ['No Disease','Heart Disease']
        cd.plot(kind='bar', ax=ax, color=p_colors, edgecolor='white', width=0.55)
        ax.set_xticklabels(cd.index, rotation=20, ha='right', fontsize=8)
        ax.set_ylabel('Count', fontsize=9)
        ax.set_title('Disease by Chest Pain Type', fontsize=11, color='#1a3a5c', pad=10)
        ax.legend(fontsize=8)
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig); plt.close()

    # Correlation heatmap
    st.markdown("---")
    fig, ax = plt.subplots(figsize=(11, 7))
    corr = df.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', ax=ax,
                cmap='coolwarm', center=0, linewidths=0.4,
                annot_kws={'size': 7})
    ax.set_title('Feature Correlation Matrix', fontsize=12, color='#1a3a5c', pad=12)
    st.pyplot(fig); plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs('logs', exist_ok=True)

    # Sidebar
    st.sidebar.markdown("""
    <div class="sidebar-logo">
        <div style="font-size:2rem">🫀</div>
        <div style="font-size:0.95rem;font-weight:700;color:#1a3a5c;margin:4px 0 2px">
            Heart Disease<br>Prediction System
        </div>
        <div class="uni">Daffodil International University</div>
        <div class="dept">Dept. of CSE</div>
    </div>
    """, unsafe_allow_html=True)
    st.sidebar.markdown("---")

    page = st.sidebar.radio("", ["Patient Assessment", "Batch Assessment", "Dataset Insights"],
                            label_visibility="collapsed")

    model, scaler = load_model()
    if model is None:
        st.error("Model not found. Run `python model_training.py` first.")
        return

    if page == "Patient Assessment":
        page_single(model, scaler)
    elif page == "Batch Assessment":
        page_batch(model, scaler)
    elif page == "Dataset Insights":
        page_insights()


if __name__ == "__main__":
    main()
