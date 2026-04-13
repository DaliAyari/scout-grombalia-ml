import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Scout Grombalia — Prédiction Budget",
    page_icon="🏕️",
    layout="wide"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .block-container { padding-top: 2rem; }
    .stButton>button {
        background-color: #1A5C38 !important;
        color: white !important;
        font-size: 18px !important;
        font-weight: bold !important;
        border-radius: 10px !important;
        padding: 14px !important;
        border: none !important;
    }
    .stButton>button:hover {
        background-color: #2E7D52 !important;
    }
    h1 { color: #1A5C38; }
    h2 { color: #2E7D52; }
    h3 { color: #2C3E50; }
    .result-box {
        background-color: #E8F5EE;
        border-left: 6px solid #1A5C38;
        border-radius: 8px;
        padding: 20px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# ── Load & prepare data ───────────────────────────────────────────────────────
@st.cache_data
def load_data():
    xl            = pd.read_excel('scout_db_export.xlsx', sheet_name=None)
    fact_expenses = xl['fact_expenses']
    fact_activity = xl['fact_activity']
    dim_activity  = xl['dim_activity_type']

    fa_agg = fact_activity.groupby('fk_activity_type').agg(
        avg_participants       = ('number_participant',             'mean'),
        avg_nb_chefs           = ('nb_chefs',                      'mean'),
        avg_duration           = ('duration_days',                 'mean'),
        avg_participation_rate = ('participation_rate',            'mean'),
        avg_satisfaction       = ('participant_satisfaction_score','mean'),
        total_camps            = ('number_of_camps',               'sum'),
        total_trips            = ('number_of_trips',               'sum'),
        school_holidays        = ('school_holidays',               'max'),
        ramadan_period         = ('ramadan_period',                'max'),
    ).reset_index()

    df = fact_expenses.merge(
        dim_activity[['PK_Activity_type', 'Activity_Type',
                      'Activity_Category', 'Level']],
        left_on='fk_activity_type', right_on='PK_Activity_type', how='left'
    )
    df = df.merge(fa_agg, on='fk_activity_type', how='left')
    df['effective_budget'] = df[['budget_allocate_dt',
                                  'cout_actual_dt']].max(axis=1)
    df = df[df['effective_budget'] > 0].copy()

    num_cols = ['avg_participants', 'avg_nb_chefs', 'avg_duration',
                'avg_participation_rate', 'avg_satisfaction',
                'total_camps', 'total_trips']
    for c in num_cols:
        df[c] = df[c].fillna(df[c].median())
    df['school_holidays'] = df['school_holidays'].fillna(False).astype(int)
    df['ramadan_period']  = df['ramadan_period'].fillna(False).astype(int)

    return df

@st.cache_resource
def train_models(_df):
    df       = _df.copy()
    le_cat   = LabelEncoder()
    le_level = LabelEncoder()
    df['Activity_Category_enc'] = le_cat.fit_transform(
        df['Activity_Category'].astype(str))
    df['Level_enc'] = le_level.fit_transform(df['Level'].astype(str))

    features = [
        'Activity_Category_enc', 'Level_enc',
        'avg_participants', 'avg_nb_chefs', 'avg_duration',
        'avg_participation_rate', 'avg_satisfaction',
        'total_camps', 'total_trips',
        'school_holidays', 'ramadan_period',
        'transport_dt', 'nourriture_dt', 'equipement_dt', 'orga_dt'
    ]
    X = df[features]
    y = df['effective_budget']
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X)

    # Ridge Regression
    ridge_cv = GridSearchCV(
        Ridge(), {'alpha': [0.01, 0.1, 1, 10, 100, 1000]},
        cv=kf, scoring='r2'
    )
    ridge_cv.fit(X_sc, y)
    ridge = ridge_cv.best_estimator_

    # Random Forest
    rf = RandomForestRegressor(
        n_estimators=200, max_depth=None,
        min_samples_split=5, random_state=42
    )
    rf.fit(X, y)

    # Test metrics
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)
    ridge.fit(X_train_sc, y_train)
    rf.fit(X_train, y_train)

    y_pred_ridge = ridge.predict(X_test_sc)
    y_pred_rf    = rf.predict(X_test)

    metrics = {
        'ridge': {
            'r2'   : round(r2_score(y_test, y_pred_ridge), 4),
            'rmse' : round(np.sqrt(mean_squared_error(y_test, y_pred_ridge)), 0),
            'mae'  : round(mean_absolute_error(y_test, y_pred_ridge), 0),
            'alpha': ridge_cv.best_params_['alpha']
        },
        'rf': {
            'r2'   : round(r2_score(y_test, y_pred_rf), 4),
            'rmse' : round(np.sqrt(mean_squared_error(y_test, y_pred_rf)), 0),
            'mae'  : round(mean_absolute_error(y_test, y_pred_rf), 0),
        }
    }

    # Retrain on full data for predictions
    ridge_cv.fit(X_sc, y)
    ridge_full = ridge_cv.best_estimator_
    rf_full = RandomForestRegressor(
        n_estimators=200, max_depth=None,
        min_samples_split=5, random_state=42)
    rf_full.fit(X, y)
    scaler_full = StandardScaler()
    scaler_full.fit(X)

    return ridge_full, rf_full, scaler_full, le_cat, le_level, features, metrics

# ── Load ──────────────────────────────────────────────────────────────────────
with st.spinner('Chargement et entraînement des modèles...'):
    df     = load_data()
    ridge, rf, scaler, le_cat, le_level, features, metrics = train_models(df)

categories = sorted(le_cat.classes_.tolist())
levels     = sorted(le_level.classes_.tolist())

# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style='background: linear-gradient(135deg, #1A5C38, #2E7D52);
     padding: 30px; border-radius: 12px; margin-bottom: 20px;'>
    <h1 style='color: white; margin:0; font-size: 32px;'>
        🏕️ Scout Grombalia Tunisia
    </h1>
    <p style='color: #E8F5EE; margin:8px 0 0 0; font-size: 16px;'>
        Application ML — Prédiction des Budgets d'Activités Scoutes
    </p>
</div>
""", unsafe_allow_html=True)

# ── KPI Banner ────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)
k1.metric("📊 Ridge — R²",    str(metrics['ridge']['r2']),
          help="Coefficient de détermination — test set")
k2.metric("📉 Ridge — MAE",   f"{metrics['ridge']['mae']:,.0f} TND",
          help="Erreur absolue moyenne")
k3.metric("🌲 Random Forest — R²",  str(metrics['rf']['r2']),
          help="Coefficient de détermination — test set")
k4.metric("📉 RF — MAE",      f"{metrics['rf']['mae']:,.0f} TND",
          help="Erreur absolue moyenne")

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# INPUT FORM
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("📋 Renseigner les caractéristiques de l'activité")

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### 🎯 Activité")
    category        = st.selectbox("Catégorie d'activité", categories)
    level           = st.selectbox("Niveau", levels)
    participants    = st.slider("Nombre de participants",    5,  100, 25)
    nb_chefs        = st.slider("Nombre de chefs",           1,   10,  3)
    duration        = st.slider("Durée (jours)",             1,   14,  1)
    participation_r = st.slider("Taux de participation (%)", 30, 100, 70)
    satisfaction    = st.slider("Score de satisfaction",     50, 100, 75)

with col2:
    st.markdown("#### 📦 Volume & Contexte")
    total_camps = st.number_input("Nombre de camps",   0, 50,    0, step=1)
    total_trips = st.number_input("Nombre de sorties", 0, 20,    0, step=1)
    school_hol  = st.checkbox("🎓 Pendant les vacances scolaires")
    ramadan     = st.checkbox("🌙 Pendant le Ramadan")

    st.markdown("#### 💸 Coûts estimés (TND)")
    transport_dt  = st.number_input("🚌 Transport",     0, 20000, 0, step=100)
    nourriture_dt = st.number_input("🍽️ Nourriture",   0, 20000, 0, step=100)
    equipement_dt = st.number_input("🏕️ Équipement",   0, 20000, 0, step=100)
    orga_dt       = st.number_input("📋 Organisation",  0,  5000, 0, step=100)

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# PREDICT BUTTON
# ══════════════════════════════════════════════════════════════════════════════
predict = st.button("🔮  Prédire le Budget de l'Activité",
                    use_container_width=True)

if predict:
    cat_enc   = le_cat.transform([category])[0]
    level_enc = le_level.transform([level])[0]

    input_arr = np.array([[
        cat_enc, level_enc,
        participants, nb_chefs, duration,
        participation_r, satisfaction,
        total_camps, total_trips,
        int(school_hol), int(ramadan),
        transport_dt, nourriture_dt, equipement_dt, orga_dt
    ]])

    pred_ridge = max(0, ridge.predict(scaler.transform(input_arr))[0])
    pred_rf    = max(0, rf.predict(input_arr)[0])
    pred_avg   = (pred_ridge + pred_rf) / 2

    # ── Result cards ──────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("💰 Résultats de Prédiction")

    r1, r2, r3 = st.columns(3)
    r1.metric("Ridge Regression",     f"{pred_ridge:,.0f} TND",
              delta=f"R²={metrics['ridge']['r2']}")
    r2.metric("Random Forest",        f"{pred_rf:,.0f} TND",
              delta=f"R²={metrics['rf']['r2']}")
    r3.metric("💡 Budget Recommandé", f"{pred_avg:,.0f} TND",
              delta="Moyenne des 2 modèles")

    # ── Alert based on budget level ───────────────────────────────────────────
    if pred_avg < 2000:
        st.success(
            f"✅ Activité à **faible budget** — "
            f"Budget estimé : **{pred_avg:,.0f} TND**")
    elif pred_avg < 8000:
        st.warning(
            f"⚠️ Activité à **budget moyen** — "
            f"Budget estimé : **{pred_avg:,.0f} TND**")
    else:
        st.error(
            f"🔴 Activité à **grand budget** — "
            f"Budget estimé : **{pred_avg:,.0f} TND** — Prévoir une marge de sécurité")

    # ── Bar chart ─────────────────────────────────────────────────────────────
    st.markdown("#### 📊 Comparaison Visuelle")
    fig, ax = plt.subplots(figsize=(8, 3))
    models  = ['Ridge\nRegression', 'Random\nForest', 'Budget\nRecommandé']
    values  = [pred_ridge, pred_rf, pred_avg]
    colors  = ['#2E7D52', '#E67E22', '#1A5C38']
    bars    = ax.bar(models, values, color=colors, edgecolor='white', width=0.45)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(values) * 0.015,
                f'{val:,.0f} TND',
                ha='center', fontweight='bold', fontsize=11, color='#2C3E50')
    ax.set_ylabel('Budget Prédit (TND)', fontsize=11)
    ax.set_title(f'Prédiction — {category}  |  Niveau : {level}',
                 fontsize=12, fontweight='bold', color='#1A5C38')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_facecolor('#f8fdf9')
    fig.patch.set_facecolor('#f8fdf9')
    plt.tight_layout()
    st.pyplot(fig)

    # ── Summary table ─────────────────────────────────────────────────────────
    st.markdown("#### 📋 Récapitulatif")
    summary = pd.DataFrame({
        'Modèle'       : ['Ridge Regression', 'Random Forest', '💡 Budget Recommandé'],
        'Prédiction'   : [f"{pred_ridge:,.0f} TND",
                          f"{pred_rf:,.0f} TND",
                          f"{pred_avg:,.0f} TND"],
        'R² (test)'    : [metrics['ridge']['r2'], metrics['rf']['r2'], '—'],
        'MAE (TND)'    : [f"{metrics['ridge']['mae']:,.0f}",
                          f"{metrics['rf']['mae']:,.0f}", '—'],
    })
    st.dataframe(summary, use_container_width=True, hide_index=True)

    st.info(
        "💡 **Interprétation :** Le budget recommandé est la moyenne des deux modèles. "
        "Ridge Regression (R²=0.54) est plus précis sur les activités à budget moyen. "
        "Random Forest (R²=0.44) est plus robuste sur les activités à grand budget "
        "comme les مخيمات grâce à son mécanisme d'ensemble de 200 arbres."
    )

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center><small style='color:#888;'>"
    "🏕️ Scout Grombalia Tunisia — Projet Machine Learning | "
    "Responsable Financier | Ridge Regression & Random Forest"
    "</small></center>",
    unsafe_allow_html=True
)
