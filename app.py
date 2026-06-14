from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


st.set_page_config(
    page_title="Student Segment Intelligence",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).parent
DATA_FILE = BASE_DIR / "student_segments_simple.csv"

KEYWORD_COLS = [
    "basketball", "football", "soccer", "softball", "volleyball",
    "swimming", "cheerleading", "baseball", "tennis", "sports",
    "cute", "sex", "sexy", "hot", "kissed", "dance", "band",
    "marching", "music", "rock", "god", "church", "jesus", "bible",
    "hair", "dress", "blonde", "mall", "shopping", "clothes",
    "hollister", "abercrombie", "die", "death", "drunk", "drugs"
]

TOPIC_GROUPS = {
    "Sports": [
        "basketball", "football", "soccer", "softball", "volleyball",
        "swimming", "cheerleading", "baseball", "tennis", "sports"
    ],
    "Appearance": [
        "cute", "sex", "sexy", "hot", "hair", "dress", "blonde", "clothes"
    ],
    "Social & Music": [
        "kissed", "dance", "band", "marching", "music", "rock", "mall", "shopping"
    ],
    "Religion": ["god", "church", "jesus", "bible"],
    "Brands": ["hollister", "abercrombie"],
    "Risk Mentions": ["die", "death", "drunk", "drugs"]
}

SEGMENT_META = {
    0: {
        "name": "Fashion and Brand Group",
        "short": "Fashion & Brands",
        "icon": "🛍️",
        "color": "#7C3AED",
        "description": "Higher interest in clothing, shopping and fashion-brand keywords."
    },
    1: {
        "name": "Sports, Religion and Social Group",
        "short": "Sports & Social",
        "icon": "🏆",
        "color": "#2563EB",
        "description": "Broadly active profiles with sports, social and religion-related mentions."
    },
    2: {
        "name": "Band and Music Group",
        "short": "Band & Music",
        "icon": "🎵",
        "color": "#0891B2",
        "description": "Profiles distinguished by band, marching and music-related keywords."
    },
    3: {
        "name": "Low Profile Activity Group",
        "short": "Low Activity",
        "icon": "🌿",
        "color": "#059669",
        "description": "Lower overall keyword activity compared with the other student segments."
    },
    4: {
        "name": "Appearance and Risk Mention Group",
        "short": "Appearance & Risk",
        "icon": "⚡",
        "color": "#EA580C",
        "description": "Higher appearance, relationship and risk-related keyword mentions."
    }
}

SEGMENT_COLORS = {
    details["name"]: details["color"]
    for details in SEGMENT_META.values()
}

CHART_PALETTE = ["#7C3AED", "#2563EB", "#0891B2", "#059669", "#EA580C"]


def add_custom_css():
    st.markdown(
        """
        <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}

        .stApp {
            background:
                radial-gradient(circle at 92% 4%, rgba(124, 58, 237, 0.10), transparent 24rem),
                radial-gradient(circle at 8% 92%, rgba(37, 99, 235, 0.08), transparent 22rem),
                #F6F8FC;
        }

        .block-container {
            max-width: 1450px;
            padding-top: 1.3rem;
            padding-bottom: 3rem;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #FFFFFF 0%, #F3F5FF 100%);
            border-right: 1px solid #E5E7EB;
        }

        [data-testid="stSidebar"] .block-container {
            padding-top: 1rem;
        }

        .sidebar-brand {
            padding: 1rem;
            border-radius: 18px;
            background: linear-gradient(135deg, #111827 0%, #312E81 100%);
            color: white;
            box-shadow: 0 14px 30px rgba(49, 46, 129, 0.18);
            margin-bottom: 1rem;
        }

        .sidebar-brand-row {
            display: flex;
            gap: 0.75rem;
            align-items: center;
        }

        .sidebar-logo {
            width: 44px;
            height: 44px;
            border-radius: 14px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: rgba(255,255,255,0.14);
            font-size: 1.45rem;
        }

        .sidebar-brand h3 {
            margin: 0;
            color: white;
            font-size: 1.02rem;
        }

        .sidebar-brand p {
            margin: 0.2rem 0 0 0;
            color: #C7D2FE;
            font-size: 0.76rem;
        }

        .hero {
            position: relative;
            overflow: hidden;
            padding: 2rem 2.2rem;
            border-radius: 26px;
            color: white;
            background: linear-gradient(120deg, #111827 0%, #312E81 50%, #6D28D9 100%);
            box-shadow: 0 20px 45px rgba(49, 46, 129, 0.23);
            margin-bottom: 1.5rem;
        }

        .hero::after {
            content: "";
            position: absolute;
            width: 260px;
            height: 260px;
            right: -70px;
            top: -100px;
            border-radius: 50%;
            background: rgba(255,255,255,0.09);
        }

        .hero::before {
            content: "";
            position: absolute;
            width: 150px;
            height: 150px;
            right: 150px;
            bottom: -105px;
            border-radius: 50%;
            background: rgba(255,255,255,0.06);
        }

        .hero-badge {
            display: inline-block;
            padding: 0.38rem 0.8rem;
            border-radius: 999px;
            background: rgba(255,255,255,0.13);
            border: 1px solid rgba(255,255,255,0.20);
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }

        .hero h1 {
            color: white;
            margin: 0.8rem 0 0.4rem 0;
            font-size: clamp(2rem, 4vw, 3.5rem);
            line-height: 1.08;
            max-width: 900px;
        }

        .hero p {
            margin: 0;
            color: #DDD6FE;
            max-width: 850px;
            font-size: 1rem;
            line-height: 1.65;
        }

        .section-heading {
            display: flex;
            justify-content: space-between;
            align-items: end;
            margin: 0.5rem 0 1rem 0;
        }

        .section-heading h2 {
            margin: 0;
            color: #111827;
            font-size: 1.65rem;
        }

        .section-heading p {
            margin: 0.25rem 0 0 0;
            color: #6B7280;
            font-size: 0.92rem;
        }

        .metric-card {
            min-height: 132px;
            padding: 1.15rem 1.2rem;
            border-radius: 20px;
            background: rgba(255,255,255,0.94);
            border: 1px solid #E8EAF2;
            box-shadow: 0 10px 26px rgba(15,23,42,0.055);
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }

        .metric-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 15px 32px rgba(15,23,42,0.09);
        }

        .metric-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .metric-icon {
            width: 42px;
            height: 42px;
            border-radius: 13px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.2rem;
        }

        .metric-label {
            color: #6B7280;
            font-size: 0.79rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            text-transform: uppercase;
        }

        .metric-value {
            color: #111827;
            margin-top: 0.65rem;
            font-size: 1.75rem;
            line-height: 1.05;
            font-weight: 750;
            overflow-wrap: anywhere;
        }

        .metric-note {
            color: #9CA3AF;
            margin-top: 0.4rem;
            font-size: 0.76rem;
        }

        .insight-card {
            height: 100%;
            padding: 1.1rem 1.15rem;
            border-radius: 18px;
            background: white;
            border: 1px solid #E8EAF2;
            box-shadow: 0 8px 20px rgba(15,23,42,0.045);
        }

        .insight-card .eyebrow {
            color: #7C3AED;
            font-size: 0.72rem;
            text-transform: uppercase;
            font-weight: 800;
            letter-spacing: 0.07em;
        }

        .insight-card h4 {
            margin: 0.4rem 0 0.35rem 0;
            color: #111827;
            font-size: 1.03rem;
        }

        .insight-card p {
            margin: 0;
            color: #6B7280;
            line-height: 1.55;
            font-size: 0.84rem;
        }

        .segment-card {
            height: 100%;
            padding: 1rem;
            border-radius: 18px;
            color: #111827;
            background: white;
            border: 1px solid #E8EAF2;
            border-top: 4px solid var(--segment-color);
            box-shadow: 0 8px 20px rgba(15,23,42,0.04);
        }

        .segment-card .segment-icon {
            font-size: 1.4rem;
        }

        .segment-card h4 {
            margin: 0.5rem 0 0.35rem 0;
            font-size: 0.95rem;
        }

        .segment-card p {
            color: #6B7280;
            font-size: 0.78rem;
            line-height: 1.5;
            margin: 0;
        }

        .segment-card .segment-count {
            display: inline-block;
            margin-top: 0.75rem;
            padding: 0.25rem 0.6rem;
            border-radius: 999px;
            background: #F3F4F6;
            color: #374151;
            font-size: 0.72rem;
            font-weight: 700;
        }

        .result-card {
            padding: 1.5rem;
            border-radius: 22px;
            color: white;
            box-shadow: 0 18px 40px rgba(15,23,42,0.16);
            margin: 1rem 0;
        }

        .result-card h3 {
            color: white;
            margin: 0.35rem 0;
        }

        .result-card p {
            margin: 0;
            color: rgba(255,255,255,0.84);
            line-height: 1.55;
        }

        .filter-status {
            padding: 0.75rem 0.85rem;
            border-radius: 14px;
            background: #EEF2FF;
            border: 1px solid #DDE3FF;
            color: #3730A3;
            font-size: 0.8rem;
            font-weight: 700;
            text-align: center;
            margin-top: 0.7rem;
        }

        [data-testid="stPlotlyChart"] {
            border-radius: 20px;
            overflow: hidden;
            background: white;
            border: 1px solid #E8EAF2;
            box-shadow: 0 9px 24px rgba(15,23,42,0.05);
        }

        [data-testid="stDataFrame"] {
            border-radius: 16px;
            overflow: hidden;
            border: 1px solid #E5E7EB;
        }

        .stButton > button,
        .stDownloadButton > button,
        [data-testid="stFormSubmitButton"] > button {
            border-radius: 12px;
            min-height: 42px;
            font-weight: 700;
            border: 0;
            color: white;
            background: linear-gradient(135deg, #4F46E5, #7C3AED);
            box-shadow: 0 8px 18px rgba(79,70,229,0.20);
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover,
        [data-testid="stFormSubmitButton"] > button:hover {
            color: white;
            border: 0;
            transform: translateY(-1px);
        }

        div[data-baseweb="select"] > div,
        div[data-baseweb="base-input"] > div {
            border-radius: 12px;
        }

        div[role="radiogroup"] label {
            padding: 0.45rem 0.5rem;
            border-radius: 10px;
        }

        hr {
            border-color: #E5E7EB;
        }

        @media (max-width: 900px) {
            .hero {
                padding: 1.5rem;
            }
            .metric-card {
                min-height: auto;
            }
        }
        </style>
        """,
        unsafe_allow_html=True
    )


def render_hero():
    st.markdown(
        """
        <div class="hero">
            <span class="hero-badge">Unsupervised Learning • K-Means</span>
            <h1>Student Social Profile Segmentation</h1>
            <p>
                An interactive analytics dashboard that turns social-network keyword
                activity into clear, interpretable student segments for exploration
                and project presentation.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


def section_heading(title, subtitle):
    st.markdown(
        f"""
        <div class="section-heading">
            <div>
                <h2>{title}</h2>
                <p>{subtitle}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def metric_card(label, value, icon, note, color):
    return f"""
    <div class="metric-card">
        <div class="metric-top">
            <div class="metric-label">{label}</div>
            <div class="metric-icon" style="background:{color}18;color:{color};">{icon}</div>
        </div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """


def insight_card(eyebrow, title, text):
    return f"""
    <div class="insight-card">
        <div class="eyebrow">{eyebrow}</div>
        <h4>{title}</h4>
        <p>{text}</p>
    </div>
    """


def segment_card(meta, count=None):
    count_html = ""
    if count is not None:
        count_html = f'<span class="segment-count">{count:,} students</span>'

    return f"""
    <div class="segment-card" style="--segment-color:{meta['color']};">
        <div class="segment-icon">{meta['icon']}</div>
        <h4>{meta['short']}</h4>
        <p>{meta['description']}</p>
        {count_html}
    </div>
    """


def style_chart(fig, title=None, height=410, show_legend=True):
    fig.update_layout(
        title={
            "text": title or "",
            "x": 0.04,
            "xanchor": "left",
            "font": {"size": 18, "color": "#111827"}
        },
        height=height,
        margin=dict(l=36, r=28, t=70 if title else 32, b=36),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Arial, sans-serif", color="#4B5563"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        showlegend=show_legend,
        hoverlabel=dict(bgcolor="white", font_size=13, font_color="#111827")
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor="#E5E7EB",
        tickfont=dict(color="#6B7280")
    )
    fig.update_yaxes(
        gridcolor="#EEF0F5",
        zeroline=False,
        linecolor="#E5E7EB",
        tickfont=dict(color="#6B7280")
    )
    return fig


@st.cache_data
def load_data():
    if not DATA_FILE.exists():
        st.error(
            "student_segments_simple.csv was not found. "
            "Keep it in the same folder as app.py."
        )
        st.stop()

    data = pd.read_csv(DATA_FILE)

    for topic, columns in TOPIC_GROUPS.items():
        data[topic] = data[columns].sum(axis=1)

    return data


@st.cache_resource
def train_cluster_model():
    data = pd.read_csv(DATA_FILE)

    features = (
        data[KEYWORD_COLS]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(np.log1p(features))

    model = KMeans(
        n_clusters=5,
        random_state=42,
        n_init=20
    )
    model.fit(scaled_features)

    return scaler, model


def render_sidebar(data):
    st.sidebar.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-row">
                <div class="sidebar-logo">🎓</div>
                <div>
                    <h3>Segment Intelligence</h3>
                    <p>Student clustering dashboard</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    page_label = st.sidebar.radio(
        "Navigation",
        [
            "🏠  Overview",
            "🧩  Compare Segments",
            "🔎  Keyword Analysis",
            "✨  Try a Student Profile",
            "📋  Data Explorer"
        ],
        label_visibility="collapsed"
    )

    page_map = {
        "🏠  Overview": "Overview",
        "🧩  Compare Segments": "Compare Segments",
        "🔎  Keyword Analysis": "Keyword Analysis",
        "✨  Try a Student Profile": "Try a Student Profile",
        "📋  Data Explorer": "Data Explorer"
    }

    filtered = data.copy()

    if page_map[page_label] != "Try a Student Profile":
        st.sidebar.markdown("---")
        st.sidebar.markdown("### Filters")

        segment_options = ["All segments"] + sorted(data["segment"].dropna().unique())
        selected_segment = st.sidebar.selectbox(
            "Student segment",
            segment_options
        )

        year_options = ["All years"] + [
            int(year) for year in sorted(data["gradyear"].dropna().unique())
        ]
        selected_year = st.sidebar.selectbox(
            "Graduation year",
            year_options
        )

        gender_options = ["All genders"] + sorted(
            data["gender_clean"].dropna().astype(str).unique()
        )
        selected_gender = st.sidebar.selectbox(
            "Gender",
            gender_options
        )

        min_age = float(data["age_clean"].min())
        max_age = float(data["age_clean"].max())
        age_range = st.sidebar.slider(
            "Age range",
            min_value=round(min_age, 1),
            max_value=round(max_age, 1),
            value=(round(min_age, 1), round(max_age, 1)),
            step=0.1
        )

        min_friends = int(data["NumberOffriends"].min())
        max_friends = int(data["NumberOffriends"].max())
        friend_range = st.sidebar.slider(
            "Number of friends",
            min_value=min_friends,
            max_value=max_friends,
            value=(min_friends, max_friends)
        )

        if selected_segment != "All segments":
            filtered = filtered[filtered["segment"] == selected_segment]

        if selected_year != "All years":
            filtered = filtered[filtered["gradyear"] == selected_year]

        if selected_gender != "All genders":
            filtered = filtered[filtered["gender_clean"] == selected_gender]

        filtered = filtered[
            filtered["age_clean"].between(age_range[0], age_range[1])
            & filtered["NumberOffriends"].between(
                friend_range[0], friend_range[1]
            )
        ].copy()

        st.sidebar.markdown(
            f"""
            <div class="filter-status">
                Showing {len(filtered):,} of {len(data):,} students
            </div>
            """,
            unsafe_allow_html=True
        )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Model: K-Means · 5 clusters · 36 keyword features"
    )
    st.sidebar.caption(
        "For learning and project demonstration only."
    )

    return page_map[page_label], filtered


def overview_page(data):
    section_heading(
        "Dashboard Overview",
        "A high-level view of student demographics, network reach and cluster distribution."
    )

    if data.empty:
        st.warning("No students match the selected filters.")
        return

    segment_counts = data["segment"].value_counts()
    largest_segment = segment_counts.index[0]
    largest_share = segment_counts.iloc[0] / len(data) * 100

    metric_values = [
        (
            "Students",
            f"{len(data):,}",
            "👥",
            "Profiles included after filters",
            "#4F46E5"
        ),
        (
            "Average Age",
            f"{data['age_clean'].mean():.2f}",
            "🎂",
            "Mean cleaned age",
            "#0891B2"
        ),
        (
            "Average Friends",
            f"{data['NumberOffriends'].mean():.1f}",
            "🤝",
            "Average network connections",
            "#059669"
        ),
        (
            "Largest Segment",
            largest_segment.replace(" Group", ""),
            "📌",
            f"{largest_share:.1f}% of selected students",
            "#EA580C"
        )
    ]

    columns = st.columns(4)
    for column, values in zip(columns, metric_values):
        with column:
            st.markdown(metric_card(*values), unsafe_allow_html=True)

    st.write("")

    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        count_data = (
            data["segment"]
            .value_counts()
            .rename_axis("segment")
            .reset_index(name="students")
            .sort_values("students")
        )

        fig = px.bar(
            count_data,
            x="students",
            y="segment",
            orientation="h",
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            text="students"
        )
        fig.update_traces(
            textposition="outside",
            cliponaxis=False,
            marker_line_width=0
        )
        fig.update_layout(
            xaxis_title="Number of students",
            yaxis_title="",
            bargap=0.35
        )
        fig = style_chart(
            fig,
            "Student Distribution by Segment",
            height=430,
            show_legend=False
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        gender_data = (
            data["gender_clean"]
            .value_counts()
            .rename_axis("gender")
            .reset_index(name="students")
        )
        gender_labels = {
            "F": "Female",
            "M": "Male",
            "Unknown": "Unknown"
        }
        gender_data["gender"] = gender_data["gender"].map(
            gender_labels
        ).fillna(gender_data["gender"])

        fig = px.pie(
            gender_data,
            names="gender",
            values="students",
            hole=0.62,
            color_discrete_sequence=["#7C3AED", "#2563EB", "#CBD5E1"]
        )
        fig.update_traces(
            textposition="inside",
            textinfo="percent+label",
            marker=dict(line=dict(color="white", width=3))
        )
        fig.add_annotation(
            text=f"<b>{len(data):,}</b><br><span style='font-size:12px'>students</span>",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=20, color="#111827")
        )
        fig = style_chart(
            fig,
            "Gender Composition",
            height=430,
            show_legend=False
        )
        st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2, gap="large")

    with left:
        year_data = (
            data["gradyear"]
            .value_counts()
            .sort_index()
            .rename_axis("graduation_year")
            .reset_index(name="students")
        )

        fig = px.area(
            year_data,
            x="graduation_year",
            y="students",
            markers=True
        )
        fig.update_traces(
            line=dict(color="#4F46E5", width=3),
            fillcolor="rgba(79,70,229,0.13)",
            marker=dict(size=9, color="#7C3AED")
        )
        fig.update_layout(
            xaxis_title="Graduation year",
            yaxis_title="Students"
        )
        fig = style_chart(
            fig,
            "Graduation-Year Trend",
            height=390,
            show_legend=False
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = px.histogram(
            data,
            x="NumberOffriends",
            nbins=38
        )
        fig.update_traces(
            marker_color="#0891B2",
            marker_line_width=0,
            opacity=0.88
        )
        fig.update_layout(
            xaxis_title="Number of friends",
            yaxis_title="Students",
            bargap=0.08
        )
        fig = style_chart(
            fig,
            "Network Reach Distribution",
            height=390,
            show_legend=False
        )
        st.plotly_chart(fig, use_container_width=True)

    topic_means = data[list(TOPIC_GROUPS.keys())].mean().sort_values(
        ascending=False
    )
    leading_topic = topic_means.index[0]

    friends_by_segment = (
        data.groupby("segment")["NumberOffriends"]
        .mean()
        .sort_values(ascending=False)
    )
    most_connected = friends_by_segment.index[0]

    risk_by_segment = (
        data.groupby("segment")["Risk Mentions"]
        .mean()
        .sort_values(ascending=False)
    )
    highest_risk_mentions = risk_by_segment.index[0]

    section_heading(
        "Quick Insights",
        "Automatically calculated observations from the current filtered view."
    )

    insight_columns = st.columns(3)
    with insight_columns[0]:
        st.markdown(
            insight_card(
                "Most active topic",
                leading_topic,
                f"This topic has the highest average mention count "
                f"({topic_means.iloc[0]:.2f}) in the selected data."
            ),
            unsafe_allow_html=True
        )
    with insight_columns[1]:
        st.markdown(
            insight_card(
                "Strongest network reach",
                most_connected.replace(" Group", ""),
                f"This segment has the highest average number of friends "
                f"({friends_by_segment.iloc[0]:.1f})."
            ),
            unsafe_allow_html=True
        )
    with insight_columns[2]:
        st.markdown(
            insight_card(
                "Highest risk-keyword activity",
                highest_risk_mentions.replace(" Group", ""),
                "This segment has the highest average risk-related keyword "
                "mentions. This is a descriptive result, not a diagnosis."
            ),
            unsafe_allow_html=True
        )

    section_heading(
        "Segment Guide",
        "A simple interpretation of the five clusters used in this project."
    )

    card_columns = st.columns(5)
    for cluster, column in zip(range(5), card_columns):
        meta = SEGMENT_META[cluster]
        count = int((data["cluster"] == cluster).sum())
        with column:
            st.markdown(
                segment_card(meta, count),
                unsafe_allow_html=True
            )


def compare_segments_page(data):
    section_heading(
        "Compare Student Segments",
        "Explore how topic activity and demographic characteristics differ across clusters."
    )

    if data.empty:
        st.warning("No students match the selected filters.")
        return

    topic_columns = list(TOPIC_GROUPS.keys())
    topic_average = (
        data.groupby("segment")[topic_columns]
        .mean()
        .round(2)
    )

    long_data = (
        topic_average
        .reset_index()
        .melt(
            id_vars="segment",
            var_name="topic",
            value_name="average_mentions"
        )
    )

    fig = px.bar(
        long_data,
        x="topic",
        y="average_mentions",
        color="segment",
        barmode="group",
        color_discrete_map=SEGMENT_COLORS
    )
    fig.update_layout(
        xaxis_title="Topic category",
        yaxis_title="Average mentions",
        bargap=0.22,
        bargroupgap=0.06
    )
    fig = style_chart(
        fig,
        "Average Topic Activity by Segment",
        height=480,
        show_legend=True
    )
    st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns([1.08, 0.92], gap="large")

    with left:
        fig = go.Figure(
            data=go.Heatmap(
                z=topic_average.values,
                x=topic_average.columns,
                y=[name.replace(" Group", "") for name in topic_average.index],
                colorscale=[
                    [0.0, "#F5F3FF"],
                    [0.35, "#C4B5FD"],
                    [0.70, "#7C3AED"],
                    [1.0, "#312E81"]
                ],
                text=np.round(topic_average.values, 2),
                texttemplate="%{text}",
                colorbar=dict(title="Average"),
                hovertemplate=(
                    "Segment: %{y}<br>"
                    "Topic: %{x}<br>"
                    "Average: %{z:.2f}<extra></extra>"
                )
            )
        )
        fig = style_chart(
            fig,
            "Topic Profile Heatmap",
            height=470,
            show_legend=False
        )
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, use_container_width=True)

    with right:
        radar_segment = st.selectbox(
            "Choose a segment for radar view",
            options=topic_average.index.tolist()
        )

        radar_values = topic_average.loc[radar_segment].tolist()
        radar_categories = topic_columns
        radar_values_closed = radar_values + [radar_values[0]]
        radar_categories_closed = radar_categories + [radar_categories[0]]

        radar_color = SEGMENT_COLORS.get(radar_segment, "#7C3AED")

        fig = go.Figure()
        fig.add_trace(
            go.Scatterpolar(
                r=radar_values_closed,
                theta=radar_categories_closed,
                fill="toself",
                line=dict(color=radar_color, width=3),
                fillcolor=f"rgba{tuple(int(radar_color[i:i+2], 16) for i in (1, 3, 5)) + (0.18,)}",
                name=radar_segment
            )
        )
        fig.update_layout(
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(
                    visible=True,
                    gridcolor="#E5E7EB",
                    linecolor="#E5E7EB"
                ),
                angularaxis=dict(gridcolor="#E5E7EB")
            )
        )
        fig = style_chart(
            fig,
            "Selected Segment Radar Profile",
            height=470,
            show_legend=False
        )
        st.plotly_chart(fig, use_container_width=True)

    section_heading(
        "Segment Summary Table",
        "Demographic and network statistics calculated for each student group."
    )

    summary = (
        data.groupby("segment")
        .agg(
            Students=("cluster", "size"),
            Average_Age=("age_clean", "mean"),
            Average_Friends=("NumberOffriends", "mean"),
            Female_Percent=(
                "gender_clean",
                lambda values: (values == "F").mean() * 100
            ),
            Male_Percent=(
                "gender_clean",
                lambda values: (values == "M").mean() * 100
            )
        )
        .round(2)
        .reset_index()
        .rename(columns={"segment": "Segment"})
    )

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )


def keyword_analysis_page(data):
    section_heading(
        "Keyword Analysis",
        "Identify the most common and most distinctive words for each student segment."
    )

    if data.empty:
        st.warning("No students match the selected filters.")
        return

    controls_left, controls_right = st.columns([0.72, 0.28])
    with controls_left:
        selected_segment = st.selectbox(
            "Student segment",
            sorted(data["segment"].unique())
        )
    with controls_right:
        top_n = st.slider(
            "Keywords shown",
            min_value=5,
            max_value=20,
            value=10
        )

    segment_data = data[data["segment"] == selected_segment]
    segment_color = SEGMENT_COLORS.get(selected_segment, "#7C3AED")

    keyword_mean = (
        segment_data[KEYWORD_COLS]
        .mean()
        .sort_values(ascending=False)
        .head(top_n)
        .rename_axis("keyword")
        .reset_index(name="average_mentions")
    )

    overall_mean = data[KEYWORD_COLS].mean().replace(0, np.nan)
    selected_mean = segment_data[KEYWORD_COLS].mean()
    keyword_lift = (
        selected_mean / overall_mean
    ).replace([np.inf, -np.inf], np.nan).dropna()

    lift_data = (
        keyword_lift
        .sort_values(ascending=False)
        .head(top_n)
        .rename_axis("keyword")
        .reset_index(name="lift")
    )

    left, right = st.columns(2, gap="large")

    with left:
        fig = px.bar(
            keyword_mean.sort_values("average_mentions"),
            x="average_mentions",
            y="keyword",
            orientation="h",
            text_auto=".2f"
        )
        fig.update_traces(
            marker_color=segment_color,
            marker_line_width=0
        )
        fig.update_layout(
            xaxis_title="Average mentions",
            yaxis_title=""
        )
        fig = style_chart(
            fig,
            "Most Frequently Mentioned Keywords",
            height=500,
            show_legend=False
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = px.bar(
            lift_data.sort_values("lift"),
            x="lift",
            y="keyword",
            orientation="h",
            text_auto=".2f"
        )
        fig.update_traces(
            marker_color="#0891B2",
            marker_line_width=0
        )
        fig.add_vline(
            x=1,
            line_dash="dash",
            line_color="#6B7280",
            annotation_text="Overall average"
        )
        fig.update_layout(
            xaxis_title="Lift compared with selected population",
            yaxis_title=""
        )
        fig = style_chart(
            fig,
            "Most Distinctive Keywords",
            height=500,
            show_legend=False
        )
        st.plotly_chart(fig, use_container_width=True)

    selected_cluster = int(segment_data["cluster"].mode().iloc[0])
    meta = SEGMENT_META[selected_cluster]

    st.markdown(
        f"""
        <div class="result-card" style="background:linear-gradient(135deg,{meta['color']},#111827);">
            <div style="font-size:1.7rem;">{meta['icon']}</div>
            <h3>{meta['name']}</h3>
            <p>{meta['description']} A lift above 1 means a keyword appears
            more often in this segment than in the overall selected data.</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def prediction_page():
    section_heading(
        "Try a Student Profile",
        "Enter profile-keyword counts and assign the profile to the nearest K-Means cluster."
    )

    st.info(
        "This tool demonstrates how the clustering model behaves. "
        "It must not be used to judge, diagnose or make decisions about a student."
    )

    values = {}

    with st.form("student_profile_form"):
        for topic, columns in TOPIC_GROUPS.items():
            with st.expander(f"{topic} keywords", expanded=False):
                input_columns = st.columns(3)
                for index, keyword in enumerate(columns):
                    values[keyword] = input_columns[index % 3].number_input(
                        keyword.title(),
                        min_value=0,
                        max_value=100,
                        value=0,
                        step=1,
                        key=f"input_{keyword}"
                    )

        submitted = st.form_submit_button(
            "✨ Find the closest student segment",
            use_container_width=True
        )

    if not submitted:
        return

    scaler, model = train_cluster_model()

    input_data = pd.DataFrame(
        [[values[column] for column in KEYWORD_COLS]],
        columns=KEYWORD_COLS
    )

    scaled_input = scaler.transform(np.log1p(input_data))
    predicted_cluster = int(model.predict(scaled_input)[0])
    meta = SEGMENT_META[predicted_cluster]

    st.markdown(
        f"""
        <div class="result-card" style="background:linear-gradient(135deg,{meta['color']},#111827);">
            <div style="font-size:2rem;">{meta['icon']}</div>
            <div style="font-size:0.76rem;text-transform:uppercase;font-weight:800;letter-spacing:0.08em;opacity:0.78;">
                Predicted cluster {predicted_cluster}
            </div>
            <h3>{meta['name']}</h3>
            <p>{meta['description']}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    entered = input_data.iloc[0]
    entered = entered[entered > 0].sort_values(ascending=False)

    if entered.empty:
        st.info(
            "All entered counts are zero. The profile is therefore closest "
            "to the low-activity segment."
        )
        return

    entered_data = (
        entered.rename_axis("keyword")
        .reset_index(name="mentions")
    )

    fig = px.bar(
        entered_data,
        x="keyword",
        y="mentions",
        text="mentions"
    )
    fig.update_traces(
        marker_color=meta["color"],
        marker_line_width=0
    )
    fig.update_layout(
        xaxis_title="Keyword",
        yaxis_title="Entered mentions"
    )
    fig = style_chart(
        fig,
        "Entered Profile Activity",
        height=400,
        show_legend=False
    )
    st.plotly_chart(fig, use_container_width=True)


def data_explorer_page(data):
    section_heading(
        "Data Explorer",
        "Review filtered student records and export the selection as a CSV file."
    )

    if data.empty:
        st.warning("No students match the selected filters.")
        return

    missing_values = int(data.isna().sum().sum())
    duplicate_rows = int(data.duplicated().sum())

    metric_columns = st.columns(4)
    data_metrics = [
        ("Rows", f"{len(data):,}", "📄", "Filtered student records", "#4F46E5"),
        ("Columns", f"{data.shape[1]:,}", "🧱", "Available fields", "#0891B2"),
        ("Missing Values", f"{missing_values:,}", "🔍", "Across filtered data", "#EA580C"),
        ("Duplicate Rows", f"{duplicate_rows:,}", "🗂️", "Exact duplicate records", "#059669")
    ]

    for column, values in zip(metric_columns, data_metrics):
        with column:
            st.markdown(metric_card(*values), unsafe_allow_html=True)

    st.write("")

    default_columns = [
        "gradyear",
        "gender_clean",
        "age_clean",
        "NumberOffriends",
        "cluster",
        "segment"
    ]

    selected_columns = st.multiselect(
        "Columns to display",
        options=data.columns.tolist(),
        default=default_columns
    )

    if not selected_columns:
        st.info("Select at least one column to display.")
        return

    st.dataframe(
        data[selected_columns],
        use_container_width=True,
        height=520,
        hide_index=True
    )

    csv_data = data[selected_columns].to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇ Download filtered data",
        data=csv_data,
        file_name="filtered_student_segments.csv",
        mime="text/csv",
        use_container_width=True
    )


add_custom_css()
data = load_data()
page, filtered_data = render_sidebar(data)

render_hero()

if page == "Overview":
    overview_page(filtered_data)
elif page == "Compare Segments":
    compare_segments_page(filtered_data)
elif page == "Keyword Analysis":
    keyword_analysis_page(filtered_data)
elif page == "Try a Student Profile":
    prediction_page()
elif page == "Data Explorer":
    data_explorer_page(filtered_data)
