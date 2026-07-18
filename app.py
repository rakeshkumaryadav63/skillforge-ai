"""
SkillForge AI — Main Application
==================================
AI-powered Career Learning Companion

Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import json
import os
import sys

# ─────────────────────────────────────────────────────────────────
# PAGE CONFIG (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SkillForge AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────
# LOAD MODULES
# ─────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from recommender import SkillForgeRecommender, ProjectRecommender
from skill_analysis import load_career_roles, analyze_skill_gap, compare_all_roles
from roadmap import generate_roadmap

# ─────────────────────────────────────────────────────────────────
# GLOBAL CSS — Dark Pro Theme
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    color: #E2E8F0;
}

.main { background: #0A0E1A; }
.stApp { background: linear-gradient(135deg, #0A0E1A 0%, #0F172A 100%); }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1424 0%, #111827 100%);
    border-right: 1px solid #1E2A3A;
}
section[data-testid="stSidebar"] .stMarkdown { color: #94A3B8; }

/* ── Hero banner ── */
.hero-banner {
    background: linear-gradient(135deg, #1E3A5F 0%, #0F2744 50%, #1A1040 100%);
    border: 1px solid #2A4A7F;
    border-radius: 20px;
    padding: 3rem 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -20%;
    width: 400px;
    height: 400px;
    background: radial-gradient(circle, rgba(99,102,241,0.15) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #60A5FA, #A78BFA, #F472B6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    line-height: 1.2;
}
.hero-subtitle {
    font-size: 1.1rem;
    color: #94A3B8;
    margin-top: 0.75rem;
    font-weight: 400;
}
.hero-badge {
    display: inline-block;
    background: rgba(99,102,241,0.2);
    border: 1px solid rgba(99,102,241,0.4);
    color: #A78BFA;
    padding: 0.25rem 0.75rem;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 600;
    margin-bottom: 1rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

/* ── Metric cards ── */
.metric-card {
    background: linear-gradient(135deg, #1A2744, #0F172A);
    border: 1px solid #2A3A5A;
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    transition: all 0.3s;
}
.metric-card:hover { border-color: #4F7DD9; transform: translateY(-2px); }
.metric-value {
    font-size: 2.2rem;
    font-weight: 800;
    color: #60A5FA;
}
.metric-label {
    font-size: 0.85rem;
    color: #64748B;
    margin-top: 0.25rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* ── Section headers ── */
.section-header {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin: 2rem 0 1.25rem 0;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid #1E2A3A;
}
.section-title {
    font-size: 1.4rem;
    font-weight: 700;
    color: #E2E8F0;
    margin: 0;
}
.section-icon {
    font-size: 1.5rem;
}

/* ── Course cards ── */
.course-card {
    background: #111827;
    border: 1px solid #1E2A3A;
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    transition: all 0.25s;
    position: relative;
}
.course-card:hover {
    border-color: #3B5EBF;
    box-shadow: 0 8px 30px rgba(59,94,191,0.15);
    transform: translateY(-2px);
}
.course-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #E2E8F0;
    margin: 0 0 0.4rem 0;
}
.course-platform {
    font-size: 0.8rem;
    color: #60A5FA;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.course-meta {
    display: flex;
    gap: 0.75rem;
    margin-top: 0.75rem;
    flex-wrap: wrap;
}
.badge {
    padding: 0.2rem 0.6rem;
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 600;
}
.badge-beginner { background: rgba(52,211,153,0.15); color: #34D399; border: 1px solid rgba(52,211,153,0.3); }
.badge-intermediate { background: rgba(251,191,36,0.15); color: #FBB924; border: 1px solid rgba(251,191,36,0.3); }
.badge-advanced { background: rgba(239,68,68,0.15); color: #EF4444; border: 1px solid rgba(239,68,68,0.3); }
.badge-score { background: rgba(99,102,241,0.15); color: #818CF8; border: 1px solid rgba(99,102,241,0.3); }
.badge-duration { background: rgba(148,163,184,0.1); color: #94A3B8; border: 1px solid rgba(148,163,184,0.2); }

/* ── Score ring ── */
.score-ring {
    width: 90px;
    height: 90px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.4rem;
    font-weight: 800;
    margin: 0 auto 0.5rem auto;
}

/* ── Skill pills ── */
.skill-pill-green {
    display: inline-block;
    background: rgba(52,211,153,0.15);
    border: 1px solid rgba(52,211,153,0.3);
    color: #34D399;
    padding: 0.25rem 0.6rem;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 500;
    margin: 0.2rem;
}
.skill-pill-red {
    display: inline-block;
    background: rgba(239,68,68,0.15);
    border: 1px solid rgba(239,68,68,0.3);
    color: #EF4444;
    padding: 0.25rem 0.6rem;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 500;
    margin: 0.2rem;
}

/* ── Roadmap steps ── */
.roadmap-phase {
    background: #111827;
    border: 1px solid #1E2A3A;
    border-radius: 16px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
}
.roadmap-phase-title {
    font-size: 1rem;
    font-weight: 700;
    color: #A78BFA;
    margin-bottom: 0.75rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid #1E2A3A;
}
.roadmap-skill-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.5rem 0;
    border-bottom: 1px solid #0F172A;
}
.roadmap-skill-name { font-weight: 600; color: #E2E8F0; }
.roadmap-skill-meta { font-size: 0.78rem; color: #64748B; }

/* ── Career role cards ── */
.role-card {
    background: #111827;
    border: 1px solid #1E2A3A;
    border-radius: 16px;
    padding: 1.25rem;
    margin-bottom: 0.75rem;
    cursor: pointer;
    transition: all 0.25s;
}
.role-card:hover {
    border-color: #3B5EBF;
    background: #151F35;
}
.role-card.best-match {
    border-color: #6366F1;
    background: linear-gradient(135deg, #1A1F40, #111827);
}

/* ── Project cards ── */
.project-card {
    background: #111827;
    border: 1px solid #1E2A3A;
    border-radius: 16px;
    padding: 1.25rem;
    margin-bottom: 0.75rem;
    transition: all 0.25s;
}
.project-card:hover { border-color: #3B5EBF; }

/* ── Progress bar ── */
.progress-bar-container {
    background: #1E2A3A;
    border-radius: 10px;
    height: 10px;
    overflow: hidden;
    margin: 0.5rem 0;
}
.progress-bar-fill {
    height: 100%;
    border-radius: 10px;
    transition: width 0.8s ease;
}

/* ── Chatbot ── */
.chat-bubble-user {
    background: rgba(99,102,241,0.2);
    border: 1px solid rgba(99,102,241,0.3);
    border-radius: 16px 16px 4px 16px;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0;
    color: #E2E8F0;
    max-width: 80%;
    margin-left: auto;
}
.chat-bubble-ai {
    background: #1A2234;
    border: 1px solid #2A3A5A;
    border-radius: 16px 16px 16px 4px;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0;
    color: #E2E8F0;
    max-width: 85%;
}

/* ── Inputs ── */
.stTextInput > div > div > input, .stTextArea > div > div > textarea {
    background: #111827 !important;
    border: 1px solid #2A3A5A !important;
    color: #E2E8F0 !important;
    border-radius: 10px !important;
}
.stMultiSelect > div, .stSelectbox > div {
    background: #111827 !important;
    border: 1px solid #2A3A5A !important;
    border-radius: 10px !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #3B5EBF, #6366F1) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.6rem 1.5rem !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    transition: all 0.25s !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(99,102,241,0.4) !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: #0D1424;
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #64748B;
    border-radius: 8px;
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    background: #1E2A3A !important;
    color: #60A5FA !important;
}

/* ── Dividers ── */
hr { border-color: #1E2A3A !important; }

/* ── Alert boxes ── */
.stSuccess, .stInfo, .stWarning { border-radius: 12px !important; }

/* ── Hide Streamlit branding ── */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
.stDeployButton { display: none; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# CACHED RESOURCE LOADING
# ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_recommender():
    rec = SkillForgeRecommender()
    if os.path.exists("models/similarity.pkl"):
        rec.load("models/")
    else:
        rec.fit("data/courses.csv")
        rec.save("models/")
    return rec


@st.cache_resource
def load_project_recommender():
    if os.path.exists("models/projects.pkl"):
        return ProjectRecommender.load("models/")
    pr = ProjectRecommender()
    pr.fit("data/projects.csv")
    pr.save("models/")
    return pr


@st.cache_data
def load_career_data():
    return load_career_roles("data/career_roles.json")


# ─────────────────────────────────────────────────────────────────
# UI HELPER COMPONENTS
# ─────────────────────────────────────────────────────────────────
def difficulty_badge(level: str) -> str:
    cls = f"badge-{level.lower()}" if level.lower() in ["beginner", "intermediate", "advanced"] else "badge-score"
    return f'<span class="badge {cls}">{level}</span>'


def score_badge(score: float) -> str:
    return f'<span class="badge badge-score">⚡ {score}% match</span>'


def render_course_card(row, idx: int):
    """Render a styled course card."""
    rating_stars = "⭐" * int(round(float(row.get("rating", 4.5))))
    score = row.get("match_score", 0)
    diff = str(row.get("difficulty", ""))
    platform = str(row.get("platform", ""))
    duration = str(row.get("duration", ""))
    title = str(row.get("title", ""))
    url = str(row.get("url", "#"))

    st.markdown(f"""
    <div class="course-card">
        <div style="display:flex; justify-content:space-between; align-items:flex-start;">
            <div style="flex:1">
                <div class="course-platform">{platform}</div>
                <div class="course-title">{title}</div>
                <div style="margin-top:0.4rem; color:#94A3B8; font-size:0.85rem;">
                    {rating_stars} {row.get('rating', 4.5)} · {row.get('category', '')}
                </div>
            </div>
            <div style="text-align:right; min-width:80px;">
                <div style="font-size:1.5rem; font-weight:800; color:#60A5FA;">{score}%</div>
                <div style="font-size:0.7rem; color:#64748B;">match</div>
            </div>
        </div>
        <div class="course-meta">
            {difficulty_badge(diff)}
            <span class="badge badge-duration">⏱ {duration}</span>
        </div>
        <div style="margin-top:1rem;">
            <a href="{url}" target="_blank" style="
                background:rgba(99,102,241,0.15);
                border:1px solid rgba(99,102,241,0.3);
                color:#818CF8;
                padding:0.35rem 0.9rem;
                border-radius:8px;
                text-decoration:none;
                font-size:0.8rem;
                font-weight:600;">
                🔗 View Course →
            </a>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_project_card(row):
    diff = str(row.get("difficulty", ""))
    score = row.get("match_score", 0)
    st.markdown(f"""
    <div class="project-card">
        <div style="display:flex; justify-content:space-between; align-items:flex-start;">
            <div style="flex:1">
                <div style="font-size:1rem; font-weight:700; color:#E2E8F0;">
                    💡 {row.get('title','')}
                </div>
                <div style="color:#94A3B8; font-size:0.85rem; margin-top:0.4rem;">
                    {row.get('description', '')}
                </div>
                <div style="margin-top:0.5rem;">
                    {difficulty_badge(diff)}
                </div>
            </div>
            <div style="text-align:right; min-width:70px;">
                <div style="font-size:1.4rem; font-weight:800; color:#A78BFA;">{score}%</div>
                <div style="font-size:0.7rem; color:#64748B;">relevance</div>
            </div>
        </div>
        <div style="margin-top:0.75rem; padding-top:0.75rem; border-top:1px solid #1E2A3A;">
            <div style="font-size:0.78rem; color:#64748B;">
                🛠 {row.get('skills', '')}
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_readiness_gauge(score: float, label: str):
    """Circular-style readiness indicator using HTML."""
    if score >= 80:
        color = "#34D399"
    elif score >= 55:
        color = "#FBB924"
    elif score >= 30:
        color = "#EF4444"
    else:
        color = "#64748B"

    st.markdown(f"""
    <div style="text-align:center; padding:1.5rem;">
        <div style="
            width:130px; height:130px;
            border-radius:50%;
            border:8px solid {color};
            display:flex;
            align-items:center;
            justify-content:center;
            flex-direction:column;
            margin:0 auto;
            box-shadow: 0 0 30px {color}40;">
            <div style="font-size:2rem; font-weight:800; color:{color};">{score}%</div>
            <div style="font-size:0.65rem; color:#64748B; letter-spacing:0.05em; text-transform:uppercase;">ready</div>
        </div>
        <div style="margin-top:1rem; font-size:1rem; font-weight:700; color:{color};">{label}</div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center; padding:1.5rem 0 1rem 0;">
            <div style="font-size:2rem; margin-bottom:0.5rem;">⚡</div>
            <div style="font-size:1.3rem; font-weight:800; color:#60A5FA;">SkillForge AI</div>
            <div style="font-size:0.75rem; color:#64748B; margin-top:0.25rem;">AI Career Companion</div>
        </div>
        <hr style="border-color:#1E2A3A; margin:0 0 1.5rem 0"/>
        """, unsafe_allow_html=True)

        # ── Navigation ──
        pages = {
            "🏠 Dashboard": "dashboard",
            "📚 Course Finder": "courses",
            "🎯 Skill Gap Analyzer": "skill_gap",
            "🗺️ Learning Roadmap": "roadmap",
            "💡 Project Ideas": "projects",
            "🚀 Career Path Advisor": "career",
            "🤖 AI Mentor Chat": "chat",
        }

        st.markdown("**NAVIGATION**")
        selected = st.radio(
            label="nav",
            options=list(pages.keys()),
            label_visibility="collapsed",
        )

        st.markdown("<hr style='border-color:#1E2A3A; margin:1.5rem 0'/>", unsafe_allow_html=True)

        # ── User Profile ──
        st.markdown("**YOUR PROFILE**")

        # Skills input
        all_skills = [
            "Python", "Machine Learning", "Deep Learning", "SQL", "Pandas",
            "NumPy", "TensorFlow", "PyTorch", "Scikit-Learn", "NLP",
            "Statistics", "Data Visualization", "Docker", "Git",
            "FastAPI", "Flask", "Django", "Spark", "Kafka", "Airflow",
            "Power BI", "Tableau", "Excel", "R", "Java", "C++",
            "Computer Vision", "LLM", "LangChain", "Transformers",
            "MLOps", "Cloud/AWS", "Hugging Face", "EDA", "Feature Engineering",
            "REST API", "Linux", "Kubernetes", "ETL", "Data Warehousing",
        ]

        user_skills = st.multiselect(
            "Your Current Skills",
            options=all_skills,
            default=["Python", "SQL", "Pandas"],
            placeholder="Select your skills...",
        )

        # Optional: manual skill input
        custom_skill = st.text_input("Add custom skill", placeholder="e.g. Spark, DBT...")
        if custom_skill:
            user_skills = user_skills + [s.strip() for s in custom_skill.split(",") if s.strip()]

        # Career goal
        career_roles_list = [
            "Data Scientist", "ML Engineer", "Data Analyst",
            "AI Engineer", "Data Engineer", "Backend Developer",
            "NLP Engineer", "Research Scientist",
        ]
        career_goal = st.selectbox("Target Career Role", career_roles_list)

        st.markdown("<hr style='border-color:#1E2A3A; margin:1.5rem 0'/>", unsafe_allow_html=True)

        # ── Filters ──
        st.markdown("**COURSE FILTERS**")
        difficulty_filter = st.selectbox("Difficulty", ["All", "Beginner", "Intermediate", "Advanced"])

        categories = [
            "All", "Programming", "Machine Learning", "Deep Learning",
            "Data Science", "Data Analysis", "SQL & Databases", "AI & GenAI",
            "MLOps", "Data Engineering", "Backend Development",
            "Mathematics", "Cloud Computing", "Data Visualization",
            "NLP", "Time Series", "Recommendation Systems", "Developer Tools",
        ]
        category_filter = st.selectbox("Category", categories)
        top_n = st.slider("Number of Results", 3, 15, 8)

        st.markdown("<hr style='border-color:#1E2A3A; margin:1rem 0'/>", unsafe_allow_html=True)

        # Stats
        st.markdown(f"""
        <div style="background:#0D1424; border:1px solid #1E2A3A; border-radius:12px; padding:1rem; font-size:0.8rem; color:#64748B;">
            <div style="margin-bottom:0.4rem;">
                <span style="color:#60A5FA; font-weight:700;">{len(user_skills)}</span> skills selected
            </div>
            <div>
                Target: <span style="color:#A78BFA; font-weight:700;">{career_goal}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        return pages[selected], user_skills, career_goal, difficulty_filter, category_filter, top_n


# ─────────────────────────────────────────────────────────────────
# PAGE: DASHBOARD
# ─────────────────────────────────────────────────────────────────
def page_dashboard(user_skills, career_goal, rec, career_roles):
    # Hero
    st.markdown(f"""
    <div class="hero-banner">
        <div class="hero-badge">AI-Powered · Personalized · Free</div>
        <div class="hero-title">Your AI Career<br>Learning Companion</div>
        <div class="hero-subtitle">
            Discover your skill gaps, get personalized course recommendations,<br>
            and build a roadmap to your dream tech career.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Quick stats
    analysis = analyze_skill_gap(user_skills, career_goal, career_roles)
    matched = len(analysis.get("matched_skills", []))
    missing = len(analysis.get("missing_required", []))
    readiness = analysis.get("readiness_score", 0)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(user_skills)}</div>
            <div class="metric-label">Skills You Have</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{matched}</div>
            <div class="metric-label">Role Matches</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{missing}</div>
            <div class="metric-label">Skills to Learn</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{readiness}%</div>
            <div class="metric-label">Role Readiness</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Quick recommendations preview
    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown("""
        <div class="section-header">
            <span class="section-icon">📚</span>
            <span class="section-title">Top Picks For You</span>
        </div>""", unsafe_allow_html=True)

        if user_skills:
            recs = rec.recommend_by_profile(user_skills, career_goal, top_n=4)
            for _, row in recs.iterrows():
                render_course_card(row, _)
        else:
            st.info("👈 Select your skills in the sidebar to get personalized recommendations!")

    with col2:
        st.markdown("""
        <div class="section-header">
            <span class="section-icon">🎯</span>
            <span class="section-title">Skill Gap Summary</span>
        </div>""", unsafe_allow_html=True)

        if analysis:
            render_readiness_gauge(readiness, analysis.get("readiness_level", ""))
            st.markdown("---")

            # Missing skills
            missing_req = analysis.get("missing_required", [])
            if missing_req:
                st.markdown("**🔴 Priority Skills to Learn:**")
                pills = " ".join([f'<span class="skill-pill-red">{s}</span>' for s in missing_req[:6]])
                st.markdown(f'<div>{pills}</div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            matched_skills = analysis.get("matched_skills", [])
            if matched_skills:
                st.markdown("**✅ Skills You Already Have:**")
                pills = " ".join([f'<span class="skill-pill-green">{s}</span>' for s in matched_skills[:6]])
                st.markdown(f'<div>{pills}</div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f"""
            <div style="background:#0D1424; border:1px solid #1E2A3A; border-radius:12px; padding:1rem;">
                <div style="font-size:0.8rem; color:#64748B; margin-bottom:0.5rem;">TARGET ROLE</div>
                <div style="font-weight:700; color:#A78BFA; font-size:1.1rem;">{career_goal}</div>
                <div style="font-size:0.8rem; color:#94A3B8; margin-top:0.5rem;">
                    {analysis.get('role_description', '')[:100]}...
                </div>
                <div style="margin-top:0.75rem; font-size:0.85rem; color:#34D399; font-weight:600;">
                    💰 {analysis.get('avg_salary', '')}
                </div>
            </div>
            """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# PAGE: COURSE FINDER
# ─────────────────────────────────────────────────────────────────
def page_courses(user_skills, career_goal, difficulty_filter, category_filter, top_n, rec):
    st.markdown("""
    <div class="section-header">
        <span class="section-icon">📚</span>
        <span class="section-title">AI Course Finder</span>
    </div>""", unsafe_allow_html=True)

    # Search bar
    search_query = st.text_input("🔍 Search courses", placeholder="e.g. machine learning, NLP, Python...")

    tabs = st.tabs(["🤖 Personalized For You", "🔍 Search Results", "📊 Full Catalog"])

    with tabs[0]:
        if user_skills:
            st.markdown(f"*Showing top {top_n} courses matched to your profile and goal: **{career_goal}***")
            recs = rec.recommend_by_profile(
                user_skills, career_goal, difficulty_filter, category_filter, top_n
            )
            if recs.empty:
                st.warning("No courses found with current filters. Try adjusting difficulty or category.")
            else:
                for _, row in recs.iterrows():
                    render_course_card(row, _)
        else:
            st.info("👈 Add your skills in the sidebar to get personalized recommendations!")

    with tabs[1]:
        if search_query:
            results = rec.search_courses(search_query, top_n)
            if results.empty:
                st.warning("No results found.")
            else:
                st.markdown(f"*Found {len(results)} results for: **{search_query}***")
                for _, row in results.iterrows():
                    render_course_card(row, _)
        else:
            st.info("Type a search query above to find courses.")

    with tabs[2]:
        df = rec.df.copy()
        # Apply filters
        if difficulty_filter != "All":
            df = df[df["difficulty"] == difficulty_filter]
        if category_filter != "All":
            df = df[df["category"] == category_filter]
        st.markdown(f"*Showing {len(df)} courses*")

        # Sort controls
        sort_col = st.selectbox("Sort by", ["rating", "title", "difficulty"])
        df = df.sort_values(sort_col, ascending=(sort_col == "title"))
        df["match_score"] = 0.0

        for _, row in df.head(20).iterrows():
            render_course_card(row, _)


# ─────────────────────────────────────────────────────────────────
# PAGE: SKILL GAP ANALYZER
# ─────────────────────────────────────────────────────────────────
def page_skill_gap(user_skills, career_goal, career_roles):
    st.markdown("""
    <div class="section-header">
        <span class="section-icon">🎯</span>
        <span class="section-title">Skill Gap Analyzer</span>
    </div>""", unsafe_allow_html=True)

    if not user_skills:
        st.warning("Add your skills in the sidebar first!")
        return

    analysis = analyze_skill_gap(user_skills, career_goal, career_roles)

    # Main gauge + summary
    col1, col2 = st.columns([1, 2])
    with col1:
        render_readiness_gauge(
            analysis["readiness_score"],
            analysis["readiness_level"]
        )

        st.markdown(f"""
        <div style="background:#0D1424; border:1px solid #1E2A3A; border-radius:12px; padding:1rem; margin-top:0.5rem;">
            <div style="text-align:center; font-size:0.8rem; color:#64748B;">ROLE DETAILS</div>
            <div style="text-align:center; font-weight:700; color:#A78BFA; margin:0.5rem 0;">{analysis['target_role']}</div>
            <div style="text-align:center; color:#34D399; font-weight:600; font-size:0.9rem;">{analysis['avg_salary']}</div>
            <div style="margin-top:0.75rem; font-size:0.75rem; color:#94A3B8;">{analysis['role_description']}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        # Progress bars for matched vs total
        total_req = analysis["total_required"]
        total_matched = analysis["total_matched"]
        progress_pct = int((total_matched / max(total_req, 1)) * 100)

        st.markdown(f"""
        <div style="background:#111827; border:1px solid #1E2A3A; border-radius:16px; padding:1.5rem;">
            <div style="display:flex; justify-content:space-between; margin-bottom:0.5rem;">
                <span style="font-weight:600; color:#E2E8F0;">Required Skills Progress</span>
                <span style="color:#60A5FA; font-weight:700;">{total_matched}/{total_req}</span>
            </div>
            <div class="progress-bar-container">
                <div class="progress-bar-fill" style="width:{progress_pct}%; background:linear-gradient(90deg,#3B5EBF,#6366F1);"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Skills breakdown
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**✅ Skills You Have**")
            if analysis["matched_skills"]:
                for s in analysis["matched_skills"]:
                    st.markdown(f'<span class="skill-pill-green">✓ {s}</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span style="color:#64748B; font-size:0.85rem;">None matched yet</span>', unsafe_allow_html=True)

        with c2:
            st.markdown("**🔴 Missing Required Skills**")
            if analysis["missing_required"]:
                for s in analysis["missing_required"]:
                    st.markdown(f'<span class="skill-pill-red">✗ {s}</span>', unsafe_allow_html=True)
            else:
                st.success("You have all required skills! 🎉")

    st.markdown("---")

    # Compare across ALL roles
    st.markdown("""
    <div class="section-header">
        <span class="section-icon">🏆</span>
        <span class="section-title">Career Role Ranking — Your Best Matches</span>
    </div>""", unsafe_allow_html=True)

    all_roles_analysis = compare_all_roles(user_skills, career_roles)
    for i, role_analysis in enumerate(all_roles_analysis):
        is_best = i == 0
        score = role_analysis["readiness_score"]
        color = "#34D399" if score >= 70 else "#FBB924" if score >= 40 else "#EF4444"
        badge_html = '<span style="background:#6366F1; color:white; padding:0.15rem 0.5rem; border-radius:6px; font-size:0.7rem; font-weight:700; margin-left:0.5rem;">BEST MATCH</span>' if is_best else ""

        st.markdown(f"""
        <div class="role-card {'best-match' if is_best else ''}">
            <div style="display:flex; align-items:center; justify-content:space-between;">
                <div>
                    <span style="font-size:1rem; font-weight:700; color:#E2E8F0;">{role_analysis['target_role']}</span>
                    {badge_html}
                    <div style="font-size:0.8rem; color:#64748B; margin-top:0.25rem;">{role_analysis['role_description'][:80]}...</div>
                    <div style="font-size:0.8rem; color:#34D399; font-weight:600; margin-top:0.25rem;">{role_analysis['avg_salary']}</div>
                </div>
                <div style="text-align:center; min-width:70px;">
                    <div style="font-size:1.6rem; font-weight:800; color:{color};">{score}%</div>
                    <div style="font-size:0.65rem; color:#64748B;">ready</div>
                </div>
            </div>
            <div class="progress-bar-container" style="margin-top:0.75rem;">
                <div class="progress-bar-fill" style="width:{score}%; background:linear-gradient(90deg,{color}88,{color});"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# PAGE: LEARNING ROADMAP
# ─────────────────────────────────────────────────────────────────
def page_roadmap(user_skills, career_goal, career_roles):
    st.markdown("""
    <div class="section-header">
        <span class="section-icon">🗺️</span>
        <span class="section-title">Personalized Learning Roadmap</span>
    </div>""", unsafe_allow_html=True)

    if not user_skills:
        st.warning("Add your skills in the sidebar first!")
        return

    analysis = analyze_skill_gap(user_skills, career_goal, career_roles)
    missing = analysis.get("missing_required", []) + analysis.get("missing_nice", [])

    if not missing:
        st.success("🎉 You already have all the skills for this role! Consider exploring advanced topics or a higher-level role.")
        return

    roadmap = generate_roadmap(missing, user_skills, career_goal)

    # Summary banner
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#1A2744,#0F172A); border:1px solid #2A4A7F; border-radius:16px; padding:1.5rem; margin-bottom:1.5rem;">
        <div style="display:flex; justify-content:space-around; text-align:center;">
            <div>
                <div style="font-size:1.8rem; font-weight:800; color:#60A5FA;">{roadmap['total_skills']}</div>
                <div style="font-size:0.8rem; color:#64748B; text-transform:uppercase;">Skills to Learn</div>
            </div>
            <div>
                <div style="font-size:1.8rem; font-weight:800; color:#A78BFA;">{roadmap['total_weeks']}w</div>
                <div style="font-size:0.8rem; color:#64748B; text-transform:uppercase;">Total Effort</div>
            </div>
            <div>
                <div style="font-size:1.8rem; font-weight:800; color:#34D399;">{roadmap['estimated_timeline']}</div>
                <div style="font-size:0.8rem; color:#64748B; text-transform:uppercase;">Estimated Time</div>
            </div>
            <div>
                <div style="font-size:1.8rem; font-weight:800; color:#FBB924;">{career_goal}</div>
                <div style="font-size:0.8rem; color:#64748B; text-transform:uppercase;">Target Role</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Render phases
    for phase_name, items in roadmap["phases"].items():
        total_phase_weeks = sum(i["weeks"] for i in items)
        st.markdown(f"""
        <div class="roadmap-phase">
            <div class="roadmap-phase-title">{phase_name} · {total_phase_weeks} weeks</div>
        """, unsafe_allow_html=True)

        for item in items:
            importance_color = {"critical": "#EF4444", "recommended": "#FBB924", "optional": "#64748B"}.get(item["importance"], "#64748B")
            st.markdown(f"""
            <div class="roadmap-skill-row">
                <div>
                    <span style="font-size:1.2rem;">{item['emoji']}</span>
                    <span class="roadmap-skill-name" style="margin-left:0.5rem;">{item['skill'].title()}</span>
                    <span style="margin-left:0.5rem; font-size:0.7rem; color:{importance_color}; font-weight:600; text-transform:uppercase;">
                        {item['importance']}
                    </span>
                </div>
                <div class="roadmap-skill-meta">{item['weeks']} week{'s' if item['weeks'] > 1 else ''}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    # Tips
    st.markdown("""
    <div style="background:#111827; border:1px solid #1E2A3A; border-radius:16px; padding:1.5rem; margin-top:1rem;">
        <div style="font-size:0.9rem; font-weight:700; color:#A78BFA; margin-bottom:0.75rem;">💡 Pro Tips for Your Roadmap</div>
        <div style="color:#94A3B8; font-size:0.85rem; line-height:1.7;">
            • Focus on <strong style="color:#E2E8F0;">critical skills first</strong> — they're mandatory for the role<br>
            • Spend 2–3 hours daily to stay on track<br>
            • Build a <strong style="color:#E2E8F0;">project after each major skill</strong> to solidify learning<br>
            • Use the Project Ideas tab for hands-on practice<br>
            • Track your progress on GitHub — recruiters check this!
        </div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# PAGE: PROJECT IDEAS
# ─────────────────────────────────────────────────────────────────
def page_projects(user_skills, career_goal, proj_rec):
    st.markdown("""
    <div class="section-header">
        <span class="section-icon">💡</span>
        <span class="section-title">Project Ideas For You</span>
    </div>""", unsafe_allow_html=True)

    st.markdown("*Projects matched to your skills and career goal — great for your portfolio!*")

    if user_skills:
        results = proj_rec.recommend(user_skills, career_goal, top_n=10)
        for _, row in results.iterrows():
            render_project_card(row)
    else:
        # Show all projects
        all_projects = pd.read_csv("data/projects.csv")
        all_projects["match_score"] = 0
        for _, row in all_projects.iterrows():
            render_project_card(row)


# ─────────────────────────────────────────────────────────────────
# PAGE: CAREER PATH ADVISOR
# ─────────────────────────────────────────────────────────────────
def page_career(user_skills, career_roles):
    st.markdown("""
    <div class="section-header">
        <span class="section-icon">🚀</span>
        <span class="section-title">Career Path Advisor</span>
    </div>""", unsafe_allow_html=True)

    all_analysis = compare_all_roles(user_skills, career_roles)

    st.markdown("### 🏆 Your Career Match Ranking")
    st.markdown("*Based on your current skills, here are the best-fit career paths:*")

    for i, analysis in enumerate(all_analysis):
        score = analysis["readiness_score"]
        companies = ", ".join(analysis["companies"][:4])
        color = "#34D399" if score >= 70 else "#FBB924" if score >= 40 else "#EF4444"
        rank_emoji = ["🥇", "🥈", "🥉"][i] if i < 3 else f"#{i+1}"

        with st.expander(f"{rank_emoji} {analysis['target_role']} — {score}% Ready · {analysis['avg_salary']}"):
            c1, c2 = st.columns([1, 2])
            with c1:
                render_readiness_gauge(score, analysis["readiness_level"])
            with c2:
                st.markdown(f"**About this role:** {analysis['role_description']}")
                st.markdown(f"**💰 Salary Range:** {analysis['avg_salary']}")
                st.markdown(f"**🏢 Companies:** {companies}")

                if analysis["missing_required"]:
                    st.markdown("**🔴 Skills You Need:**")
                    pills = " ".join([f'<span class="skill-pill-red">{s}</span>' for s in analysis["missing_required"][:5]])
                    st.markdown(f'<div>{pills}</div>', unsafe_allow_html=True)
                else:
                    st.success("✅ You have all required skills!")

                if analysis["matched_skills"]:
                    st.markdown("**✅ Skills You Have:**")
                    pills = " ".join([f'<span class="skill-pill-green">{s}</span>' for s in analysis["matched_skills"][:5]])
                    st.markdown(f'<div>{pills}</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# PAGE: AI MENTOR CHAT
# ─────────────────────────────────────────────────────────────────
def page_chat(user_skills, career_goal, rec, career_roles):
    st.markdown("""
    <div class="section-header">
        <span class="section-icon">🤖</span>
        <span class="section-title">AI Mentor — Career Q&A</span>
    </div>""", unsafe_allow_html=True)

    st.markdown("*Ask anything about your career path, skills to learn, or course recommendations.*")

    # Initialize chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
        # Welcome message
        analysis = analyze_skill_gap(user_skills, career_goal, career_roles)
        missing = analysis.get("priority_skills", [])[:3]
        missing_str = ", ".join(missing) if missing else "no major gaps found"
        welcome = (
            f"👋 Hi! I'm your SkillForge AI Mentor.\n\n"
            f"Based on your profile, you're targeting **{career_goal}** with {len(user_skills)} current skills.\n\n"
            f"Your readiness score is **{analysis.get('readiness_score', 0)}%**. "
            f"Priority skills to learn: **{missing_str}**.\n\n"
            f"Ask me anything — what to learn next, how to get interviews, which projects to build, or any career advice!"
        )
        st.session_state.chat_history.append({"role": "ai", "text": welcome})

    # Display chat history
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f'<div class="chat-bubble-user">👤 {msg["text"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="chat-bubble-ai">🤖 {msg["text"]}</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Input
    col1, col2 = st.columns([5, 1])
    with col1:
        user_input = st.text_input("Ask your AI mentor...", key="chat_input", label_visibility="collapsed",
                                   placeholder="e.g. What should I learn next to become a Data Scientist?")
    with col2:
        send = st.button("Send ➤")

    # Quick question chips
    st.markdown("**Quick questions:**")
    qcols = st.columns(4)
    quick_qs = [
        "What should I learn next?",
        "Which projects should I build?",
        "How do I get an internship?",
        "Best resources for ML?",
    ]
    for i, q in enumerate(quick_qs):
        with qcols[i]:
            if st.button(q, key=f"q_{i}"):
                user_input = q
                send = True

    if (send or user_input) and user_input:
        # Add user message
        st.session_state.chat_history.append({"role": "user", "text": user_input})

        # Generate rule-based intelligent response
        response = generate_mentor_response(user_input, user_skills, career_goal, rec, career_roles)
        st.session_state.chat_history.append({"role": "ai", "text": response})
        st.rerun()


def generate_mentor_response(query: str, user_skills: list, career_goal: str, rec, career_roles: dict) -> str:
    """Rule-based AI mentor with contextual responses."""
    q = query.lower()
    analysis = analyze_skill_gap(user_skills, career_goal, career_roles)

    if any(w in q for w in ["next", "learn", "what should", "start"]):
        priority = analysis.get("priority_skills", [])[:3]
        if priority:
            skills_str = ", ".join([f"**{s}**" for s in priority])
            return (
                f"Based on your goal to become a **{career_goal}**, I recommend learning: {skills_str} next.\n\n"
                f"These are the highest-priority missing skills. Start with the first one, spend 2-4 weeks on it, "
                f"then build a small project using that skill before moving on.\n\n"
                f"Check the **Learning Roadmap** tab for a full sequenced plan! 🗺️"
            )
        return "You're well on your way! Focus on building projects and applying for internships now. 🎉"

    elif any(w in q for w in ["project", "portfolio", "github", "build"]):
        return (
            f"For a **{career_goal}** role, I recommend these project types:\n\n"
            f"1. **End-to-end ML project** (data → model → deployment)\n"
            f"2. **Real dataset analysis** with a business insight story\n"
            f"3. **A deployed web app** using your ML model (Streamlit/Flask)\n"
            f"4. **A Kaggle competition** submission\n\n"
            f"Head to the **Project Ideas** tab for personalized project suggestions! 💡"
        )

    elif any(w in q for w in ["internship", "job", "placement", "interview", "hired"]):
        return (
            f"To land a **{career_goal}** internship/job:\n\n"
            f"📌 **Build:** 2-3 strong GitHub projects with clean READMEs\n"
            f"📌 **Apply:** LinkedIn, Internshala, Unstop, company career pages\n"
            f"📌 **Practice:** LeetCode (Easy/Medium), ML interview questions\n"
            f"📌 **Network:** Connect with people on LinkedIn, attend tech meetups\n"
            f"📌 **Resume:** 1 page, quantify impact (e.g. 'achieved 94% accuracy')\n\n"
            f"Your current readiness: **{analysis['readiness_score']}%** for {career_goal}."
        )

    elif any(w in q for w in ["resource", "course", "book", "tutorial"]):
        recs = rec.recommend_by_profile(user_skills, career_goal, top_n=3)
        courses = "\n".join([f"- **{r['title']}** ({r['platform']})" for _, r in recs.iterrows()])
        return (
            f"Here are my top course picks for you:\n\n{courses}\n\n"
            f"Also explore:\n"
            f"- **Books:** Hands-On ML (Aurélien Géron), Python for Data Analysis\n"
            f"- **Platforms:** Coursera, DataCamp, Fast.ai, Kaggle Learn\n"
            f"- **YouTube:** StatQuest, Andrej Karpathy, Sentdex\n\n"
            f"Check the **Course Finder** tab for your full personalized list! 📚"
        )

    elif any(w in q for w in ["salary", "pay", "lpa", "money", "earn"]):
        salary = analysis.get("avg_salary", "varies")
        return (
            f"As a **{career_goal}** in India:\n\n"
            f"💰 Average Salary: **{salary}**\n\n"
            f"- Fresher: ₹4–8 LPA\n"
            f"- Mid-level (2-4 yrs): ₹10–20 LPA\n"
            f"- Senior (5+ yrs): ₹20–50+ LPA\n\n"
            f"Top companies: {', '.join(analysis.get('companies', [])[:4])}\n\n"
            f"Focus on strong projects + DSA to maximize your offer! 💪"
        )

    elif any(w in q for w in ["skill", "missing", "gap", "need"]):
        missing = analysis.get("missing_required", [])
        if missing:
            return (
                f"For **{career_goal}**, you're missing these required skills:\n\n"
                + "\n".join([f"- {s}" for s in missing])
                + f"\n\nYou're at **{analysis['readiness_score']}%** readiness. "
                f"Check the **Skill Gap Analyzer** for the full breakdown! 🎯"
            )
        return f"Great news — you have all required skills for {career_goal}! Focus on building projects and applying. 🎉"

    else:
        return (
            f"Great question! As someone targeting **{career_goal}**, here's my advice:\n\n"
            f"You're currently at **{analysis['readiness_score']}%** readiness. "
            f"Focus on bridging the remaining skill gaps, build 2-3 strong projects, "
            f"and start applying to internships. Consistency is key — even 2 hours/day compounds over months.\n\n"
            f"Try asking me more specific questions like:\n"
            f"- 'What should I learn next?'\n"
            f"- 'Which projects should I build?'\n"
            f"- 'How do I get an internship?' 🚀"
        )


# ─────────────────────────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────────────────────────
def main():
    # Load all resources
    rec = load_recommender()
    proj_rec = load_project_recommender()
    career_roles = load_career_data()

    # Render sidebar and get user state
    page, user_skills, career_goal, difficulty_filter, category_filter, top_n = render_sidebar()

    # Route to correct page
    if page == "dashboard":
        page_dashboard(user_skills, career_goal, rec, career_roles)
    elif page == "courses":
        page_courses(user_skills, career_goal, difficulty_filter, category_filter, top_n, rec)
    elif page == "skill_gap":
        page_skill_gap(user_skills, career_goal, career_roles)
    elif page == "roadmap":
        page_roadmap(user_skills, career_goal, career_roles)
    elif page == "projects":
        page_projects(user_skills, career_goal, proj_rec)
    elif page == "career":
        page_career(user_skills, career_roles)
    elif page == "chat":
        page_chat(user_skills, career_goal, rec, career_roles)


if __name__ == "__main__":
    main()
