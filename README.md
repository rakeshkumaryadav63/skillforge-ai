# ⚡ SkillForge AI — AI Career Learning Companion

> An AI-powered personalized career guidance platform that analyzes your skills, detects gaps, recommends courses, generates learning roadmaps, and guides you to your dream tech career.

🚀 **Live App:** [https://skillforge-skill.streamlit.app/](https://skillforge-skill.streamlit.app/)

[![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red?logo=streamlit)](https://streamlit.io)
[![ML](https://img.shields.io/badge/ML-Scikit--Learn-orange?logo=scikit-learn)](https://scikit-learn.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 🎯 What Is SkillForge AI?

SkillForge AI is a full-stack AI product that acts as your personal career mentor. Unlike generic course recommendation platforms, it:

- Understands **where you are** (current skills)
- Knows **where you want to go** (career goal)
- Identifies **exactly what's missing** (skill gap)
- Gives you a **step-by-step plan** to get there (roadmap)
- Recommends **real projects** to build your portfolio

---

## 🚀 Features

| Feature | Description |
|---|---|
| 📚 **AI Course Finder** | TF-IDF + Cosine Similarity recommendation engine over 80+ courses |
| 🎯 **Skill Gap Analyzer** | Compare your skills vs. 8 career roles with a readiness score |
| 🗺️ **Learning Roadmap** | Phased, sequenced skill-learning plan with time estimates |
| 💡 **Project Recommender** | 20+ project suggestions matched to your skills |
| 🚀 **Career Path Advisor** | Rankings across all career roles with match scores |
| 🤖 **AI Mentor Chatbot** | Context-aware Q&A for career, skills, and learning advice |
| 🔍 **Course Search** | Full-text semantic search over course catalog |

---

## 🧠 How It Works — Technical Deep Dive

### Recommendation Engine
```
User Skills + Career Goal → TF-IDF Vectorization → Cosine Similarity → Ranked Courses
```

**TF-IDF (Term Frequency-Inverse Document Frequency):**
- Converts course metadata (skills, category, career tags) into numerical vectors
- Weights terms by how unique they are across all courses
- `TF(t,d) = count(t in d) / total_words(d)`
- `IDF(t) = log(N / df(t))`
- `TF-IDF(t,d) = TF(t,d) × IDF(t)`

**Cosine Similarity:**
```
similarity(A, B) = (A · B) / (|A| × |B|)
```
Returns 0 (no match) to 1 (perfect match). Measures the angle between two vectors in high-dimensional space.

**Hybrid Logic:**
- Content similarity score (TF-IDF cosine) — 85%
- Skill overlap bonus — 15%

### Skill Gap Analyzer
```
Required Skills (role) vs User Skills → Fuzzy Match → Readiness Score
Score = (matched_required / total_required) × 80 + (matched_nice / total_nice) × 20
```

### Roadmap Generator
- Loads skill metadata (prerequisites, phase, weeks, importance)
- Sorts missing skills by learning phase and dependency order
- Groups into phases: Foundation → Core Tools → ML → Advanced → Specialization

---

## 📁 Project Structure

```
skillforge-ai/
├── app.py                  # Main Streamlit application (all pages + UI)
├── recommender.py          # TF-IDF recommendation engine + Project recommender
├── skill_analysis.py       # Skill gap analyzer + career role comparison
├── roadmap.py              # Learning roadmap generator
├── requirements.txt        # Python dependencies
├── README.md               # This file
│
├── data/
│   ├── courses.csv         # 80+ curated courses with metadata
│   ├── projects.csv        # 20+ project ideas with skills
│   ├── career_roles.json   # 8 career roles with skill requirements
│   └── generate_data.py    # Dataset generation script
│
├── models/
│   ├── similarity.pkl      # Precomputed TF-IDF similarity matrix
│   ├── courses.pkl         # Pickled course DataFrame
│   ├── tfidf.pkl           # Trained TF-IDF vectorizer
│   └── projects.pkl        # Pickled project recommender
│
└── notebooks/
    └── exploration.ipynb   # EDA and model exploration notebook
```

---

## ⚡ Quickstart

### 1. Clone the repo
```bash
git clone https://github.com/yourusername/skillforge-ai.git
cd skillforge-ai
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate data + train models
```bash
python data/generate_data.py
python recommender.py
```

### 4. Run the app
```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🌐 Deploy on Streamlit Cloud (Free)

1. Push to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set main file: `app.py`
5. Click Deploy!

---

## 🧪 ML Concepts Used

| Concept | Usage |
|---|---|
| TF-IDF Vectorization | Convert course text to numerical vectors |
| Cosine Similarity | Measure course-to-user-profile similarity |
| N-gram Features | Capture multi-word skill phrases |
| Feature Engineering | Combine multiple metadata fields with weights |
| Fuzzy Skill Matching | Handle skill name variations |
| Hybrid Filtering | Combine content-based + skill-overlap signals |

---

## 💬 Interview Explanation (30 seconds)

> "SkillForge AI is an AI-powered career guidance platform I built using Python and Streamlit. It uses TF-IDF vectorization and cosine similarity to recommend personalized courses from a catalog of 80+ courses. The system also performs skill gap analysis by comparing a user's current skills against role requirements, generates a phased learning roadmap, recommends portfolio projects, and includes an AI mentor chatbot. I built it to solve the real problem of students not knowing exactly what to learn next for their target career."

---

## 🎓 Tech Stack

- **Frontend:** Streamlit (dark theme, responsive)
- **Backend:** Python 3.11
- **ML:** Scikit-Learn, TF-IDF, Cosine Similarity
- **Data:** Pandas, NumPy
- **Serialization:** Pickle
- **Deployment:** Streamlit Cloud

---

## 📊 Dataset Summary

- **80+ courses** across 18 categories (ML, DS, AI, Backend, Cloud, NLP...)
- **20 portfolio project ideas** with skill tags
- **8 career roles** with required/nice-to-have skills and salary data

---

## 🤝 Contributing

Pull requests welcome! Ideas:
- Add Coursera/Udemy API integration for real course data
- Add user authentication + progress tracking
- Add resume PDF parser
- Integrate OpenAI for real AI chatbot responses

---

## 📄 License

MIT License — free to use, modify, and deploy.

---

*Built with ❤️ for B.Tech CSE students aiming for top tech roles.*
