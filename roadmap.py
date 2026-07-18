"""
SkillForge AI — Learning Roadmap Generator
============================================
Generates a personalized, sequenced learning roadmap based on:
- User's current skill level
- Target career role
- Missing skills (from skill gap analysis)
- Estimated time per skill
"""

# ─────────────────────────────────────────────────────────────────
# SKILL LEARNING METADATA
# Each skill has: estimated_weeks, prerequisites, phase, resources
# ─────────────────────────────────────────────────────────────────
SKILL_META = {
    # ── Core Programming ──
    "python": {"weeks": 4, "phase": 1, "prereqs": [], "emoji": "🐍", "importance": "critical"},
    "git": {"weeks": 1, "phase": 1, "prereqs": [], "emoji": "🌿", "importance": "critical"},
    "linux": {"weeks": 2, "phase": 1, "prereqs": [], "emoji": "🐧", "importance": "recommended"},
    "sql": {"weeks": 3, "phase": 1, "prereqs": [], "emoji": "🗄️", "importance": "critical"},

    # ── Data Foundation ──
    "pandas": {"weeks": 2, "phase": 2, "prereqs": ["python"], "emoji": "🐼", "importance": "critical"},
    "numpy": {"weeks": 1, "phase": 2, "prereqs": ["python"], "emoji": "🔢", "importance": "critical"},
    "matplotlib": {"weeks": 1, "phase": 2, "prereqs": ["pandas"], "emoji": "📊", "importance": "recommended"},
    "seaborn": {"weeks": 1, "phase": 2, "prereqs": ["matplotlib"], "emoji": "🎨", "importance": "recommended"},
    "statistics": {"weeks": 3, "phase": 2, "prereqs": [], "emoji": "📐", "importance": "critical"},

    # ── Machine Learning ──
    "machine learning": {"weeks": 8, "phase": 3, "prereqs": ["python", "statistics", "pandas"], "emoji": "🤖", "importance": "critical"},
    "scikit-learn": {"weeks": 3, "phase": 3, "prereqs": ["machine learning"], "emoji": "🧪", "importance": "critical"},
    "feature engineering": {"weeks": 2, "phase": 3, "prereqs": ["pandas", "machine learning"], "emoji": "⚙️", "importance": "recommended"},
    "eda": {"weeks": 2, "phase": 3, "prereqs": ["pandas", "matplotlib"], "emoji": "🔍", "importance": "critical"},

    # ── Deep Learning ──
    "deep learning": {"weeks": 10, "phase": 4, "prereqs": ["machine learning", "numpy"], "emoji": "🧠", "importance": "critical"},
    "tensorflow": {"weeks": 4, "phase": 4, "prereqs": ["deep learning"], "emoji": "🔴", "importance": "recommended"},
    "pytorch": {"weeks": 4, "phase": 4, "prereqs": ["deep learning"], "emoji": "🔥", "importance": "recommended"},
    "keras": {"weeks": 2, "phase": 4, "prereqs": ["tensorflow"], "emoji": "🔵", "importance": "optional"},

    # ── AI / NLP ──
    "nlp": {"weeks": 6, "phase": 4, "prereqs": ["deep learning", "python"], "emoji": "💬", "importance": "critical"},
    "transformers": {"weeks": 4, "phase": 5, "prereqs": ["nlp", "deep learning"], "emoji": "⚡", "importance": "critical"},
    "hugging face": {"weeks": 2, "phase": 5, "prereqs": ["transformers"], "emoji": "🤗", "importance": "recommended"},
    "llm": {"weeks": 4, "phase": 5, "prereqs": ["transformers"], "emoji": "🦙", "importance": "critical"},
    "langchain": {"weeks": 2, "phase": 5, "prereqs": ["llm", "python"], "emoji": "🔗", "importance": "recommended"},

    # ── MLOps / Deployment ──
    "docker": {"weeks": 2, "phase": 4, "prereqs": ["python"], "emoji": "🐳", "importance": "recommended"},
    "mlops": {"weeks": 4, "phase": 5, "prereqs": ["machine learning", "docker"], "emoji": "🚀", "importance": "recommended"},
    "rest api": {"weeks": 2, "phase": 4, "prereqs": ["python"], "emoji": "🌐", "importance": "critical"},
    "fastapi": {"weeks": 2, "phase": 4, "prereqs": ["python", "rest api"], "emoji": "⚡", "importance": "recommended"},
    "flask": {"weeks": 2, "phase": 3, "prereqs": ["python"], "emoji": "🌶️", "importance": "recommended"},

    # ── Data Engineering ──
    "spark": {"weeks": 4, "phase": 4, "prereqs": ["python", "sql"], "emoji": "💫", "importance": "critical"},
    "airflow": {"weeks": 3, "phase": 4, "prereqs": ["python", "sql"], "emoji": "🌊", "importance": "critical"},
    "kafka": {"weeks": 3, "phase": 5, "prereqs": ["python"], "emoji": "📡", "importance": "recommended"},
    "etl": {"weeks": 2, "phase": 3, "prereqs": ["sql", "python"], "emoji": "🔄", "importance": "critical"},
    "data warehousing": {"weeks": 2, "phase": 3, "prereqs": ["sql"], "emoji": "🏪", "importance": "critical"},

    # ── Cloud ──
    "cloud": {"weeks": 4, "phase": 4, "prereqs": ["linux", "docker"], "emoji": "☁️", "importance": "recommended"},
    "aws": {"weeks": 4, "phase": 4, "prereqs": ["linux"], "emoji": "🟠", "importance": "recommended"},

    # ── Visualization Tools ──
    "power bi": {"weeks": 2, "phase": 2, "prereqs": [], "emoji": "📊", "importance": "recommended"},
    "tableau": {"weeks": 2, "phase": 2, "prereqs": [], "emoji": "📈", "importance": "recommended"},

    # ── Computer Vision ──
    "computer vision": {"weeks": 6, "phase": 4, "prereqs": ["deep learning"], "emoji": "👁️", "importance": "critical"},
    "opencv": {"weeks": 2, "phase": 4, "prereqs": ["python"], "emoji": "📷", "importance": "recommended"},
}

# ─────────────────────────────────────────────────────────────────
# PHASE LABELS
# ─────────────────────────────────────────────────────────────────
PHASE_LABELS = {
    1: "🏗️ Foundation",
    2: "📦 Core Data Tools",
    3: "🤖 Machine Learning Basics",
    4: "🚀 Advanced Topics",
    5: "🎯 Specialization",
}


def generate_roadmap(
    missing_skills: list[str],
    user_skills: list[str],
    target_role: str,
) -> dict:
    """
    Generate a phased, sequenced learning roadmap.

    Logic:
    1. Look up each missing skill in SKILL_META
    2. Check if prerequisites are already known or will be learned
    3. Group by phase
    4. Estimate total weeks
    5. Return structured roadmap dict
    """
    # Normalize all skill names
    missing_normalized = [s.lower().strip() for s in missing_skills]
    user_normalized = [s.lower().strip() for s in user_skills]

    # Find skills in SKILL_META
    roadmap_items = []
    seen = set(user_normalized)

    for skill in missing_normalized:
        # Try exact match first, then partial
        meta = SKILL_META.get(skill)
        if not meta:
            for key in SKILL_META:
                if key in skill or skill in key:
                    meta = SKILL_META[key]
                    skill = key
                    break

        if meta:
            # Check if prerequisites are met (user has them OR they'll be learned)
            unmet_prereqs = [p for p in meta["prereqs"] if p not in seen and p not in missing_normalized]
            roadmap_items.append({
                "skill": skill,
                "emoji": meta["emoji"],
                "phase": meta["phase"],
                "weeks": meta["weeks"],
                "importance": meta["importance"],
                "prereqs": meta["prereqs"],
                "unmet_prereqs": unmet_prereqs,
            })
        else:
            # Unknown skill — add with defaults
            roadmap_items.append({
                "skill": skill,
                "emoji": "📌",
                "phase": 3,
                "weeks": 3,
                "importance": "recommended",
                "prereqs": [],
                "unmet_prereqs": [],
            })

    # Sort by phase, then by importance
    importance_order = {"critical": 0, "recommended": 1, "optional": 2}
    roadmap_items.sort(
        key=lambda x: (x["phase"], importance_order.get(x["importance"], 1))
    )

    # Group by phase
    phases = {}
    total_weeks = 0
    for item in roadmap_items:
        ph = item["phase"]
        label = PHASE_LABELS.get(ph, f"Phase {ph}")
        if label not in phases:
            phases[label] = []
        phases[label].append(item)
        total_weeks += item["weeks"]

    # Timeline estimate
    if total_weeks <= 8:
        timeline = "~2 months"
    elif total_weeks <= 16:
        timeline = "~4 months"
    elif total_weeks <= 24:
        timeline = "~6 months"
    elif total_weeks <= 36:
        timeline = "~9 months"
    else:
        timeline = f"~{total_weeks // 4} months"

    return {
        "target_role": target_role,
        "phases": phases,
        "total_skills": len(roadmap_items),
        "total_weeks": total_weeks,
        "estimated_timeline": timeline,
        "roadmap_items": roadmap_items,
    }


# Quick test
if __name__ == "__main__":
    result = generate_roadmap(
        missing_skills=["machine learning", "deep learning", "sql", "docker"],
        user_skills=["python", "pandas"],
        target_role="ML Engineer",
    )
    print(f"\n🗺️ Roadmap for {result['target_role']}")
    print(f"   Total: {result['total_skills']} skills | {result['estimated_timeline']}")
    for phase, items in result["phases"].items():
        print(f"\n  {phase}")
        for item in items:
            print(f"    {item['emoji']} {item['skill'].title()} — {item['weeks']}w [{item['importance']}]")
