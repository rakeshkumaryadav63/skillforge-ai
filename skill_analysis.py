"""
SkillForge AI — Skill Gap Analyzer
====================================
Compares user's current skills vs target career role requirements.
Identifies missing skills and calculates a readiness score.
"""

import json
import re


def load_career_roles(path: str = "data/career_roles.json") -> dict:
    with open(path, "r") as f:
        return json.load(f)


def normalize_skill(skill: str) -> str:
    """Lowercase, strip, remove punctuation for fair comparison."""
    return re.sub(r"[^a-z0-9\s]", "", skill.lower().strip())


def analyze_skill_gap(
    user_skills: list[str],
    target_role: str,
    career_roles: dict,
) -> dict:
    """
    Core skill gap analysis.

    Returns:
    - matched_skills: skills user has that match the role
    - missing_required: required skills the user lacks
    - missing_nice: nice-to-have skills the user lacks
    - readiness_score: 0–100 score
    - priority_skills: top 5 skills to learn next (missing required)
    """
    if target_role not in career_roles:
        return {}

    role_data = career_roles[target_role]
    required = [normalize_skill(s) for s in role_data["required_skills"]]
    nice = [normalize_skill(s) for s in role_data["nice_to_have"]]
    user = [normalize_skill(s) for s in user_skills]

    # Fuzzy match: check if any user skill *contains* required skill or vice versa
    def is_matched(req_skill: str, user_skills_list: list[str]) -> bool:
        for us in user_skills_list:
            if req_skill in us or us in req_skill:
                return True
        return False

    matched_required = [s for s in required if is_matched(s, user)]
    missing_required = [s for s in required if not is_matched(s, user)]
    matched_nice = [s for s in nice if is_matched(s, user)]
    missing_nice = [s for s in nice if not is_matched(s, user)]

    # Readiness score:
    # Required skills = 80% weight, nice-to-have = 20% weight
    req_score = (len(matched_required) / max(len(required), 1)) * 80
    nice_score = (len(matched_nice) / max(len(nice), 1)) * 20
    readiness_score = round(req_score + nice_score, 1)

    # Determine readiness level
    if readiness_score >= 80:
        level = "🟢 Job Ready"
        level_color = "green"
    elif readiness_score >= 55:
        level = "🟡 Progressing"
        level_color = "orange"
    elif readiness_score >= 30:
        level = "🔴 Building Foundation"
        level_color = "red"
    else:
        level = "⚪ Just Starting"
        level_color = "gray"

    return {
        "target_role": target_role,
        "readiness_score": readiness_score,
        "readiness_level": level,
        "level_color": level_color,
        "matched_skills": matched_required,
        "missing_required": missing_required,
        "matched_nice": matched_nice,
        "missing_nice": missing_nice,
        "priority_skills": missing_required[:5],
        "role_description": role_data["description"],
        "avg_salary": role_data["avg_salary"],
        "companies": role_data["companies"],
        "total_required": len(required),
        "total_matched": len(matched_required),
    }


def compare_all_roles(user_skills: list[str], career_roles: dict) -> list[dict]:
    """
    Run skill gap analysis against ALL career roles.
    Returns sorted list by readiness score — useful for career path recommendation.
    """
    results = []
    for role in career_roles:
        analysis = analyze_skill_gap(user_skills, role, career_roles)
        if analysis:
            results.append(analysis)
    return sorted(results, key=lambda x: x["readiness_score"], reverse=True)
