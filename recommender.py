"""
SkillForge AI — Recommendation Engine
======================================
Uses TF-IDF vectorization + Cosine Similarity for hybrid recommendations.

HOW IT WORKS:
1. Combine course metadata into a single "tags" string (skills + category + career_tags)
2. Vectorize using TF-IDF (term frequency–inverse document frequency)
3. Compute cosine similarity between all course pairs
4. For a given user profile, find the most similar courses
5. Apply filters (difficulty, category) and return top N results

COSINE SIMILARITY:
  sim(A, B) = (A · B) / (|A| × |B|)
  Returns a value between 0 (no similarity) and 1 (identical)
"""

import pandas as pd
import numpy as np
import pickle
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ─────────────────────────────────────────────────────────────────
# TEXT PREPROCESSING
# ─────────────────────────────────────────────────────────────────
def preprocess_text(text: str) -> str:
    """
    Normalize text for NLP:
    - Lowercase everything
    - Remove punctuation and special chars
    - Collapse extra whitespace
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_tags(row: pd.Series) -> str:
    """
    Combine multiple columns into one rich 'tags' string.
    We repeat skills and career_tags twice to give them higher TF-IDF weight.
    """
    parts = [
        str(row.get("skills", "")),
        str(row.get("skills", "")),       # boost skills weight
        str(row.get("category", "")),
        str(row.get("career_tags", "")),
        str(row.get("career_tags", "")),  # boost career relevance
        str(row.get("title", "")),
    ]
    raw = " ".join(parts)
    return preprocess_text(raw)


# ─────────────────────────────────────────────────────────────────
# RECOMMENDER CLASS
# ─────────────────────────────────────────────────────────────────
class SkillForgeRecommender:
    """
    Hybrid recommendation engine combining:
    - TF-IDF content-based filtering
    - Skill matching score
    - Career goal alignment score
    """

    def __init__(self):
        self.df = None
        self.tfidf = None
        self.tfidf_matrix = None
        self.similarity_matrix = None

    # ──────────────────────────
    # BUILD / TRAIN
    # ──────────────────────────
    def fit(self, courses_path: str = "data/courses.csv"):
        """Load data, build TF-IDF matrix, compute cosine similarity."""
        # 1. Load dataset
        self.df = pd.read_csv(courses_path)
        self.df.fillna("", inplace=True)

        # 2. Build combined tags column
        self.df["tags"] = self.df.apply(build_tags, axis=1)

        # 3. TF-IDF Vectorization
        #    max_features=5000: keep only top 5000 most meaningful terms
        #    ngram_range=(1,2): consider individual words + 2-word phrases
        self.tfidf = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words="english",
        )
        self.tfidf_matrix = self.tfidf.fit_transform(self.df["tags"])

        # 4. Compute full course×course similarity matrix
        #    Shape: (n_courses, n_courses)
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix)

        print(f"✅ Recommender fitted on {len(self.df)} courses")
        print(f"   TF-IDF matrix shape: {self.tfidf_matrix.shape}")
        return self

    # ──────────────────────────
    # SAVE / LOAD
    # ──────────────────────────
    def save(self, path: str = "models/"):
        import os
        os.makedirs(path, exist_ok=True)
        with open(f"{path}similarity.pkl", "wb") as f:
            pickle.dump(self.similarity_matrix, f)
        with open(f"{path}courses.pkl", "wb") as f:
            pickle.dump(self.df, f)
        with open(f"{path}tfidf.pkl", "wb") as f:
            pickle.dump(self.tfidf, f)
        with open(f"{path}tfidf_matrix.pkl", "wb") as f:
            pickle.dump(self.tfidf_matrix, f)
        print(f"✅ Models saved to {path}")

    def load(self, path: str = "models/"):
        with open(f"{path}similarity.pkl", "rb") as f:
            self.similarity_matrix = pickle.load(f)
        with open(f"{path}courses.pkl", "rb") as f:
            self.df = pickle.load(f)
        with open(f"{path}tfidf.pkl", "rb") as f:
            self.tfidf = pickle.load(f)
        with open(f"{path}tfidf_matrix.pkl", "rb") as f:
            self.tfidf_matrix = pickle.load(f)
        return self

    # ──────────────────────────
    # CORE RECOMMENDATION
    # ──────────────────────────
    def recommend_by_profile(
        self,
        user_skills: list[str],
        career_goal: str = "",
        difficulty_filter: str = "All",
        category_filter: str = "All",
        top_n: int = 8,
    ) -> pd.DataFrame:
        """
        HYBRID recommendation:
        1. Build a query string from user skills + career goal
        2. Vectorize the query using the trained TF-IDF
        3. Compute cosine similarity between query and all courses
        4. Apply filters
        5. Return top N results with scores
        """
        # Build user profile query string
        query = preprocess_text(
            " ".join(user_skills) + " " + career_goal + " " + career_goal
        )
        if not query.strip():
            return self.df.head(top_n).copy().assign(match_score=0.0)

        # Vectorize query using SAME fitted TF-IDF (no re-training)
        query_vec = self.tfidf.transform([query])
        if query_vec.nnz == 0:
            # Query has no known terms — return top-rated courses
            return self.df.head(top_n).copy().assign(match_score=0.0)

        # Cosine similarity: (1, vocab) vs (n_courses, vocab) → (1, n_courses)
        scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        # Add scores to a working copy
        result = self.df.copy()
        result["match_score"] = scores

        # Skill overlap bonus — reward courses that directly mention user skills
        def skill_overlap_bonus(course_skills: str) -> float:
            course_words = set(preprocess_text(course_skills).split())
            user_words = set(preprocess_text(" ".join(user_skills)).split())
            if not user_words:
                return 0.0
            overlap = len(course_words & user_words)
            return overlap / max(len(user_words), 1) * 0.15  # max 15% bonus

        result["match_score"] += result["skills"].apply(skill_overlap_bonus)

        # Apply difficulty filter
        if difficulty_filter != "All":
            result = result[result["difficulty"] == difficulty_filter]

        # Apply category filter
        if category_filter != "All":
            result = result[result["category"] == category_filter]

        # Sort and return top N
        result = result.sort_values("match_score", ascending=False).head(top_n)
        result["match_score"] = (result["match_score"] * 100).clip(0, 100).round(1)
        return result.reset_index(drop=True)

    def recommend_similar(self, course_title: str, top_n: int = 6) -> pd.DataFrame:
        """Find courses similar to a given course title (item-based CF)."""
        matches = self.df[self.df["title"].str.lower() == course_title.lower()]
        if matches.empty:
            return pd.DataFrame()

        idx = matches.index[0]
        sim_scores = list(enumerate(self.similarity_matrix[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1 : top_n + 1]
        indices = [i[0] for i in sim_scores]
        result = self.df.iloc[indices].copy()
        result["match_score"] = [round(s * 100, 1) for _, s in sim_scores]
        return result.reset_index(drop=True)

    def search_courses(self, query: str, top_n: int = 10) -> pd.DataFrame:
        """Full-text search over course catalog."""
        query_clean = preprocess_text(query)
        query_vec = self.tfidf.transform([query_clean])
        scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        result = self.df.copy()
        result["match_score"] = (scores * 100).round(1)
        return result.sort_values("match_score", ascending=False).head(top_n).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────
# PROJECT RECOMMENDER
# ─────────────────────────────────────────────────────────────────
class ProjectRecommender:
    """Recommend projects based on user skills and career goal."""

    def __init__(self):
        self.df = None
        self.tfidf = None
        self.matrix = None

    def fit(self, projects_path: str = "data/projects.csv"):
        self.df = pd.read_csv(projects_path)
        self.df.fillna("", inplace=True)
        self.df["tags"] = self.df.apply(
            lambda r: preprocess_text(
                f"{r['skills']} {r['career_tags']} {r['title']} {r['description']}"
            ),
            axis=1,
        )
        self.tfidf = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))
        self.matrix = self.tfidf.fit_transform(self.df["tags"])
        return self

    def recommend(
        self, user_skills: list[str], career_goal: str = "", top_n: int = 5
    ) -> pd.DataFrame:
        query = preprocess_text(" ".join(user_skills) + " " + career_goal)
        q_vec = self.tfidf.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).flatten()
        result = self.df.copy()
        result["match_score"] = (scores * 100).round(1)
        return result.sort_values("match_score", ascending=False).head(top_n).reset_index(drop=True)

    def save(self, path: str = "models/"):
        import os
        os.makedirs(path, exist_ok=True)
        with open(f"{path}projects.pkl", "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str = "models/"):
        with open(f"{path}projects.pkl", "rb") as f:
            return pickle.load(f)


# ─────────────────────────────────────────────────────────────────
# BUILD & SAVE MODELS (run once)
# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    rec = SkillForgeRecommender()
    rec.fit("data/courses.csv")
    rec.save("models/")

    proj_rec = ProjectRecommender()
    proj_rec.fit("data/projects.csv")
    proj_rec.save("models/")

    # Quick test
    results = rec.recommend_by_profile(
        user_skills=["python", "pandas", "numpy"],
        career_goal="data scientist",
        top_n=5,
    )
    print("\n📚 Test Recommendations:")
    print(results[["title", "category", "match_score"]].to_string())
