# SkillForge AI — Interview Preparation Guide

## 🎤 30-Second Elevator Pitch

> "I built SkillForge AI — an AI-powered career guidance platform for tech students. It uses TF-IDF and cosine similarity to recommend personalized courses, performs skill gap analysis against 8 career roles, generates a phased learning roadmap, and includes a context-aware AI mentor. I solved the real problem of students not knowing what to learn next for their target career."

---

## 🔧 Technical Questions & Answers

### Q1: What is TF-IDF and why did you use it?
**A:** TF-IDF stands for Term Frequency-Inverse Document Frequency. It converts text into numerical vectors:
- **TF(t,d):** How often a term appears in a document
- **IDF(t):** How rare the term is across all documents  
- **TF-IDF = TF × IDF** — words that appear often in a course but rarely across all courses get high scores

I used it because it handles the vocabulary mismatch problem (user says "ML" but course says "Machine Learning") better than simple keyword matching, and it's computationally efficient for small-medium datasets.

### Q2: What is Cosine Similarity?
**A:** Cosine similarity measures the angle between two vectors in high-dimensional space:
```
similarity(A, B) = (A · B) / (|A| × |B|)
```
- Returns 0 (completely different) to 1 (identical)
- Works well for text because it ignores document length — a short course description and long one can still match if they discuss the same topics

### Q3: Why cosine similarity over Euclidean distance?
**A:** For text vectors (TF-IDF), cosine similarity is better because:
1. **Length-invariant** — doesn't penalize longer course descriptions
2. **Sparse vectors** — TF-IDF produces high-dimensional sparse vectors; cosine handles these well
3. **Direction matters, not magnitude** — two courses can discuss similar skills even if one has more words

### Q4: What is your recommendation system type?
**A:** **Hybrid recommendation system** combining:
- **Content-based filtering** (85% weight): Match user skill profile to course content using TF-IDF cosine similarity
- **Keyword overlap bonus** (15% weight): Direct skill string matching for high-precision recommendations

This outperforms pure content-based because it rewards exact skill matches, and outperforms pure collaborative filtering because we don't need historical user data.

### Q5: How does skill gap analysis work?
**A:** 
1. Load target role's required skills from `career_roles.json`
2. Fuzzy-match each required skill against user's skills (substring matching to handle abbreviations)
3. Calculate readiness score: `(matched_required/total_required) × 80 + (matched_nice/total_nice) × 20`
4. Return matched skills, missing skills, and priority learning order

### Q6: What is N-gram range and why (1,2)?
**A:** N-grams are contiguous sequences of N tokens. With `ngram_range=(1,2)`, the vectorizer considers:
- Unigrams: "machine", "learning", "python"
- Bigrams: "machine learning", "deep learning"

This is important because "machine learning" as a phrase means something different than "machine" + "learning" separately. Bigrams capture these compound skill names.

### Q7: How did you handle the cold-start problem?
**A:** The cold-start problem (no user history) is solved by profile-based recommendations: instead of user history, we use their explicitly stated skills and career goal as the query. This gives immediate, relevant recommendations without needing any prior interaction data.

### Q8: What is Pickle serialization?
**A:** Pickle is Python's built-in object serialization library. I use it to:
1. Train the TF-IDF model once → `tfidf.pkl`
2. Precompute the similarity matrix → `similarity.pkl`
3. Load them instantly at app startup

This means the app doesn't re-train on every page load — it loads pre-trained models in milliseconds.

---

## 📊 System Design Questions

### Q: How would you scale this to 1 million courses?
**A:**
1. Use **Approximate Nearest Neighbor (ANN)** search (FAISS/Annoy) instead of brute-force cosine similarity
2. **FAISS** (Facebook AI Similarity Search) can search 1M vectors in milliseconds
3. Move to **sparse matrix formats** (scipy.sparse) for memory efficiency
4. Add a **caching layer** (Redis) for frequent queries
5. Deploy with **horizontal scaling** behind a load balancer

### Q: How would you add real user personalization?
**A:**
1. Store user interaction history (courses viewed, completed, rated)
2. Add **Collaborative Filtering** layer using matrix factorization (SVD/ALS)
3. Combine with content-based using weighted ensemble
4. Use **implicit feedback** (time spent, clicks) for better signals
5. Re-rank results using a learning-to-rank model

---

## 🎓 HR / Behavioral Questions

### Q: Why did you build this project?
**A:** "As a CSE student, I struggled to know exactly what to learn next for my target career. Most platforms just show courses randomly. I wanted to build something that actually analyzes where you are and tells you exactly what's missing — like a mentor. So I built SkillForge AI."

### Q: What was the hardest part?
**A:** "The hardest part was the skill gap analyzer. Skills have many synonyms and abbreviations — 'ML', 'machine learning', 'supervised learning' all mean similar things. I solved it with fuzzy substring matching and by pre-normalizing all skill strings."

### Q: What would you improve with more time?
**A:**
1. Integrate real course APIs (Coursera, Udemy) for live data
2. Add a resume PDF parser to auto-extract skills
3. Replace rule-based chatbot with OpenAI API
4. Add user accounts with progress tracking
5. Add collaborative filtering for better personalization

---

## ⚡ Viva Questions (College Defense)

| Question | Key Answer |
|---|---|
| What is the time complexity of cosine similarity? | O(n×d) where n=courses, d=vocabulary size |
| What does `max_features=5000` mean in TF-IDF? | Keep only the 5000 most informative terms |
| Why use `stop_words='english'`? | Remove common words (the, and, is) that add noise |
| What is the shape of your TF-IDF matrix? | (80 courses, 1346 unique terms) |
| Why pickle the similarity matrix? | Precompute once, load instantly — no re-training |
| What is CountVectorizer vs TF-IDF? | CountVectorizer: raw counts. TF-IDF: weighted by rarity. TF-IDF is better for similarity. |
| What is the recommendation system category? | Content-based + keyword-overlap hybrid |
| How do you handle unseen skills? | Fuzzy substring matching; unknown skills added with default metadata |
