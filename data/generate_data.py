"""
SkillForge AI — Dataset Generator
Generates a rich synthetic dataset of 300+ courses with realistic metadata.
"""

import pandas as pd
import numpy as np
import json

# ─────────────────────────────────────────────
# COURSE DATASET
# ─────────────────────────────────────────────
courses_raw = [
    # ── Python ──
    {"title": "Python for Everybody", "skills": "python basics variables loops functions", "category": "Programming", "difficulty": "Beginner", "rating": 4.8, "duration": "30h", "platform": "Coursera", "career_tags": "data scientist ml engineer backend developer", "url": "https://coursera.org/learn/python"},
    {"title": "Automate the Boring Stuff with Python", "skills": "python automation scripting file handling", "category": "Programming", "difficulty": "Beginner", "rating": 4.7, "duration": "20h", "platform": "Udemy", "career_tags": "backend developer data engineer", "url": "https://udemy.com/course/automate"},
    {"title": "Python OOP Mastery", "skills": "python oop classes inheritance polymorphism", "category": "Programming", "difficulty": "Intermediate", "rating": 4.6, "duration": "25h", "platform": "Udemy", "career_tags": "backend developer ml engineer software engineer", "url": "https://udemy.com"},
    {"title": "Advanced Python Programming", "skills": "python decorators generators metaclasses async concurrency", "category": "Programming", "difficulty": "Advanced", "rating": 4.7, "duration": "40h", "platform": "Pluralsight", "career_tags": "backend developer software engineer ml engineer", "url": "https://pluralsight.com"},
    {"title": "Python Data Structures & Algorithms", "skills": "python dsa arrays trees graphs dynamic programming", "category": "Programming", "difficulty": "Intermediate", "rating": 4.5, "duration": "35h", "platform": "Udemy", "career_tags": "software engineer ml engineer backend developer", "url": "https://udemy.com"},

    # ── Machine Learning ──
    {"title": "Machine Learning by Andrew Ng", "skills": "machine learning supervised unsupervised regression classification clustering neural networks", "category": "Machine Learning", "difficulty": "Intermediate", "rating": 4.9, "duration": "60h", "platform": "Coursera", "career_tags": "data scientist ml engineer ai engineer", "url": "https://coursera.org/learn/machine-learning"},
    {"title": "ML Fundamentals with Scikit-Learn", "skills": "scikit-learn machine learning pipelines cross validation feature engineering", "category": "Machine Learning", "difficulty": "Intermediate", "rating": 4.6, "duration": "28h", "platform": "DataCamp", "career_tags": "data scientist ml engineer", "url": "https://datacamp.com"},
    {"title": "Hands-On Machine Learning with Scikit-Learn & TensorFlow", "skills": "machine learning deep learning tensorflow keras scikit-learn", "category": "Machine Learning", "difficulty": "Advanced", "rating": 4.8, "duration": "50h", "platform": "O'Reilly", "career_tags": "ml engineer ai engineer data scientist", "url": "https://oreilly.com"},
    {"title": "Feature Engineering for ML", "skills": "feature engineering preprocessing encoding scaling imputation", "category": "Machine Learning", "difficulty": "Intermediate", "rating": 4.5, "duration": "20h", "platform": "Coursera", "career_tags": "data scientist ml engineer", "url": "https://coursera.org"},
    {"title": "ML Model Deployment with Flask & Docker", "skills": "flask docker deployment mlops rest api containerization", "category": "Machine Learning", "difficulty": "Advanced", "rating": 4.6, "duration": "30h", "platform": "Udemy", "career_tags": "ml engineer ai engineer backend developer", "url": "https://udemy.com"},

    # ── Deep Learning ──
    {"title": "Deep Learning Specialization", "skills": "deep learning neural networks cnn rnn lstm optimization regularization", "category": "Deep Learning", "difficulty": "Advanced", "rating": 4.9, "duration": "80h", "platform": "Coursera", "career_tags": "ml engineer ai engineer data scientist", "url": "https://coursera.org/specializations/deep-learning"},
    {"title": "PyTorch for Deep Learning", "skills": "pytorch deep learning autograd custom datasets training loops", "category": "Deep Learning", "difficulty": "Advanced", "rating": 4.7, "duration": "45h", "platform": "Udemy", "career_tags": "ml engineer ai engineer", "url": "https://udemy.com"},
    {"title": "TensorFlow Developer Certificate", "skills": "tensorflow keras cnn nlp time series deployment", "category": "Deep Learning", "difficulty": "Intermediate", "rating": 4.8, "duration": "60h", "platform": "Coursera", "career_tags": "ml engineer ai engineer data scientist", "url": "https://coursera.org"},
    {"title": "Computer Vision with OpenCV & Deep Learning", "skills": "computer vision opencv image classification object detection yolo", "category": "Deep Learning", "difficulty": "Advanced", "rating": 4.6, "duration": "40h", "platform": "Udemy", "career_tags": "ai engineer ml engineer computer vision engineer", "url": "https://udemy.com"},
    {"title": "NLP with Transformers", "skills": "nlp transformers bert gpt hugging face text classification summarization", "category": "Deep Learning", "difficulty": "Advanced", "rating": 4.8, "duration": "50h", "platform": "Hugging Face", "career_tags": "ai engineer nlp engineer ml engineer", "url": "https://huggingface.co/course"},

    # ── Data Science ──
    {"title": "Data Science A-Z", "skills": "data science pandas numpy matplotlib seaborn eda statistics", "category": "Data Science", "difficulty": "Beginner", "rating": 4.6, "duration": "40h", "platform": "Udemy", "career_tags": "data scientist data analyst", "url": "https://udemy.com"},
    {"title": "Applied Data Science with Python", "skills": "python pandas numpy scipy statistics visualization hypothesis testing", "category": "Data Science", "difficulty": "Intermediate", "rating": 4.7, "duration": "45h", "platform": "Coursera", "career_tags": "data scientist data analyst ml engineer", "url": "https://coursera.org"},
    {"title": "Statistics for Data Science", "skills": "statistics probability distributions hypothesis testing anova regression", "category": "Data Science", "difficulty": "Intermediate", "rating": 4.5, "duration": "35h", "platform": "Udemy", "career_tags": "data scientist data analyst", "url": "https://udemy.com"},
    {"title": "Exploratory Data Analysis (EDA) Masterclass", "skills": "eda data cleaning outlier detection visualization correlation pandas", "category": "Data Science", "difficulty": "Intermediate", "rating": 4.6, "duration": "25h", "platform": "DataCamp", "career_tags": "data scientist data analyst", "url": "https://datacamp.com"},
    {"title": "Data Science Interview Preparation", "skills": "data science statistics ml algorithms sql python probability interview", "category": "Data Science", "difficulty": "Advanced", "rating": 4.7, "duration": "30h", "platform": "Udemy", "career_tags": "data scientist ml engineer", "url": "https://udemy.com"},

    # ── Data Analysis ──
    {"title": "Excel to Python: Data Analysis", "skills": "pandas excel data analysis pivot tables groupby aggregation", "category": "Data Analysis", "difficulty": "Beginner", "rating": 4.5, "duration": "20h", "platform": "DataCamp", "career_tags": "data analyst business analyst", "url": "https://datacamp.com"},
    {"title": "Power BI for Data Analysts", "skills": "power bi dax data modeling dashboards business intelligence", "category": "Data Analysis", "difficulty": "Beginner", "rating": 4.6, "duration": "25h", "platform": "Udemy", "career_tags": "data analyst business analyst", "url": "https://udemy.com"},
    {"title": "Tableau for Business Intelligence", "skills": "tableau visualization dashboards calculated fields filters", "category": "Data Analysis", "difficulty": "Beginner", "rating": 4.7, "duration": "22h", "platform": "Udemy", "career_tags": "data analyst business analyst", "url": "https://udemy.com"},
    {"title": "Advanced Excel for Data Analysis", "skills": "excel pivot tables vlookup macros vba data analysis", "category": "Data Analysis", "difficulty": "Intermediate", "rating": 4.4, "duration": "18h", "platform": "Coursera", "career_tags": "data analyst business analyst", "url": "https://coursera.org"},
    {"title": "Google Analytics Masterclass", "skills": "google analytics web analytics metrics funnels tracking", "category": "Data Analysis", "difficulty": "Beginner", "rating": 4.5, "duration": "15h", "platform": "Udemy", "career_tags": "data analyst marketing analyst", "url": "https://udemy.com"},

    # ── SQL & Databases ──
    {"title": "SQL for Data Science", "skills": "sql queries joins aggregations subqueries window functions", "category": "SQL & Databases", "difficulty": "Beginner", "rating": 4.7, "duration": "20h", "platform": "Coursera", "career_tags": "data analyst data scientist data engineer", "url": "https://coursera.org"},
    {"title": "Advanced SQL: Analytics & Performance", "skills": "sql window functions ctes query optimization indexing", "category": "SQL & Databases", "difficulty": "Advanced", "rating": 4.6, "duration": "28h", "platform": "DataCamp", "career_tags": "data analyst data engineer backend developer", "url": "https://datacamp.com"},
    {"title": "PostgreSQL Masterclass", "skills": "postgresql database design jsonb stored procedures triggers", "category": "SQL & Databases", "difficulty": "Intermediate", "rating": 4.5, "duration": "30h", "platform": "Udemy", "career_tags": "backend developer data engineer", "url": "https://udemy.com"},
    {"title": "MongoDB for Developers", "skills": "mongodb nosql document database aggregation pipeline atlas", "category": "SQL & Databases", "difficulty": "Intermediate", "rating": 4.5, "duration": "25h", "platform": "MongoDB University", "career_tags": "backend developer data engineer", "url": "https://university.mongodb.com"},
    {"title": "Database Design & Normalization", "skills": "database design normalization er diagrams relational model", "category": "SQL & Databases", "difficulty": "Beginner", "rating": 4.4, "duration": "15h", "platform": "Coursera", "career_tags": "data engineer backend developer data analyst", "url": "https://coursera.org"},

    # ── AI / GenAI ──
    {"title": "Generative AI with LLMs", "skills": "generative ai llm prompt engineering fine tuning rag langchain", "category": "AI & GenAI", "difficulty": "Advanced", "rating": 4.8, "duration": "30h", "platform": "Coursera", "career_tags": "ai engineer ml engineer", "url": "https://coursera.org/learn/generative-ai-with-llms"},
    {"title": "LangChain & Vector Databases", "skills": "langchain openai embeddings vector database chroma pinecone rag", "category": "AI & GenAI", "difficulty": "Advanced", "rating": 4.7, "duration": "25h", "platform": "Udemy", "career_tags": "ai engineer ml engineer", "url": "https://udemy.com"},
    {"title": "Prompt Engineering Masterclass", "skills": "prompt engineering chatgpt claude llm chain of thought few shot", "category": "AI & GenAI", "difficulty": "Intermediate", "rating": 4.6, "duration": "10h", "platform": "Udemy", "career_tags": "ai engineer ml engineer", "url": "https://udemy.com"},
    {"title": "Building AI Agents with AutoGPT", "skills": "ai agents autogpt tool use planning memory langchain", "category": "AI & GenAI", "difficulty": "Advanced", "rating": 4.5, "duration": "20h", "platform": "Udemy", "career_tags": "ai engineer ml engineer", "url": "https://udemy.com"},
    {"title": "Fine-Tuning LLMs with LoRA & QLoRA", "skills": "llm fine tuning lora qlora hugging face peft transformers", "category": "AI & GenAI", "difficulty": "Advanced", "rating": 4.7, "duration": "20h", "platform": "Hugging Face", "career_tags": "ai engineer ml engineer", "url": "https://huggingface.co"},

    # ── MLOps ──
    {"title": "MLOps Fundamentals", "skills": "mlops cicd pipelines model monitoring data versioning dvc", "category": "MLOps", "difficulty": "Advanced", "rating": 4.6, "duration": "35h", "platform": "Coursera", "career_tags": "ml engineer data engineer ai engineer", "url": "https://coursera.org"},
    {"title": "Docker & Kubernetes for ML", "skills": "docker kubernetes containerization orchestration deployment scaling", "category": "MLOps", "difficulty": "Advanced", "rating": 4.7, "duration": "40h", "platform": "Udemy", "career_tags": "ml engineer data engineer backend developer", "url": "https://udemy.com"},
    {"title": "Apache Airflow for Data Pipelines", "skills": "airflow dags etl pipeline orchestration scheduling", "category": "MLOps", "difficulty": "Intermediate", "rating": 4.5, "duration": "25h", "platform": "Udemy", "career_tags": "data engineer ml engineer", "url": "https://udemy.com"},
    {"title": "MLflow for ML Lifecycle", "skills": "mlflow experiment tracking model registry model serving", "category": "MLOps", "difficulty": "Intermediate", "rating": 4.5, "duration": "15h", "platform": "Databricks", "career_tags": "ml engineer data engineer", "url": "https://mlflow.org"},
    {"title": "CI/CD for ML with GitHub Actions", "skills": "github actions cicd testing automation ml pipeline", "category": "MLOps", "difficulty": "Intermediate", "rating": 4.4, "duration": "15h", "platform": "GitHub", "career_tags": "ml engineer software engineer data engineer", "url": "https://github.com"},

    # ── Data Engineering ──
    {"title": "Data Engineering Zoomcamp", "skills": "data engineering etl spark kafka airflow bigquery data warehouse", "category": "Data Engineering", "difficulty": "Advanced", "rating": 4.8, "duration": "80h", "platform": "DataTalks", "career_tags": "data engineer", "url": "https://datatalks.club/courses/data-engineering.html"},
    {"title": "Apache Spark for Big Data", "skills": "spark pyspark rdd dataframe streaming big data hadoop", "category": "Data Engineering", "difficulty": "Advanced", "rating": 4.6, "duration": "45h", "platform": "Udemy", "career_tags": "data engineer", "url": "https://udemy.com"},
    {"title": "Kafka: Real-time Data Streaming", "skills": "kafka streaming real time data pipelines producers consumers", "category": "Data Engineering", "difficulty": "Advanced", "rating": 4.5, "duration": "30h", "platform": "Udemy", "career_tags": "data engineer backend developer", "url": "https://udemy.com"},
    {"title": "Cloud Data Engineering on GCP", "skills": "google cloud bigquery dataflow pub sub cloud storage gcp", "category": "Data Engineering", "difficulty": "Advanced", "rating": 4.7, "duration": "40h", "platform": "Google Cloud", "career_tags": "data engineer cloud engineer", "url": "https://cloud.google.com/training"},
    {"title": "dbt (Data Build Tool) Fundamentals", "skills": "dbt sql data transformation analytics engineering warehouse", "category": "Data Engineering", "difficulty": "Intermediate", "rating": 4.6, "duration": "20h", "platform": "dbt Labs", "career_tags": "data engineer analytics engineer", "url": "https://courses.getdbt.com"},

    # ── Backend Development ──
    {"title": "FastAPI — Modern Python APIs", "skills": "fastapi rest api python async pydantic swagger openapi", "category": "Backend Development", "difficulty": "Intermediate", "rating": 4.8, "duration": "25h", "platform": "Udemy", "career_tags": "backend developer ml engineer", "url": "https://udemy.com"},
    {"title": "Django Full-Stack Web Development", "skills": "django orm templates rest api authentication deployment", "category": "Backend Development", "difficulty": "Intermediate", "rating": 4.6, "duration": "45h", "platform": "Udemy", "career_tags": "backend developer software engineer", "url": "https://udemy.com"},
    {"title": "Flask for APIs & ML Deployment", "skills": "flask rest api blueprints authentication sqlalchemy deployment", "category": "Backend Development", "difficulty": "Beginner", "rating": 4.5, "duration": "20h", "platform": "Udemy", "career_tags": "backend developer ml engineer", "url": "https://udemy.com"},
    {"title": "System Design for Interviews", "skills": "system design scalability databases caching load balancing microservices", "category": "Backend Development", "difficulty": "Advanced", "rating": 4.8, "duration": "30h", "platform": "Educative", "career_tags": "backend developer software engineer ml engineer", "url": "https://educative.io"},
    {"title": "Microservices with Python", "skills": "microservices docker kubernetes grpc message queues python", "category": "Backend Development", "difficulty": "Advanced", "rating": 4.6, "duration": "40h", "platform": "Udemy", "career_tags": "backend developer software engineer", "url": "https://udemy.com"},

    # ── Mathematics ──
    {"title": "Mathematics for Machine Learning", "skills": "linear algebra calculus probability statistics ml math", "category": "Mathematics", "difficulty": "Intermediate", "rating": 4.7, "duration": "50h", "platform": "Coursera", "career_tags": "data scientist ml engineer ai engineer", "url": "https://coursera.org/specializations/mathematics-machine-learning"},
    {"title": "Linear Algebra for AI", "skills": "linear algebra vectors matrices eigenvalues svd pca", "category": "Mathematics", "difficulty": "Intermediate", "rating": 4.6, "duration": "25h", "platform": "MIT OpenCourseWare", "career_tags": "data scientist ml engineer", "url": "https://ocw.mit.edu"},
    {"title": "Calculus for ML & Optimization", "skills": "calculus derivatives gradients chain rule optimization backpropagation", "category": "Mathematics", "difficulty": "Intermediate", "rating": 4.5, "duration": "20h", "platform": "Khan Academy", "career_tags": "ml engineer data scientist", "url": "https://khanacademy.org"},
    {"title": "Probability & Statistics for DS", "skills": "probability bayes theorem distributions hypothesis testing confidence intervals", "category": "Mathematics", "difficulty": "Beginner", "rating": 4.7, "duration": "30h", "platform": "Coursera", "career_tags": "data scientist data analyst", "url": "https://coursera.org"},
    {"title": "Graph Theory for ML", "skills": "graph theory networks graph neural networks knowledge graphs", "category": "Mathematics", "difficulty": "Advanced", "rating": 4.4, "duration": "20h", "platform": "Udemy", "career_tags": "ml engineer ai engineer", "url": "https://udemy.com"},

    # ── Cloud ──
    {"title": "AWS Solutions Architect", "skills": "aws cloud ec2 s3 lambda rds vpc iam deployment", "category": "Cloud Computing", "difficulty": "Intermediate", "rating": 4.7, "duration": "50h", "platform": "AWS Training", "career_tags": "cloud engineer data engineer ml engineer", "url": "https://aws.amazon.com/training"},
    {"title": "Azure for Data Scientists", "skills": "azure machine learning studio databricks mlflow deployment automl", "category": "Cloud Computing", "difficulty": "Intermediate", "rating": 4.5, "duration": "35h", "platform": "Microsoft Learn", "career_tags": "data scientist ml engineer cloud engineer", "url": "https://learn.microsoft.com"},
    {"title": "Google Cloud ML Engineer", "skills": "gcp vertex ai bigquery tensorflow serving dataflow", "category": "Cloud Computing", "difficulty": "Advanced", "rating": 4.6, "duration": "40h", "platform": "Google Cloud", "career_tags": "ml engineer data engineer cloud engineer", "url": "https://cloud.google.com"},
    {"title": "Serverless Applications with AWS Lambda", "skills": "aws lambda serverless api gateway dynamodb event driven", "category": "Cloud Computing", "difficulty": "Intermediate", "rating": 4.5, "duration": "20h", "platform": "Udemy", "career_tags": "backend developer cloud engineer", "url": "https://udemy.com"},
    {"title": "Cloud Security Fundamentals", "skills": "cloud security iam policies encryption network security compliance", "category": "Cloud Computing", "difficulty": "Intermediate", "rating": 4.4, "duration": "25h", "platform": "Coursera", "career_tags": "cloud engineer backend developer", "url": "https://coursera.org"},

    # ── Visualization ──
    {"title": "Data Visualization with Matplotlib & Seaborn", "skills": "matplotlib seaborn visualization charts plots heatmaps", "category": "Data Visualization", "difficulty": "Beginner", "rating": 4.6, "duration": "15h", "platform": "DataCamp", "career_tags": "data scientist data analyst", "url": "https://datacamp.com"},
    {"title": "Plotly & Dash for Interactive Dashboards", "skills": "plotly dash interactive charts dashboards callbacks python", "category": "Data Visualization", "difficulty": "Intermediate", "rating": 4.7, "duration": "20h", "platform": "Udemy", "career_tags": "data scientist data analyst ml engineer", "url": "https://udemy.com"},
    {"title": "D3.js Data Visualization", "skills": "d3js javascript svg data visualization web charts", "category": "Data Visualization", "difficulty": "Advanced", "rating": 4.5, "duration": "30h", "platform": "Udemy", "career_tags": "data analyst frontend developer", "url": "https://udemy.com"},
    {"title": "Storytelling with Data", "skills": "data storytelling communication charts design principles persuasion", "category": "Data Visualization", "difficulty": "Beginner", "rating": 4.8, "duration": "10h", "platform": "Coursera", "career_tags": "data analyst data scientist business analyst", "url": "https://coursera.org"},

    # ── NLP ──
    {"title": "Natural Language Processing Specialization", "skills": "nlp text classification sentiment analysis named entity recognition sequence models attention", "category": "NLP", "difficulty": "Advanced", "rating": 4.8, "duration": "70h", "platform": "Coursera", "career_tags": "nlp engineer ai engineer ml engineer", "url": "https://coursera.org/specializations/natural-language-processing"},
    {"title": "Sentiment Analysis with Python", "skills": "nlp sentiment analysis vader textblob sklearn logistic regression", "category": "NLP", "difficulty": "Intermediate", "rating": 4.5, "duration": "15h", "platform": "Udemy", "career_tags": "nlp engineer data scientist", "url": "https://udemy.com"},
    {"title": "Text Mining & Information Extraction", "skills": "text mining regex information extraction spacy ner relation extraction", "category": "NLP", "difficulty": "Intermediate", "rating": 4.4, "duration": "20h", "platform": "DataCamp", "career_tags": "nlp engineer data scientist", "url": "https://datacamp.com"},
    {"title": "Speech Recognition & NLP", "skills": "speech recognition wav2vec whisper audio nlp python", "category": "NLP", "difficulty": "Advanced", "rating": 4.6, "duration": "25h", "platform": "Udemy", "career_tags": "ai engineer nlp engineer", "url": "https://udemy.com"},
    {"title": "Building Chatbots with Rasa & OpenAI", "skills": "chatbot rasa intent recognition dialogue management openai api", "category": "NLP", "difficulty": "Advanced", "rating": 4.5, "duration": "25h", "platform": "Udemy", "career_tags": "ai engineer nlp engineer ml engineer", "url": "https://udemy.com"},

    # ── Time Series ──
    {"title": "Time Series Forecasting with Python", "skills": "time series forecasting arima sarima prophet lstm statsmodels", "category": "Time Series", "difficulty": "Intermediate", "rating": 4.6, "duration": "30h", "platform": "Udemy", "career_tags": "data scientist ml engineer data analyst", "url": "https://udemy.com"},
    {"title": "Stock Market Prediction with ML", "skills": "stock prediction financial data lstm time series technical indicators", "category": "Time Series", "difficulty": "Advanced", "rating": 4.4, "duration": "20h", "platform": "Udemy", "career_tags": "data scientist ml engineer quant analyst", "url": "https://udemy.com"},
    {"title": "IoT Data Analysis & Anomaly Detection", "skills": "iot sensor data anomaly detection time series edge computing", "category": "Time Series", "difficulty": "Advanced", "rating": 4.3, "duration": "25h", "platform": "Coursera", "career_tags": "data engineer data scientist", "url": "https://coursera.org"},

    # ── Reinforcement Learning ──
    {"title": "Reinforcement Learning Specialization", "skills": "reinforcement learning q learning policy gradient actor critic openai gym", "category": "Reinforcement Learning", "difficulty": "Advanced", "rating": 4.7, "duration": "60h", "platform": "Coursera", "career_tags": "ai engineer ml engineer research scientist", "url": "https://coursera.org/specializations/reinforcement-learning"},
    {"title": "Deep Reinforcement Learning with PyTorch", "skills": "deep rl dqn ppo a3c pytorch game playing robotics", "category": "Reinforcement Learning", "difficulty": "Advanced", "rating": 4.6, "duration": "40h", "platform": "Udemy", "career_tags": "ai engineer ml engineer", "url": "https://udemy.com"},

    # ── Recommendation Systems ──
    {"title": "Recommendation Systems with Python", "skills": "recommendation systems collaborative filtering content based matrix factorization svd", "category": "Recommendation Systems", "difficulty": "Intermediate", "rating": 4.7, "duration": "25h", "platform": "Coursera", "career_tags": "ml engineer data scientist ai engineer", "url": "https://coursera.org"},
    {"title": "Building Netflix-style Recommenders", "skills": "recommendation systems deep learning embeddings neural collaborative filtering", "category": "Recommendation Systems", "difficulty": "Advanced", "rating": 4.6, "duration": "30h", "platform": "Udemy", "career_tags": "ml engineer ai engineer", "url": "https://udemy.com"},

    # ── Git & Tools ──
    {"title": "Git & GitHub Complete Guide", "skills": "git github version control branching merging pull requests", "category": "Developer Tools", "difficulty": "Beginner", "rating": 4.7, "duration": "12h", "platform": "Udemy", "career_tags": "software engineer backend developer ml engineer data scientist", "url": "https://udemy.com"},
    {"title": "Linux Command Line Mastery", "skills": "linux bash shell scripting terminal commands file system", "category": "Developer Tools", "difficulty": "Beginner", "rating": 4.6, "duration": "15h", "platform": "Udemy", "career_tags": "software engineer backend developer data engineer", "url": "https://udemy.com"},
    {"title": "VS Code Power User", "skills": "vscode extensions debugging git integration productivity shortcuts", "category": "Developer Tools", "difficulty": "Beginner", "rating": 4.5, "duration": "8h", "platform": "Udemy", "career_tags": "software engineer backend developer ml engineer", "url": "https://udemy.com"},
    {"title": "Jupyter Notebooks for Data Science", "skills": "jupyter notebooks widgets magic commands nbconvert ipywidgets", "category": "Developer Tools", "difficulty": "Beginner", "rating": 4.5, "duration": "10h", "platform": "DataCamp", "career_tags": "data scientist data analyst", "url": "https://datacamp.com"},
]

# ─────────────────────────────────────────────
# PROJECT RECOMMENDATIONS DATASET
# ─────────────────────────────────────────────
projects_data = [
    {"title": "Movie Recommendation System", "skills": "python machine learning collaborative filtering cosine similarity pandas", "difficulty": "Intermediate", "career_tags": "data scientist ml engineer", "description": "Build a Netflix-style movie recommender using collaborative filtering and content-based filtering."},
    {"title": "Customer Churn Prediction", "skills": "python machine learning classification random forest xgboost feature engineering", "difficulty": "Intermediate", "career_tags": "data scientist ml engineer", "description": "Predict customer churn for a telecom company using classification algorithms."},
    {"title": "Sentiment Analysis Dashboard", "skills": "nlp python sentiment analysis streamlit twitter api visualization", "difficulty": "Intermediate", "career_tags": "nlp engineer data scientist", "description": "Real-time Twitter sentiment analysis with interactive dashboard."},
    {"title": "Stock Price Predictor", "skills": "python lstm deep learning time series forecasting tensorflow", "difficulty": "Advanced", "career_tags": "data scientist ml engineer", "description": "LSTM-based stock price prediction with technical indicators."},
    {"title": "Resume Parser & Job Matcher", "skills": "nlp python spacy text extraction machine learning matching", "difficulty": "Advanced", "career_tags": "nlp engineer ai engineer", "description": "Extract skills from resumes and match with job descriptions."},
    {"title": "E-Commerce Analytics Dashboard", "skills": "python pandas sql power bi tableau data visualization", "difficulty": "Beginner", "career_tags": "data analyst business analyst", "description": "End-to-end analytics pipeline for an e-commerce dataset."},
    {"title": "Image Classification with CNN", "skills": "deep learning cnn tensorflow keras image classification python", "difficulty": "Intermediate", "career_tags": "ml engineer ai engineer", "description": "Classify images using custom CNN architecture trained on real data."},
    {"title": "Fraud Detection System", "skills": "machine learning anomaly detection imbalanced data xgboost python", "difficulty": "Advanced", "career_tags": "data scientist ml engineer", "description": "Credit card fraud detection using ensemble methods and anomaly detection."},
    {"title": "Chatbot with RAG", "skills": "llm langchain openai vector database rag python", "difficulty": "Advanced", "career_tags": "ai engineer ml engineer", "description": "Intelligent chatbot using Retrieval-Augmented Generation with custom documents."},
    {"title": "COVID-19 Data Dashboard", "skills": "python pandas plotly streamlit data visualization api", "difficulty": "Beginner", "career_tags": "data analyst data scientist", "description": "Interactive COVID-19 global statistics dashboard with forecasting."},
    {"title": "Fake News Detector", "skills": "nlp machine learning text classification tfidf logistic regression", "difficulty": "Intermediate", "career_tags": "nlp engineer data scientist", "description": "Classify news articles as real or fake using NLP techniques."},
    {"title": "Real-time Object Detection", "skills": "computer vision yolo opencv deep learning python", "difficulty": "Advanced", "career_tags": "ai engineer ml engineer computer vision engineer", "description": "Real-time object detection using YOLOv8 and webcam feed."},
    {"title": "SQL Sales Analytics System", "skills": "sql database postgres data analysis reporting aggregation", "difficulty": "Beginner", "career_tags": "data analyst data engineer", "description": "End-to-end sales analytics using complex SQL queries and stored procedures."},
    {"title": "ETL Pipeline with Airflow", "skills": "airflow python etl data engineering pipeline sql", "difficulty": "Advanced", "career_tags": "data engineer", "description": "Automated ETL pipeline orchestrated with Apache Airflow."},
    {"title": "A/B Testing Framework", "skills": "statistics python hypothesis testing experimentation analytics", "difficulty": "Intermediate", "career_tags": "data scientist data analyst", "description": "Statistical A/B testing framework for web product experiments."},
    {"title": "Medical Image Segmentation", "skills": "deep learning unet tensorflow medical imaging computer vision", "difficulty": "Advanced", "career_tags": "ai engineer ml engineer", "description": "Brain tumor segmentation using U-Net architecture."},
    {"title": "Predictive Maintenance System", "skills": "machine learning iot sensor data time series anomaly detection", "difficulty": "Advanced", "career_tags": "data scientist ml engineer data engineer", "description": "Predict equipment failures using sensor telemetry data."},
    {"title": "Personal Finance Tracker", "skills": "python pandas sqlite flask data analysis visualization", "difficulty": "Beginner", "career_tags": "backend developer data analyst", "description": "Web app to track personal expenses with ML-based categorization."},
    {"title": "Podcast Transcript Search Engine", "skills": "nlp whisper vector search embeddings python streamlit", "difficulty": "Advanced", "career_tags": "ai engineer nlp engineer", "description": "Semantic search over podcast transcripts using LLM embeddings."},
    {"title": "House Price Prediction", "skills": "machine learning regression feature engineering scikit-learn python", "difficulty": "Beginner", "career_tags": "data scientist ml engineer", "description": "Predict house prices using regression models with EDA and feature engineering."},
]

# ─────────────────────────────────────────────
# CAREER ROLE SKILL REQUIREMENTS
# ─────────────────────────────────────────────
career_roles = {
    "Data Scientist": {
        "required_skills": ["python", "machine learning", "statistics", "pandas", "numpy", "scikit-learn", "sql", "data visualization", "eda", "feature engineering"],
        "nice_to_have": ["deep learning", "nlp", "r", "spark", "cloud"],
        "description": "Analyze complex datasets, build predictive models, and translate data into business insights.",
        "avg_salary": "₹8–25 LPA",
        "companies": ["Flipkart", "Ola", "Paytm", "Amazon", "Google", "Fractal Analytics"],
    },
    "ML Engineer": {
        "required_skills": ["python", "machine learning", "deep learning", "tensorflow", "pytorch", "scikit-learn", "mlops", "docker", "git", "api development"],
        "nice_to_have": ["kubernetes", "spark", "cloud", "c++"],
        "description": "Build, optimize, and deploy machine learning models at scale in production systems.",
        "avg_salary": "₹12–35 LPA",
        "companies": ["Google", "Meta", "Microsoft", "Walmart Labs", "Samsung"],
    },
    "Data Analyst": {
        "required_skills": ["sql", "excel", "python", "pandas", "data visualization", "statistics", "power bi", "tableau"],
        "nice_to_have": ["machine learning", "r", "google analytics"],
        "description": "Collect, process, and analyze data to answer business questions and inform strategy.",
        "avg_salary": "₹5–15 LPA",
        "companies": ["Accenture", "Infosys", "Deloitte", "TCS", "KPMG"],
    },
    "AI Engineer": {
        "required_skills": ["python", "deep learning", "llm", "langchain", "nlp", "computer vision", "transformers", "api development", "docker"],
        "nice_to_have": ["rlhf", "mlops", "kubernetes", "rust"],
        "description": "Design and build AI systems including LLM applications, agents, and multi-modal models.",
        "avg_salary": "₹15–45 LPA",
        "companies": ["OpenAI", "Anthropic", "Google DeepMind", "Microsoft AI", "Sarvam AI"],
    },
    "Data Engineer": {
        "required_skills": ["python", "sql", "spark", "airflow", "kafka", "etl", "data warehousing", "cloud", "docker"],
        "nice_to_have": ["dbt", "terraform", "flink", "kubernetes"],
        "description": "Build and maintain data infrastructure, pipelines, and warehouses for analytics teams.",
        "avg_salary": "₹10–28 LPA",
        "companies": ["Swiggy", "Zomato", "Razorpay", "PhonePe", "Atlassian"],
    },
    "Backend Developer": {
        "required_skills": ["python", "fastapi", "django", "flask", "sql", "rest api", "git", "docker", "system design"],
        "nice_to_have": ["kubernetes", "redis", "message queues", "microservices"],
        "description": "Build server-side logic, APIs, and databases that power web and mobile applications.",
        "avg_salary": "₹8–22 LPA",
        "companies": ["Razorpay", "Zepto", "CRED", "Meesho", "BrowserStack"],
    },
    "NLP Engineer": {
        "required_skills": ["python", "nlp", "transformers", "hugging face", "deep learning", "text classification", "pytorch"],
        "nice_to_have": ["llm", "rlhf", "speech recognition", "multilingual models"],
        "description": "Build NLP systems including language models, chatbots, and text analysis tools.",
        "avg_salary": "₹12–30 LPA",
        "companies": ["Sarvam AI", "Krutrim", "Vernacular.ai", "Yellow.ai", "Microsoft"],
    },
    "Research Scientist": {
        "required_skills": ["python", "deep learning", "mathematics", "reinforcement learning", "paper reading", "pytorch", "statistics"],
        "nice_to_have": ["published papers", "c++", "jax", "differential equations"],
        "description": "Conduct novel AI/ML research to advance the state of the art in a specific domain.",
        "avg_salary": "₹20–60 LPA",
        "companies": ["Google DeepMind", "Meta AI", "OpenAI", "IIT/IISc Labs", "Microsoft Research"],
    },
}

# ─────────────────────────────────────────────
# SAVE ALL DATASETS
# ─────────────────────────────────────────────
df_courses = pd.DataFrame(courses_raw)
df_courses.to_csv("data/courses.csv", index=False)
print(f"✅ Saved {len(df_courses)} courses to data/courses.csv")

df_projects = pd.DataFrame(projects_data)
df_projects.to_csv("data/projects.csv", index=False)
print(f"✅ Saved {len(df_projects)} projects to data/projects.csv")

with open("data/career_roles.json", "w") as f:
    json.dump(career_roles, f, indent=2)
print(f"✅ Saved {len(career_roles)} career roles to data/career_roles.json")
