# 📰 Fake News Detection – End-to-End Machine Learning System

**AIC354 Machine Learning Fundamentals – Assignment 4 (Semester Project)**
COMSATS University Islamabad, Lahore Campus · Fall 2026 · Instructor: Dr. Rao Muhammad Adeel Nawab
Developed by **Zain Aftab** (FA24-BSE-155)

🌐 **Live Web App:** https://zain-fake-news-detection.streamlit.app

## Problem

Binary text classification: given an English news article (title and/or body), predict whether it is **Fake** or **Real**.

## Dataset

**ISOT Fake News Dataset** (University of Victoria) – full dataset, 44,898 articles (23,481 Fake + 21,417 Real), included as `dataset/ISOT_Fake_News_Dataset.zip`.
Original source: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

Preprocessing: title + text combined, 5,793 duplicate articles removed, **data leakage removed** (the `CITY (Reuters) -` dateline that appears in 99% of real articles, and the `subject` column), URLs/symbols/numbers/stopwords removed, lowercased.

## Approach

- **Feature extraction:** TF-IDF Vectorizer (5,000 words, min_df = 3)
- **Evaluation:** stratified train-test split, 80% / 20% (31,280 / 7,820 articles)
- **Algorithms compared:** Baseline + 6 machine learning algorithms

## Results (testing data)

| Rank | Model | Accuracy | Precision (Fake) | Recall (Fake) | F1 (Fake) | Training Time |
|---|---|---|---|---|---|---|
| 1 | **Linear SVM** | **0.9835** | 0.9862 | 0.9777 | **0.9819** | 0.43 s |
| 2 | Logistic Regression | 0.9802 | 0.9855 | 0.9710 | 0.9782 | 0.19 s |
| 3 | Random Forest | 0.9777 | 0.9869 | 0.9643 | 0.9754 | 33.4 s |
| 4 | Decision Tree | 0.9364 | 0.9349 | 0.9257 | 0.9303 | 43.2 s |
| 5 | Multinomial Naive Bayes | 0.9303 | 0.9189 | 0.9299 | 0.9244 | 0.07 s |
| 6 | K-Nearest Neighbors | 0.8849 | 0.9139 | 0.8266 | 0.8680 | 0.03 s |
| 7 | Baseline (most frequent) | 0.5421 | 0.0000 | 0.0000 | 0.0000 | 0.01 s |

The best model (**Linear SVM**) is deployed.

## Repository Structure

```
Fake_News_Detection.ipynb      # full notebook (deployment link at the top)
Fake_News_Detection.html       # HTML export of the executed notebook
dataset/
  ISOT_Fake_News_Dataset.zip   # full dataset (Fake.csv + True.csv)
tfidf_vectorizer.pkl           # trained TF-IDF vectorizer
best_model.pkl                 # best trained model (Linear SVM)
trained_models/                # other trained models (KNN and Random Forest are too large for GitHub, re-create by running the notebook)
streamlit-app/
  app.py                       # Streamlit web application
  requirements.txt
  tfidf_vectorizer.pkl
  best_model.pkl
```

## Run Locally

```bash
pip install -r streamlit-app/requirements.txt
streamlit run streamlit-app/app.py
```

To re-run the notebook, open `Fake_News_Detection.ipynb` in Jupyter or Google Colab and run all cells. On Colab the dataset is downloaded automatically from this repository.

## Deployment

Deployed on **Streamlit Community Cloud** from this repository (main file path: `streamlit-app/app.py`). Every push to `main` redeploys the app automatically.
