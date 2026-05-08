# Assignment 2: Comparative Analysis of ML Algorithms

Implementation and comparison of KNN, Decision Tree, and Naive Bayes on CSV and Image data.

## Project: Resume Screener + Digit Recognition

### Part A: CSV Data - Resume Classification

| Algorithm | Accuracy | Precision | Recall | F1-Score |
|-----------|----------|-----------|--------|----------|
| KNN | 100.0% | 100.0% | 100.0% | 100.0% |
| Decision Tree | 99.67% | 99.68% | 99.67% | 99.67% |
| Naive Bayes | 100.0% | 100.0% | 100.0% | 100.0% |

- **Dataset:** Resume Dataset — 1,500 resumes, 10 job categories
- **Vectorizer:** TF-IDF (5,000 features)

### Part B: Image Data - Handwritten Digit Recognition

| Algorithm | Accuracy | Precision | Recall | F1-Score |
|-----------|----------|-----------|--------|----------|
| KNN | 96.94% | 96.97% | 96.94% | 96.93% |
| Decision Tree | 84.17% | 84.69% | 84.17% | 84.23% |
| Naive Bayes | 76.67% | 82.98% | 76.67% | 76.38% |

- **Dataset:** Sklearn Digits Dataset — 1,797 images (8x8 pixels)

### Key Findings
- KNN performs best on both CSV and Image data
- Decision Tree overfits slightly on CSV but underperforms on images
- Naive Bayes is fast but least accurate on image data

## Tech Stack
- Python, Scikit-Learn, Flask
- KNeighborsClassifier, DecisionTreeClassifier, MultinomialNB, GaussianNB
- HTML/CSS/JavaScript frontend

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models
python3 train_model.py

# 3. Run Flask app
python3 app.py
```

App runs at: http://127.0.0.1:5001

## Project Structure
```
resume_screener/
├── train_model.py          # Trains KNN, DT, NB on CSV + Image data
├── app.py                  # Flask backend with algorithm selection
├── requirements.txt
├── ResumeDataset.csv       # Resume dataset
├── models/                 # Saved models and stats
├── templates/
│   ├── index.html          # Main page with algorithm selector + tabs
│   └── dashboard.html      # Comparative analysis dashboard
└── static/
    ├── css/style.css
    └── js/main.js
```

## Features
- Algorithm selector (KNN / Decision Tree / Naive Bayes)
- Tab-based interface for CSV and Image prediction
- Live comparison showing all algorithms' predictions side-by-side
- Dashboard with comparison tables and visual accuracy bars
- Resume upload (PDF/TXT) or text input
- Drawing canvas for digit recognition
