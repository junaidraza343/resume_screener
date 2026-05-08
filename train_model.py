import pandas as pd
import numpy as np
import re
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.metrics import accuracy_score, classification_report, precision_score, recall_score, f1_score
from sklearn.datasets import load_digits

print("=" * 60)
print("ASSIGNMENT 2: Comparative Analysis of ML Algorithms")
print("Algorithms: KNN, Decision Tree, Naive Bayes")
print("=" * 60)

# ==========================================
# PART A: ALGORITHMS ON CSV (TABULAR) DATA
# ==========================================
print("\n" + "=" * 60)
print("PART A: Algorithms on CSV (Tabular) Data")
print("Dataset: Resume Classification")
print("=" * 60)

# ============ 1. Load Data ============
print("\nLoading data...")
df = pd.read_csv("ResumeDataset.csv")
print(f"Total resumes: {len(df)}")
print(f"Categories: {df['Category'].nunique()}")

# ============ 2. Text Preprocessing ============
def clean_resume(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'RT|cc', '', text)
    text = re.sub(r'#\S+', '', text)
    text = re.sub(r'@\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

print("Cleaning resumes...")
df["clean_resume"] = df["Resume"].apply(clean_resume)

# ============ 3. Encode Labels ============
le = LabelEncoder()
df["label"] = le.fit_transform(df["Category"])

# ============ 4. TF-IDF Vectorization ============
print("Vectorizing...")
tfidf = TfidfVectorizer(max_features=5000, stop_words="english")
X = tfidf.fit_transform(df["clean_resume"])
y = df["label"]

# ============ 5. Train/Test Split ============
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ============ 6. Train All Three Algorithms ============
csv_results = {}

# --- KNN ---
print("\n--- Training KNN on CSV data ---")
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_test)
csv_results["KNN"] = {
    "accuracy": round(accuracy_score(y_test, y_pred_knn) * 100, 2),
    "precision": round(precision_score(y_test, y_pred_knn, average='weighted') * 100, 2),
    "recall": round(recall_score(y_test, y_pred_knn, average='weighted') * 100, 2),
    "f1": round(f1_score(y_test, y_pred_knn, average='weighted') * 100, 2),
    "report": classification_report(y_test, y_pred_knn, target_names=le.classes_, output_dict=True),
}
print(f"KNN Accuracy: {csv_results['KNN']['accuracy']}%")

# --- Decision Tree ---
print("\n--- Training Decision Tree on CSV data ---")
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)
csv_results["Decision Tree"] = {
    "accuracy": round(accuracy_score(y_test, y_pred_dt) * 100, 2),
    "precision": round(precision_score(y_test, y_pred_dt, average='weighted') * 100, 2),
    "recall": round(recall_score(y_test, y_pred_dt, average='weighted') * 100, 2),
    "f1": round(f1_score(y_test, y_pred_dt, average='weighted') * 100, 2),
    "report": classification_report(y_test, y_pred_dt, target_names=le.classes_, output_dict=True),
}
print(f"Decision Tree Accuracy: {csv_results['Decision Tree']['accuracy']}%")

# --- Naive Bayes (MultinomialNB works with TF-IDF) ---
print("\n--- Training Naive Bayes on CSV data ---")
nb = MultinomialNB()
nb.fit(X_train, y_train)
y_pred_nb = nb.predict(X_test)
csv_results["Naive Bayes"] = {
    "accuracy": round(accuracy_score(y_test, y_pred_nb) * 100, 2),
    "precision": round(precision_score(y_test, y_pred_nb, average='weighted') * 100, 2),
    "recall": round(recall_score(y_test, y_pred_nb, average='weighted') * 100, 2),
    "f1": round(f1_score(y_test, y_pred_nb, average='weighted') * 100, 2),
    "report": classification_report(y_test, y_pred_nb, target_names=le.classes_, output_dict=True),
}
print(f"Naive Bayes Accuracy: {csv_results['Naive Bayes']['accuracy']}%")

# Print CSV comparison
print(f"\n{'='*60}")
print("CSV DATA COMPARISON")
print(f"{'='*60}")
print(f"{'Algorithm':<20} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
print("-" * 60)
for algo, res in csv_results.items():
    print(f"{algo:<20} {res['accuracy']:>9}% {res['precision']:>9}% {res['recall']:>9}% {res['f1']:>9}%")

# Save CSV models
joblib.dump(knn, "models/knn_csv_model.pkl")
joblib.dump(dt, "models/dt_csv_model.pkl")
joblib.dump(nb, "models/nb_csv_model.pkl")
joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")
joblib.dump(le, "models/label_encoder.pkl")

# ==========================================
# PART B: ALGORITHMS ON IMAGE DATA
# ==========================================
print("\n" + "=" * 60)
print("PART B: Algorithms on Image Data")
print("Dataset: Handwritten Digits (8x8 images)")
print("=" * 60)

# Load digits dataset
print("\nLoading Digits dataset...")
digits = load_digits()
X_img = digits.data
y_img = digits.target

print(f"Total images: {len(X_img)}")
print(f"Image shape: 8x8 pixels ({X_img.shape[1]} features)")
print(f"Classes: 10 digits (0-9)")

# Scale for KNN (important for distance-based)
scaler = StandardScaler()
X_img_scaled = scaler.fit_transform(X_img)

X_train_img, X_test_img, y_train_img, y_test_img = train_test_split(
    X_img_scaled, y_img, test_size=0.2, random_state=42
)

img_results = {}

# --- KNN on Images ---
print("\n--- Training KNN on Image data ---")
knn_img = KNeighborsClassifier(n_neighbors=3)
knn_img.fit(X_train_img, y_train_img)
y_pred_knn_img = knn_img.predict(X_test_img)
img_results["KNN"] = {
    "accuracy": round(accuracy_score(y_test_img, y_pred_knn_img) * 100, 2),
    "precision": round(precision_score(y_test_img, y_pred_knn_img, average='weighted') * 100, 2),
    "recall": round(recall_score(y_test_img, y_pred_knn_img, average='weighted') * 100, 2),
    "f1": round(f1_score(y_test_img, y_pred_knn_img, average='weighted') * 100, 2),
    "report": classification_report(y_test_img, y_pred_knn_img, output_dict=True),
}
print(f"KNN Image Accuracy: {img_results['KNN']['accuracy']}%")

# --- Decision Tree on Images ---
print("\n--- Training Decision Tree on Image data ---")
dt_img = DecisionTreeClassifier(random_state=42)
dt_img.fit(X_train_img, y_train_img)
y_pred_dt_img = dt_img.predict(X_test_img)
img_results["Decision Tree"] = {
    "accuracy": round(accuracy_score(y_test_img, y_pred_dt_img) * 100, 2),
    "precision": round(precision_score(y_test_img, y_pred_dt_img, average='weighted') * 100, 2),
    "recall": round(recall_score(y_test_img, y_pred_dt_img, average='weighted') * 100, 2),
    "f1": round(f1_score(y_test_img, y_pred_dt_img, average='weighted') * 100, 2),
    "report": classification_report(y_test_img, y_pred_dt_img, output_dict=True),
}
print(f"Decision Tree Image Accuracy: {img_results['Decision Tree']['accuracy']}%")

# --- Naive Bayes on Images (GaussianNB for continuous features) ---
print("\n--- Training Naive Bayes on Image data ---")
nb_img = GaussianNB()
nb_img.fit(X_train_img, y_train_img)
y_pred_nb_img = nb_img.predict(X_test_img)
img_results["Naive Bayes"] = {
    "accuracy": round(accuracy_score(y_test_img, y_pred_nb_img) * 100, 2),
    "precision": round(precision_score(y_test_img, y_pred_nb_img, average='weighted') * 100, 2),
    "recall": round(recall_score(y_test_img, y_pred_nb_img, average='weighted') * 100, 2),
    "f1": round(f1_score(y_test_img, y_pred_nb_img, average='weighted') * 100, 2),
    "report": classification_report(y_test_img, y_pred_nb_img, output_dict=True),
}
print(f"Naive Bayes Image Accuracy: {img_results['Naive Bayes']['accuracy']}%")

# Print Image comparison
print(f"\n{'='*60}")
print("IMAGE DATA COMPARISON")
print(f"{'='*60}")
print(f"{'Algorithm':<20} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
print("-" * 60)
for algo, res in img_results.items():
    print(f"{algo:<20} {res['accuracy']:>9}% {res['precision']:>9}% {res['recall']:>9}% {res['f1']:>9}%")

# Save image models
joblib.dump(knn_img, "models/knn_img_model.pkl")
joblib.dump(dt_img, "models/dt_img_model.pkl")
joblib.dump(nb_img, "models/nb_img_model.pkl")
joblib.dump(scaler, "models/image_scaler.pkl")

# ==========================================
# SAVE ALL STATS
# ==========================================
categories = list(le.classes_)
stats = {
    "total_resumes": len(df),
    "num_categories": len(categories),
    "categories": categories,
    "category_counts": df["Category"].value_counts().to_dict(),
    "csv_results": csv_results,
    "img_results": img_results,
    "total_images": len(X_img),
    "image_size": "8x8",
}
joblib.dump(stats, "models/model_stats.pkl")

# Best models for prediction
best_csv = max(csv_results, key=lambda k: csv_results[k]["accuracy"])
best_img = max(img_results, key=lambda k: img_results[k]["accuracy"])

joblib.dump(best_csv, "models/best_csv_algo.pkl")
joblib.dump(best_img, "models/best_img_algo.pkl")

print(f"\n{'='*60}")
print("FINAL SUMMARY")
print(f"{'='*60}")
print(f"Best CSV Algorithm:   {best_csv} ({csv_results[best_csv]['accuracy']}%)")
print(f"Best Image Algorithm: {best_img} ({img_results[best_img]['accuracy']}%)")
print(f"{'='*60}")
print("\nAll models saved. Ready for Flask integration.")
