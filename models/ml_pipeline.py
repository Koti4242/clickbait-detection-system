import os
import pandas as pd
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity

# We will use TF-IDF + Cosine Similarity for Title-Transcript similarity
# to avoid heavy PyTorch/transformers dependencies on local Windows setups with long path limitations.
similarity_model = None

class ClickbaitPipeline:
    def __init__(self, model_dir='models/saved'):
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)
        self.vectorizer = None
        self.lr_model = None
        self.rf_model = None
        self.mlp_model = None
        self.performance = {}
        self._load_models_if_exist()
        
    def _load_models_if_exist(self):
        try:
            with open(os.path.join(self.model_dir, 'vectorizer.pkl'), 'rb') as f:
                self.vectorizer = pickle.load(f)
            with open(os.path.join(self.model_dir, 'lr_model.pkl'), 'rb') as f:
                self.lr_model = pickle.load(f)
            with open(os.path.join(self.model_dir, 'rf_model.pkl'), 'rb') as f:
                self.rf_model = pickle.load(f)
            with open(os.path.join(self.model_dir, 'mlp_model.pkl'), 'rb') as f:
                self.mlp_model = pickle.load(f)
            with open(os.path.join(self.model_dir, 'performance.pkl'), 'rb') as f:
                self.performance = pickle.load(f)
        except Exception as e:
            print("Models not found or failed to load. Will need training.", e)

    def train(self, data_path='data/synthetic_dataset.csv'):
        print(f"Training models on {data_path}...")
        df = pd.read_csv(data_path)
        
        # Simple text feature combining title and description
        df['text'] = df['title'].fillna('') + ' ' + df['description'].fillna('') + ' ' + df['ocr_text'].fillna('')
        
        X_text = df['text']
        y = df['label']
        
        X_train, X_test, y_train, y_test = train_test_split(X_text, y, test_size=0.2, random_state=42)
        
        # TF-IDF Vectorization
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)
        
        # Train Baseline 1: Logistic Regression
        self.lr_model = LogisticRegression(max_iter=1000)
        self.lr_model.fit(X_train_vec, y_train)
        self._evaluate(self.lr_model, X_test_vec, y_test, 'Logistic Regression')
        
        # Train Baseline 2: Random Forest
        self.rf_model = RandomForestClassifier(n_estimators=50, random_state=42)
        self.rf_model.fit(X_train_vec, y_train)
        self._evaluate(self.rf_model, X_test_vec, y_test, 'Random Forest')
        
        # Train Baseline 3: MLP
        self.mlp_model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
        self.mlp_model.fit(X_train_vec, y_train)
        self._evaluate(self.mlp_model, X_test_vec, y_test, 'MLP')
        
        self._save_models()
        print("Training complete!")

    def _evaluate(self, model, X_test, y_test, name):
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else y_pred
        
        self.performance[name] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_prob)
        }

    def _save_models(self):
        with open(os.path.join(self.model_dir, 'vectorizer.pkl'), 'wb') as f:
            pickle.dump(self.vectorizer, f)
        with open(os.path.join(self.model_dir, 'lr_model.pkl'), 'wb') as f:
            pickle.dump(self.lr_model, f)
        with open(os.path.join(self.model_dir, 'rf_model.pkl'), 'wb') as f:
            pickle.dump(self.rf_model, f)
        with open(os.path.join(self.model_dir, 'mlp_model.pkl'), 'wb') as f:
            pickle.dump(self.mlp_model, f)
        with open(os.path.join(self.model_dir, 'performance.pkl'), 'wb') as f:
            pickle.dump(self.performance, f)

    def predict_text(self, title, description, ocr_text):
        """Returns the probability of clickbait using the RF model."""
        if not self.rf_model or not self.vectorizer:
            return 0.5
            
        text = f"{title} {description} {ocr_text}"
        vec = self.vectorizer.transform([text])
        prob = self.rf_model.predict_proba(vec)[0][1]
        return prob
        
    def calculate_title_transcript_similarity(self, title, transcript):
        """Calculates semantic similarity between Title and Transcript using TF-IDF."""
        if not self.vectorizer or not transcript:
            return None
            
        try:
            # Use TF-IDF vectorizer trained on the corpus
            vec1 = self.vectorizer.transform([title])
            vec2 = self.vectorizer.transform([transcript[:2000]]) # Limit length
            
            # Compute cosine similarity
            similarity = cosine_similarity(vec1, vec2)[0][0]
            return max(0.0, min(1.0, float(similarity))) # clamp 0-1
        except Exception as e:
            print(f"Similarity error: {e}")
            return None

# Singleton instance
pipeline = ClickbaitPipeline()
