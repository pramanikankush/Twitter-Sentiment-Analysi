# Twitter Sentiment Analysis using Python

A machine learning project that analyzes Twitter data to classify tweets as positive or negative sentiment using multiple classification algorithms.

## 📋 Project Overview

This project implements sentiment analysis on Twitter data using three different machine learning algorithms:
- Bernoulli Naive Bayes
- Support Vector Machine (SVM)
- Logistic Regression

## 🔧 Cell-by-Cell Explanation

### **Cell 1: Import Libraries**
```python
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
```
**Purpose:** Imports all necessary libraries for data manipulation, machine learning, and evaluation.

### **Cell 2: Load Dataset**
```python
df = pd.read_csv('training.1600000.processed.noemoticon.csv.zip', encoding='latin-1', header=None)
df = df[[0, 5]]
df.columns = ['sentiment', 'text']
df['sentiment'] = df['sentiment'].replace({0: 'negative', 4: 'positive'})
```
**Purpose:** 
- Loads the Sentiment140 dataset (1.6M tweets)
- Selects only sentiment (column 0) and text (column 5) columns
- Converts numeric labels (0,4) to readable labels ('negative', 'positive')

### **Cell 3: Filter Sentiments**
```python
df = df[df['sentiment'].isin(['negative', 'positive'])]
df['sentiment'].value_counts()
```
**Purpose:** 
- Keeps only positive and negative sentiments (removes neutral if any)
- Shows balanced dataset: 800,000 negative + 800,000 positive tweets

### **Cell 4: Text Preprocessing**
```python
import re

def clean_text(text):
    text = re.sub(r'http\S+', '', text)  # Remove URLs
    text = re.sub(r'@\w+', '', text)     # Remove mentions
    text = re.sub(r'[^a-zA-Z\s]', '', text)  # Keep only letters
    return text.lower().strip()

df['clean_text'] = df['text'].apply(clean_text)
```
**Purpose:** 
- Removes URLs, mentions (@username), and special characters
- Converts to lowercase and removes extra spaces
- Creates clean text for better model performance

### **Cell 5: Train-Test Split**
```python
X_train, X_test, y_train, y_test = train_test_split(df['clean_text'], df['sentiment'], test_size=0.2, random_state=42)
```
**Purpose:** 
- Splits data into 80% training (1.28M tweets) and 20% testing (320K tweets)
- Uses random_state=42 for reproducible results

### **Cell 6: Text Vectorization**
```python
tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1,2), stop_words='english')
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)
```
**Purpose:** 
- Converts text to numerical features using TF-IDF
- Uses top 10,000 features, 1-2 word combinations (unigrams + bigrams)
- Removes common English stop words

### **Cell 7: Bernoulli Naive Bayes Model**
```python
bnb = BernoulliNB()
bnb.fit(X_train_tfidf, y_train)
y_pred_bnb = bnb.predict(X_test_tfidf)
```
**Purpose:** 
- Trains Bernoulli Naive Bayes classifier
- Achieves ~76% accuracy
- Good baseline model for text classification

### **Cell 8: Support Vector Machine Model**
```python
svm = LinearSVC()
svm.fit(X_train_tfidf, y_train)
y_pred_svm = svm.predict(X_test_tfidf)
```
**Purpose:** 
- Trains Linear SVM classifier
- Achieves ~77% accuracy
- Better performance than Naive Bayes

### **Cell 9: Logistic Regression Model**
```python
lr = LogisticRegression()
lr.fit(X_train_tfidf, y_train)
y_pred_lr = lr.predict(X_test_tfidf)
```
**Purpose:** 
- Trains Logistic Regression classifier
- Achieves ~77% accuracy
- Often best performer for text classification

### **Cell 10: Sample Predictions**
```python
sample_tweets = [
    "I love this product!",
    "This is terrible.",
    "I'm neutral about this.",
    "I'm happy with this service.",
    "I'm disappointed with this product."
]
```
**Purpose:** 
- Tests all three models on sample tweets
- Demonstrates real-world usage
- Shows model predictions on new data

## 📊 Model Performance

| Model | Accuracy | Best For |
|-------|----------|----------|
| Bernoulli Naive Bayes | 76.2% | Fast training, baseline |
| Linear SVM | 77.3% | Good balance of speed/accuracy |
| Logistic Regression | 77.4% | Best overall performance |

## 🚀 How to Run

1. Download the Sentiment140 dataset: `training.1600000.processed.noemoticon.csv.zip`
2. Place it in the project directory
3. Run all cells in sequence
4. Compare model performances

## 📁 Dataset

- **Source:** Sentiment140 (Stanford)
- **Size:** 1.6 million tweets
- **Classes:** Positive (800K) + Negative (800K)
- **Format:** CSV with sentiment labels and tweet text

## 🔍 Key Features

- **Text Preprocessing:** URL/mention removal, lowercase conversion
- **Feature Engineering:** TF-IDF with unigrams and bigrams
- **Multiple Models:** Comparison of 3 different algorithms
- **Evaluation:** Accuracy scores and detailed classification reports
- **Real Testing:** Sample predictions on new tweets

## 💡 Potential Improvements

- Add more preprocessing (stemming, lemmatization)
- Try ensemble methods
- Use word embeddings (Word2Vec, GloVe)
- Implement deep learning models (LSTM, BERT)
- Handle class imbalance techniques