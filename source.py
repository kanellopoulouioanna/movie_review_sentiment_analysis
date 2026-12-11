
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score
from sklearn.neural_network import MLPClassifier
import time

nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')

# Load the dataset
df = pd.read_csv("imdb_master.csv", encoding='latin1')
df = df[df['label'] != 'unsup'].sample(10000)  # Keep a random sample of 10,000 rows excluding 'unsup' (only pos/neg)

# Preprocess / clean movie reviews
stemmer = PorterStemmer()  # Strip word suffixes to find the root/stem
stop_words = set(stopwords.words('english'))  # Set of low-information words (stopwords)

def preprocess(text):
    tokens = word_tokenize(str(text).lower())  # Tokenize each sentence, convert to string and lowercase
    filtered_tokens = [word for word in tokens if word.isalnum() and word not in stop_words]
    stemmed_tokens = [stemmer.stem(word) for word in filtered_tokens]  # Tokens after stemming
    return ' '.join(stemmed_tokens)  # Join kept tokens back into a string

preprocessed_reviews = df['review'].apply(preprocess)  # Preprocess / clean the review column of the dataset

# TF-IDF vectorization: convert text (reviews) into numerical feature vectors
vectorizer = TfidfVectorizer(max_features=10000)  # Keep the top 10,000 frequent words (10,000 columns per sample)
X = vectorizer.fit_transform(preprocessed_reviews)  # Create feature vectors from cleaned reviews as model input

y = df['label'].map({'pos': 1, 'neg': 0})  # Target labels (positive / negative) mapped to numeric values

# Split data into training and test sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train SVM model
start_train_svm = time.time()  # Start timer to measure model training duration
svm_model = LinearSVC()  # Initialize linear SVM classifier
svm_model.fit(X_train, y_train)  # Train model on training data
end_train_svm = time.time()

svm_train_time = end_train_svm - start_train_svm  # Calculate training time

start_pred_svm = time.time()  # Start timer to measure model prediction duration
y_pred_svm = svm_model.predict(X_test)  # Predict review labels on test set using SVM
end_pred_svm = time.time()

svm_avg_pred_time = (end_pred_svm - start_pred_svm) / X_test.shape[0]  # Average inference time per review

print("\n ● Classification Results for SVM Model")
print("\nAccuracy:", accuracy_score(y_test, y_pred_svm))
print(classification_report(y_test, y_pred_svm))  # Print precision, recall, and f1-score for the SVM model
print(f"SVM Model Training Time: {svm_train_time:.4f} sec")
print(f"Average Inference Time per Review (SVM): {svm_avg_pred_time:.6f} sec")

# Train Neural Network model
start_train_nn = time.time()
nn_model = MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=42)  # MLP with 100 hidden units and max 300 iterations
nn_model.fit(X_train, y_train)  # Train model on the same dataset as the SVM model
end_train_nn = time.time()

nn_train_time = end_train_nn - start_train_nn  # Total training time for the NN model

start_pred_nn = time.time()
y_pred_nn = nn_model.predict(X_test)  # Predict review labels on test set using NN
end_pred_nn = time.time()

nn_avg_pred_time = (end_pred_nn - start_pred_nn) / X_test.shape[0]  # Average inference time per review

print("\n")
print("\n ● Classification Results for Neural Network Model")
print(f"\nAccuracy: {accuracy_score(y_test, y_pred_nn)} ")
print(classification_report(y_test, y_pred_nn))
print(f"NN Model Training Time: {nn_train_time:.4f} sec")
print(f"Average Inference Time per Review (NN): {nn_avg_pred_time:.6f} sec")