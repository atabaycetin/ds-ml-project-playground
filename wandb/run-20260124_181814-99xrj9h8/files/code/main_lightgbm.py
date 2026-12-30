import re
import html
import torch
import wandb
import random
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from lightgbm import LGBMClassifier

import nltk
from nltk.corpus import stopwords as sw
# Ensure stopwords are downloaded
try:
    sw.words('english')
except LookupError:
    nltk.download('stopwords')

# set to true if you want to save to wandb
wandb_flag = True

run_config = {
    "project_name": "DSML - Assignment",
    "model_name": "LGBMClassifier",
    "preproc_dev": True,
    "preproc_eval": True,
    "seed": 42,
    "test_size": 0.2,
    "analyzer": "char_wb",
    "tfidf_word_ngram": (1, 3),
    "tfidf_char_ngram": (3, 5),
    "tfidf_min_df": 3,
    "lgbm_num_leaves": 31,
    "lgbm_learning_rate": 0.1,
    "lgbm_n_estimators": 100,
    "lgbm_class_weight": "balanced"
}


# set all seeds
SEED = run_config["seed"]
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)


def clean_html(line: str):
    return html.unescape(line)

def clean_text(line: str):
    if pd.isna(line):
        return ""
    line = clean_html(line)
    line = re.sub(r"[^a-zA-Z0-9\s'-]", ' ', line)
    
    return line


# read development.csv
df_dev = pd.read_csv('development.csv')

# fill the rows that contain NaN values with empty string ""
df_dev = df_dev.fillna("")

# they are all strings. Let's convert them
df_dev['source'] = df_dev['source'].astype("string")
df_dev['title'] = df_dev['title'].astype("string")
df_dev['article'] = df_dev['article'].astype("string")

# Simple text concatenation (no cleaning function in your provided snippet)
X = df_dev['source'].apply(clean_text) + " " + \
    df_dev['title'].apply(clean_text) + " " + \
    df_dev['article'].apply(clean_text)
y = df_dev['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=run_config["test_size"], 
    random_state=SEED, 
    stratify=y
)

features = FeatureUnion([
    ("word_tfidf", TfidfVectorizer(ngram_range=run_config["tfidf_word_ngram"], min_df=3, stop_words="english")),
    ("char_tfidf", TfidfVectorizer(analyzer=run_config["analyzer"], ngram_range=run_config["tfidf_char_ngram"], min_df=3))
])

pipeline_lgbm = Pipeline([
    ('tfidf', features),
    ('clf', LGBMClassifier( num_leaves=run_config["lgbm_num_leaves"],
                            learning_rate=run_config["lgbm_learning_rate"],
                            n_estimators=run_config["lgbm_n_estimators"],
                            class_weight=run_config["lgbm_class_weight"],
                            random_state=SEED,
                            n_jobs=-1,
                            ))
                            ])

model = pipeline_lgbm
run_config["model_name"] = type(model.named_steps['clf']).__name__

if wandb_flag:
    # initialize wandb
    wandb.init(
        project=run_config["project_name"], 
        config=run_config, 
        name=f"{run_config['model_name']}",
        save_code=True
    )
    if wandb.run:
        run_config.update(wandb.config) # I'm planning to use sweeps

print(f"Training the model on {(1-run_config['test_size'])*100}% of the data")

# run the model on test set
model.fit(X_train, y_train)

val_preds = model.predict(X_test)

f1_macro = f1_score(y_test, val_preds, average='macro')
c_mat = confusion_matrix(y_test, val_preds)

print(f"LGBM f1-score macro: {f1_macro:.4f}")
print("\nClassification report:\n")
print(classification_report(y_test, val_preds))
print("\nConfusion matrix:\n")
print(c_mat)

if wandb_flag:
    wandb.log({
        "f1_macro": f1_macro,
        "classification_report": classification_report(y_test, val_preds, output_dict=True),
        "confusion_matrix": c_mat
    })

# evaluate on evaluation.csv and create submission.csv
df_eval = pd.read_csv('evaluation.csv')
df_eval = df_eval.fillna("")

X_eval = (
    df_eval['source'].apply(clean_text) + " " + 
    df_eval['title'].apply(clean_text) + " " + 
    df_eval['article'].apply(clean_text)
)

print("Training the model on the entire dataset")
model.fit(X, y)

print("Evaluating")
predictions = model.predict(X_eval)

submission = pd.DataFrame({
    'Id': df_eval['Id'],
    'Predicted': predictions
})

print("Saving submission.csv locally")
submission.to_csv('submission_lightgbm.csv', index=False)

if wandb_flag:
    print("Uploading submission.csv to WanDB")
    wandb.save('submission_lightgbm.csv')
    wandb.finish()

from sklearn.feature_extraction.text import CountVectorizer

# ---------------------------------------------------------
# 1. Inspect the "0 vs 5" Confusion
# ---------------------------------------------------------
print("--- ERROR FORENSICS: CLASS 5 MISTAKEN FOR CLASS 0 ---")

# Find indices where True Label is 5 but Predicted is 0
errors_5_as_0 = X_test[(y_test == 5) & (val_preds == 0)]

# Print the first 5 examples
print(f"\nFound {len(errors_5_as_0)} articles from Class 5 predicted as 0.")
print("Here are 5 examples of text that confused the model:\n")
for i, text in enumerate(errors_5_as_0.head(5)):
    print(f"Example {i+1}: {text[:300]}...") # Printing first 300 chars
    print("-" * 50)

# ---------------------------------------------------------
# 2. Extract Keywords Driving the Confusion
# ---------------------------------------------------------
print("\n--- KEYWORD ANALYSIS ---")

def get_top_keywords(texts, n=10):
    vec = CountVectorizer(stop_words='english').fit(texts)
    bag_of_words = vec.transform(texts)
    sum_words = bag_of_words.sum(axis=0) 
    words_freq = [(word, sum_words[0, idx]) for word, idx in vec.vocabulary_.items()]
    words_freq = sorted(words_freq, key = lambda x: x[1], reverse=True)
    return words_freq[:n]

# Get keywords for True Class 0 (The dominator)
try:
    keywords_0 = get_top_keywords(X_test[y_test == 0])
    print(f"\nTop words in True Class 0: {[w[0] for w in keywords_0]}")

    # Get keywords for True Class 5 (The victim)
    keywords_5 = get_top_keywords(X_test[y_test == 5])
    print(f"Top words in True Class 5: {[w[0] for w in keywords_5]}")

    # Get keywords specifically in the ERRORS (Class 5s that looked like 0)
    if len(errors_5_as_0) > 0:
        keywords_errors = get_top_keywords(errors_5_as_0)
        print(f"Top words in the ERROR group (5 predicted as 0): {[w[0] for w in keywords_errors]}")
except ValueError:
    print("Not enough data to extract keywords.")