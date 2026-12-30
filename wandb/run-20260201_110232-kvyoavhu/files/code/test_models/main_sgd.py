import html
import nltk
import wandb
import random

import numpy as np
import pandas as pd

from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score, classification_report, confusion_matrix

try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('punkt')
    nltk.download('wordnet')
    nltk.download('omw-1.4')
from sklearn.base import BaseEstimator, TransformerMixin

class TextSelector(BaseEstimator, TransformerMixin):
    """
    Custom Transformer to handle the text concatenation logic 
    inside the pipeline.
    """
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # Applies your original text cleaning and concatenation logic
        return (X['title'].apply(lambda l: html.unescape(l)) + " " + 
                X['source'].apply(lambda l: html.unescape(l)) + " " + 
                X['article'].apply(lambda l: html.unescape(l)))

class CircularHourTransformer(BaseEstimator, TransformerMixin):
    """
    Parses timestamps and converts hours to a circular cosine feature.
    """
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # X is expected to be the dataframe. We select the timestamp column.
        ts_column = X['timestamp']
        
        # 1. Convert to datetime. errors='coerce' turns '0000-00-00' into NaT
        dt = pd.to_datetime(ts_column, errors='coerce')
        
        # 2. Extract hour. Fill NaT (invalid dates) with 0.0 (Midnight)
        hours = dt.dt.hour.fillna(0.0)
        
        # 3. Apply formula: cos(2 * pi * hour / 24.0)
        circular_hours = np.cos(2 * np.pi * hours / 24.0)
        
        # 4. Reshape to 2D array for sklearn compatibility
        return circular_hours.values.reshape(-1, 1)

class LemmaTokenizer(object):
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()

    def __call__(self, document):
        tokens = word_tokenize(document)
        lemmas = []
        for t in tokens:
            t = t.strip()
            lemma = self.lemmatizer.lemmatize(t)
            lemmas.append(lemma)
        return lemmas

# set to true to save to wandb
wandb_flag = True

run_config = {
    "project_name": 'DSML-Assignment',
    "model_name": 'SGDClassifier',
    "seed": 42,
    "test_size": 0.2,
    "preproc_dev": True,
    "preproc_eval": True,
    "tfidf_word_stopwords": 'english',
    "tfidf_analyzer1": 'word',
    "tfidf_analyzer2": 'char_wb',
    "tfidf_word_ngram": (1, 4),
    "tfidf_char_ngram": (3, 5),
    "tfidf_word_min_df": 3,
    "tfidf_char_min_df": 3,
    "tfidf_word_max_df": 1.0,
    "tfidf_char_max_df": 1.0,
    "tfidf_word_sublinear_tf": True,
    "tfidf_char_sublinear_tf": True,
    "sgd_class_weight": 'balanced',
    "sgd_loss": 'modified_huber',
    "sgd_penalty": 'l2',
    "sgd_alpha": 1e-4,
    "sgd_tol": 1e-5,
    "sgd_average": False,
    "sgd_learning_rate": 'optimal',
    "sgd_eta0": 0.01,
    "sgd_early_stopping": False,
    "save_submission": True
}

if wandb_flag:
    wandb.init(
        project=run_config["project_name"], 
        config=run_config, 
        name='Group_Aware_SGD',
        save_code=True
    )
    run_config.update(wandb.config)

sw = run_config.get("tfidf_word_stopwords", None)
if isinstance(sw, str) and sw.lower() == "none": sw = None
run_config["tfidf_word_stopwords"] = sw

# set seeds
random.seed(run_config["seed"])
np.random.seed(run_config["seed"])


# read development dataset. 
# there are sql dump na values along with empty cells, hence i pass both na value types to read_csv
df_dev = pd.read_csv('development.csv', na_values=['\\N', ''])

print("\nNumber of NaN values in development dataset:", df_dev.isna().any(axis=1).sum())

df_dev['source'] = df_dev['source'].astype("string")
df_dev['title'] = df_dev['title'].astype("string")
df_dev['article'] = df_dev['article'].astype("string")

# remove NaN
df_dev = df_dev.fillna("")
print("\nNumber of NaN values after cleansing:", df_dev.isna().any(axis=1).sum())


# create X and y for training
X = df_dev

y = df_dev['label']

# we need to split the data with GroupShuffleSplit to avoid article leakage
# because the article column has duplicates (but not the entire entry is the same)
groups = df_dev["article"]

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=run_config['seed'])
train_idx, test_idx = next(gss.split(X, y, groups))

y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

diff = (y_train.value_counts(normalize=True).sub(y_test.value_counts(normalize=True), fill_value=0).abs().sum())

print(f"\nSplit Balance Difference: {diff:.4f}")

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx] 
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

# typecasting correct input types due to input type mismatch errors when running sweeps
run_config["tfidf_word_max_df"] = float(run_config["tfidf_word_max_df"])
run_config["tfidf_word_ngram"] = tuple(run_config["tfidf_word_ngram"])
run_config["tfidf_char_max_df"] = float(run_config["tfidf_char_max_df"])
run_config["tfidf_char_ngram"] = tuple(run_config["tfidf_char_ngram"])


pipeline_sgd = Pipeline([
    ("features", FeatureUnion([("word", TfidfVectorizer(analyzer=run_config["tfidf_analyzer1"],
                                                        
                                                        tokenizer=LemmaTokenizer(),
                                                        token_pattern=None,

                                                        ngram_range=run_config["tfidf_word_ngram"],
                                                        
                                                        min_df=run_config["tfidf_word_min_df"],
                                                        max_df=run_config["tfidf_word_max_df"],

                                                        stop_words=run_config["tfidf_word_stopwords"],
                                                        sublinear_tf=run_config["tfidf_word_sublinear_tf"])),

                               ("char", TfidfVectorizer(analyzer=run_config["tfidf_analyzer2"],
                                                        ngram_range=run_config["tfidf_char_ngram"],

                                                        min_df=run_config["tfidf_char_min_df"],
                                                        max_df=run_config["tfidf_char_max_df"],

                                                        sublinear_tf=run_config["tfidf_char_sublinear_tf"])),])),

    ("clf", SGDClassifier(loss=run_config['sgd_loss'],
                          tol=run_config['sgd_tol'],
                          class_weight=run_config["sgd_class_weight"], 
                          penalty=run_config['sgd_penalty'],
                          alpha=run_config['sgd_alpha'],
                          eta0=run_config['sgd_eta0'],
                          learning_rate=run_config['sgd_learning_rate'],
                          average=run_config['sgd_average'],
                          early_stopping=run_config['sgd_early_stopping'],
                          random_state=run_config['seed']))
])

print(f"\nTraining the model on {(1-run_config['test_size'])*100}% of the data...")

# run the model on training set
pipeline_sgd.fit(X_train, y_train)

val_preds = pipeline_sgd.predict(X_test)

f1_macro = f1_score(y_test, val_preds, average='macro')
c_mat = confusion_matrix(y_test, val_preds)

print(f"\nSGD f1-score macro: {f1_macro:.4f}")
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

if run_config["save_submission"]:
    # evaluate on evaluation.csv and create submission.csv
    df_eval = pd.read_csv('evaluation.csv', na_values=['', '\\N'])
    df_eval = df_eval.fillna("")

    X_eval = (
        df_eval['title'].apply(lambda l: html.unescape(l)) + " " + 
        df_eval['source'].apply(lambda l: html.unescape(l)) + " " + 
        df_eval['article'].apply(lambda l: html.unescape(l))
    )

    print("\nTraining the model on the entire dataset...")
    pipeline_sgd.fit(X, y)

    print("\nEvaluating...")
    predictions = pipeline_sgd.predict(X_eval)

    submission = pd.DataFrame({
        'Id': df_eval['Id'],
        'Predicted': predictions
    })

    # I prefer saving submission files with wandb id to make it easier to track
    if wandb_flag and wandb.run is not None:
        submission_filename = f"submission_{wandb.run.id}_SGD.csv"
    else:
        submission_filename = "submission_SGD.csv"

    print(f"\nSaving {submission_filename} locally")
    submission.to_csv(submission_filename, index=False)

    if wandb_flag:
        print(f"\nUploading {submission_filename} to WanDB")
        wandb.save(submission_filename)
        wandb.finish()
