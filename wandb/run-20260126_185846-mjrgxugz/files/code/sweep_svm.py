import html
import wandb
import random
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report, confusion_matrix

# set to true to save to wandb
wandb_flag = True

run_config = {
    "project_name": "DSML - Assignment",
    "model_name": "LinearSVC",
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
    "svm_class_weight": "balanced",
    "svm_C": 0.1,
    "CCCV_n_jobs": 4
}


# set all seeds
random.seed(run_config["seed"])
np.random.seed(run_config["seed"])


# read development.csv
df_dev = pd.read_csv('development.csv', na_values=['\\N', ''])

print("Number of NaN values:", df_dev.isna().any(axis=1).sum())

df_dev['source'] = df_dev['source'].astype("string")
df_dev['title'] = df_dev['title'].astype("string")
df_dev['article'] = df_dev['article'].astype("string")

# remove NaN
df_dev = df_dev.fillna("")
print("Number of NaN values after fillna:", df_dev.isna().any(axis=1).sum())


# create X and y for training
X = df_dev['title'].apply(lambda l: html.unescape(l)) + " " + \
    df_dev['source'] + " " + \
    df_dev['article']

y = df_dev['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=run_config["seed"], stratify=y)


pipeline_svm = Pipeline([
    ("features", FeatureUnion([("word", TfidfVectorizer(analyzer=run_config["tfidf_analyzer1"],
                                                        ngram_range=[3, 5],
                                                        stop_words=run_config["tfidf_word_stopwords"],

                                                        min_df=run_config["tfidf_word_min_df"],
                                                        max_df=run_config["tfidf_word_max_df"],

                                                        sublinear_tf=run_config["tfidf_word_sublinear_tf"])),

                               ("char", TfidfVectorizer(analyzer=run_config["tfidf_analyzer2"],
                                                        ngram_range=run_config["tfidf_char_ngram"],

                                                        min_df=run_config["tfidf_char_min_df"],
                                                        max_df=run_config["tfidf_char_max_df"],
                                                        
                                                        sublinear_tf=run_config["tfidf_char_sublinear_tf"])),])),

    ("clf", CalibratedClassifierCV(estimator=LinearSVC(class_weight=run_config["svm_class_weight"],
                                                       C=run_config["svm_C"],
                                                       random_state=run_config["seed"]),
                                   n_jobs=run_config["CCCV_n_jobs"]))
])

model = pipeline_svm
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

print(f"SVM f1-score macro: {f1_macro:.4f}")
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
    wandb.finish()
