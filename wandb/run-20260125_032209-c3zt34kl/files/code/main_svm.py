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
    "tfidf_analyzer1": 'word',
    "tfidf_analyzer1": 'char_wb',
    "tfidf_word_ngram": (1, 4),
    "tfidf_char_ngram": (3, 5),
    "tfidf_word_min_df": 3,
    "tfidf_char_min_df": 3,
    "svm_class_weight": "balanced",
    "svm_C": 0.1,
}


# set all seeds
SEED = run_config["seed"]
random.seed(SEED)
np.random.seed(SEED)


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

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)


pipeline_svm = Pipeline([
    ("features", FeatureUnion([("word", TfidfVectorizer(ngram_range=(1, 4),
                                                        stop_words="english",
                                                        min_df=3,
                                                        sublinear_tf=True)),
                               ("char", TfidfVectorizer(analyzer="char_wb",
                                                        ngram_range=(3, 5),
                                                        min_df=3,
                                                        sublinear_tf=True)),])),
    ("clf", CalibratedClassifierCV(estimator=LinearSVC(class_weight="balanced", 
                                                       C=0.1, 
                                                       random_state=SEED)))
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

# evaluate on evaluation.csv and create submission.csv
df_eval = pd.read_csv('evaluation.csv')
df_eval = df_eval.fillna("")

X_eval = (
    df_eval['title'].apply(lambda l: html.unescape(l)) + " " + 
    df_eval['source'] + " " + 
    df_eval['article']
)

print("Training the model on the entire dataset")
model.fit(X, y)

print("Evaluating")
predictions = model.predict(X_eval)

submission = pd.DataFrame({
    'Id': df_eval['Id'],
    'Predicted': predictions
})

# I prefer saving submission files with wandb id to make it easier to track
if wandb_flag and wandb.run is not None:
    submission_filename = f"submission_{wandb.run.id}_SVM.csv"
else:
    submission_filename = "submission_svm.csv"

print(f"Saving {submission_filename} locally")
submission.to_csv(submission_filename, index=False)

if wandb_flag:
    print(f"Uploading {submission_filename} to WanDB")
    wandb.save(submission_filename)
    wandb.finish()
