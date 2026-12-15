from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
from sklearn.linear_model import LogisticRegression
import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator 


ds = load_dataset("maxzoech/fever")
df_train = ds["train"].to_pandas()

train_split, val_split = train_test_split(df_train, test_size=0.2, stratify=df_train["label"], random_state=42)

print(train_split.shape, val_split.shape)

# Vectorization

claim_vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    max_features=50000
)

evidence_vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    max_features=50000
)

# fitting the train split to the vectorizers

claim_vectorizer.fit(train_split["claim"])
evidence_vectorizer.fit(train_split["evidence"])

# transforming the train and validation splits

claim_train_tfidf = claim_vectorizer.transform(train_split["claim"])
evidence_train_tfidf = evidence_vectorizer.transform(train_split["evidence"])
claim_val_tfidf = claim_vectorizer.transform(val_split["claim"])
evidence_val_tfidf = evidence_vectorizer.transform(val_split["evidence"])

# using hstack to combine the claim and evidence tfidf matrices
train_tfidf = hstack([claim_train_tfidf, evidence_train_tfidf])
val_tfidf = hstack([claim_val_tfidf, evidence_val_tfidf])

# getting the y_train and y_val labels
y_train = train_split["label"]
y_val = val_split["label"]

print(train_tfidf.shape, val_tfidf.shape, y_train.shape, y_val.shape)

#Training the model

model = LogisticRegression(max_iter=1000)
model.fit(train_tfidf, y_train)

#save the model and vectorizers
artifact_bundle = {
    "claim_vectorizer": claim_vectorizer,
    "evidence_vectorizer": evidence_vectorizer,
    "model": model,
    
}

val_data = {
    "val_tfidf": val_tfidf,
    "y_val": y_val
}

joblib.dump(artifact_bundle, "models/truthcheck.joblib")
joblib.dump(val_data, "models/val_data.joblib")

#fitting isotonic calibrator on validation split
iso_model = CalibratedClassifierCV(FrozenEstimator(model), method="isotonic")
iso_model.fit(val_tfidf, y_val)

joblib.dump({
    "claim_vectorizer": claim_vectorizer,
    "evidence_vectorizer": evidence_vectorizer,
    "model": iso_model
}, "models/truthcheck_calibrated_iso.joblib")

