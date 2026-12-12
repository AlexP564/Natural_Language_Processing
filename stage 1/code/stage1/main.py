import pandas as pd
import numpy as np
import spacy
from scipy.sparse import hstack, csr_matrix
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    from spacy.cli import download

    download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

def preprocess(texts):
    docs = list(nlp.pipe(texts, batch_size=64))
    tags = [
        [(token.pos_, token.tag_, token.lower_) for token in doc]
        for doc in docs
    ]
    entities = [
        [entity for entity in doc.ents] for doc in docs
    ]
    tokens = [
        [t for t in doc if not t.is_space] for doc in docs
    ]
    return tags, tokens, entities;

def combineWithTfIdf(X, texts, tfidf=None, scaler=None):
    if tfidf is None:
        tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.95,
            stop_words="english",
            sublinear_tf=True,
            lowercase=True
        )
        X_tfidf = tfidf.fit_transform(texts)
    else:
        X_tfidf = tfidf.transform(texts)

    if scaler is None:
        scaler = StandardScaler(with_mean=False)
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)

    X_scaled = csr_matrix(X_scaled)
    X = hstack([X_tfidf, X_scaled])
    return X, tfidf, scaler

# Analyze sentence structure
def analyze_pos(X, doc_tags, nr_tokens):
    universal_pos_counts = []
    tag_counts = []
    lower_tokens = []
    for d_tags in doc_tags:
        upos_counts = {}
        tokens = []
        tags = {}
        for t in d_tags:
            upos_counts[t[0]] = upos_counts.get(t[0], 0) + 1
            tags[t[1]] = tags.get(t[1], 0) + 1
            tokens.append(t[2])
        lower_tokens.append(tokens)
        universal_pos_counts.append(upos_counts)
        tag_counts.append(tags)

    advs = [upos_counts.get("ADV", 0) for upos_counts in universal_pos_counts]
    adjs = [upos_counts.get("ADJ", 0) for upos_counts in universal_pos_counts]
    propns = [upos_counts.get("PROPN", 0) for upos_counts in universal_pos_counts]
    modals = [counts.get("MD", 0) for counts in tag_counts]
    subj = [a + b for a, b in zip(advs, adjs)]

    X["adv_ratio"] = [adv / tkn for adv, tkn in zip(advs, nr_tokens)]
    X["adj_ratio"] = [adj / tkn for adj, tkn in zip(adjs, nr_tokens)]
    X["subj_ratio"] = [sub / tkn for sub, tkn in zip(subj, nr_tokens)]
    X["propn_ratio"] = [propn / tkn for propn, tkn in zip(propns, nr_tokens)]
    X["modal_ratio"] = [modal / tkn for modal, tkn in zip(modals, nr_tokens)]
    return X

# Analyze sentiment and polarity
def extract_sentiment(X, texts):
    sentiment_analyzer = SentimentIntensityAnalyzer()
    scores = [sentiment_analyzer.polarity_scores(text) for text in texts]
    X["sentiment_compound"] = [s["compound"] for s in scores]
    X["sentiment_pos"] = [s["pos"] for s in scores]
    X["sentiment_neg"] = [s["neg"] for s in scores]
    X["sentiment_neu"] = [s["neu"] for s in scores]
    X["sentiment_subjectivity"] = [1 - s["neu"] for s in scores]
    X["sentiment_intensity"] = [abs(s["compound"]) for s in scores]
    return X

# Analyze content on token level
def analyze_tokens(texts, tokens, nr_tokens):
    X = pd.DataFrame()
    avg_token_length = [np.mean(lens) if (lens := [len(t.text) for t in token if not t.is_punct]) else 0.0 for token in tokens]
    pcts = [sum(1 for t in token if t.is_punct) for token in tokens]
    numbers = [sum(1 for t in token if t.like_num) for token in tokens]
    upper = [sum(1 for t in token if t.is_upper) for token in tokens]
    X["exclamation_mark_count"] = [text.count("!") for text in texts]
    X["question_mark_count"] = [text.count("?") for text in texts]
    X["nr_tokens"] = nr_tokens
    X["avg_token_length"] = avg_token_length
    X["pct_ratio"] = [pct / tkn for pct, tkn in zip(pcts, nr_tokens)]
    X["number_ratio"] = [nr / tkn for nr, tkn in zip(numbers, nr_tokens)]
    X["upper_ratio"] = [up / tkn for up, tkn in zip(upper, nr_tokens)]

    return X

# Extract NEs and cross verification
def extract_and_validate_ner(X, entities):
    persons, locations, organisations = [], [], []
    unique_persons, unique_locations, unique_organisations = [], [], []
    for entity in entities:
        row_persons, row_locations, row_orgs = [], [], []
        for ent in entity:
            if ent.label_ == "PERSON":
                row_persons.append(ent.text)
            elif ent.label_ in {"LOC", "GPE"}:
                row_locations.append(ent.text)
            elif ent.label_ == "ORG":
                row_orgs.append(ent.text)

        persons.append(len(row_persons))
        unique_persons.append(len(set(row_persons)))
        locations.append(len(row_locations))
        unique_locations.append(len(set(row_locations)))
        organisations.append(len(row_orgs))
        unique_organisations.append(len(set(row_orgs)))

    
    X["nr_persons"] = persons
    X["nr_locations"] = locations
    X["nr_organisations"] = organisations
    X["nr_unique_persons"] = unique_persons
    X["nr_unique_locations"] = unique_locations
    X["nr_unique_organisations"] = unique_organisations
    return X


def baseline(X_train, y_train, X_test):
    clf = make_pipeline(
            StandardScaler(with_mean=False), DummyClassifier(strategy="most_frequent"))
    clf.fit(X_train, y_train)
    return clf.predict(X_test)

def select_best_model(X_train, y_train, X_test, y_test):
    models = {
        "LogisticRegression": make_pipeline(
            StandardScaler(with_mean=False),
            LogisticRegression(max_iter=1000, random_state=42),
        ),
        "KNN": make_pipeline(StandardScaler(with_mean=False), KNeighborsClassifier()),
        "SVM": make_pipeline(StandardScaler(with_mean=False), SVC(random_state=42, kernel="linear")),
        "RandomForest": RandomForestClassifier(
            n_estimators=100, random_state=42
        ),
        "GradientBoosting": GradientBoostingClassifier(random_state=42)
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        results[name] = (model, acc)
        print(f"{name:20s} accuracy: {acc:.4f}")

    best_name, (best_model, best_acc) = max(results.items(), key=lambda kv: kv[1][1])
    print(f"\nBest model: {best_name} (accuracy: {best_acc:.4f})")

    return best_name, best_model

def process(df, tfidf=None, scaler=None):
    texts = df["Content"].fillna("").astype(str).tolist()
    tags, tokens, entities = preprocess(texts)
    nr_tokens = [len(t) for t in tokens]
    X = analyze_tokens(texts, tokens, nr_tokens)
    X = extract_sentiment(X, texts)
    X = analyze_pos(X, tags, nr_tokens)
    X = extract_and_validate_ner(X, entities)
    X, tfidf, scaler = combineWithTfIdf(X, texts, tfidf, scaler)
    return X, tfidf, scaler

def main():
    df = pd.read_csv('../../dataset.csv')
    print(df.head())
    X, tfidf, scaler = process(df)

    y = df["Classification"].str.lower().replace({"fact": 1, "opinion": 0}).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    y_pred_bl = baseline(X_train, y_train, X_test)

    accuracy_bl = accuracy_score(y_test, y_pred_bl)
    report_bl = classification_report(y_test, y_pred_bl, zero_division=0)

    print(accuracy_bl)
    print(report_bl)

    _, model = select_best_model(X_train, y_train, X_test, y_test)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)

    print(accuracy)
    print(report)


    val_df = pd.read_csv('../../validationset.csv')
    X_val, _, _ = process(val_df, tfidf, scaler)
    y_val = model.predict(X_val)


    result = pd.DataFrame(y_val, columns=["Verdict"])
    result.index.name = "ID"
    result = result["Verdict"].map({
    1: "Fact",
    0: "Opinion"
})
    result.to_csv("../../group14_classifications_1.csv")


if __name__ == "__main__":
    main()