# ============================================================
# train_pipeline.py
# Full group-CV training pipeline for e-health fact support.
# ============================================================

# ============================================================
# 0) INSTALL
# ============================================================
# pip install gensim spacy flashtext scikit-learn scipy numpy pandas
# python -m spacy download en_core_web_sm

import os
import re
import numpy as np
import pandas as pd
from scipy import sparse
from collections import Counter

import gensim.downloader as api
from gensim.models.doc2vec import Doc2Vec, TaggedDocument
from flashtext import KeywordProcessor
import spacy

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB, GaussianNB, ComplementNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score,
    precision_recall_fscore_support,
    cohen_kappa_score, matthews_corrcoef,
)
from sklearn.base import clone

try:
    from sklearn.model_selection import StratifiedGroupKFold
    HAS_SGF = True
except Exception:
    from sklearn.model_selection import GroupKFold
    HAS_SGF = False


# ============================================================
# 1) CONFIG
# ============================================================
GOLD_CSV   = "human_gold_1000_equal_by_condition_patient_guidance_opinion_corrected.csv"
SILVER_CSV = "full_37k_annotated_with_gold_preserved.csv"

TEXT_COL   = "sentence_clean"
GROUP_COL  = "filename"

GOLD_POL_COL  = "polarity_llm"
GOLD_FACT_COL = "factuality_llm"

SILVER_POL_COL     = "polarity_pred"
SILVER_FACT_COL    = "factuality_pred"
SILVER_IS_GOLD_COL = "_is_gold"

TASK = "3way"   # "3way" or "binary"

USE_SILVER_FOR_TRAINING = True
SILVER_WEIGHT = 0.30

MAX_FEATURES_TFIDF = 10000
NGRAM_RANGE        = (1, 2)
W2V_MODEL_NAME     = "glove-wiki-gigaword-100"

DOC2VEC_DIM       = 100
DOC2VEC_EPOCH     = 20
DOC2VEC_WINDOW    = 5
DOC2VEC_MIN_COUNT = 2
RANDOM_STATE      = 42
N_SPLITS          = 5

ICD10_CSV_PATH = "icd.csv"
MESH_CSV_PATH  = "mesh_diseases.csv"
TOP_K_DISEASES = 50

ENABLE_RF_BOW        = True
BOW_RF_SVD_COMPONENTS = 300
ENABLE_VOTE          = True

USE_FACT_PROB_FEATURE  = True
FACT_LABELS            = ["FACT", "EXPERIENCE", "OPINION"]
FACT_VECT_MAX_FEATURES = 20000
FACT_VECT_NGRAM_RANGE  = (1, 2)

RESULTS_LONG_CSV  = "gold_eval_groupcv_results_long.csv"
RESULTS_TABLE_CSV = "gold_eval_groupcv_results_table.csv"


# ============================================================
# 2) HELPERS
# ============================================================
def normalize_sentence(s):
    if not isinstance(s, str):
        return ""
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9\s.,;:!?'\"/()-]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def standardize_label(x):
    if not isinstance(x, str):
        return ""
    x = x.strip().upper()
    x = x.replace("OPINON", "OPINION")
    x = x.replace("NETATIVE", "NEGATIVE")
    x = x.replace("NEGETIVE", "NEGATIVE")
    return x


VALID_POL_3 = {"POSITIVE", "NEGATIVE", "NEUTRAL"}
VALID_FACT  = {"FACT", "EXPERIENCE", "OPINION"}


def make_target(series, task):
    y = series.astype(str).map(standardize_label)
    y = y.where(y.isin(VALID_POL_3), other=np.nan)
    if task == "3way":
        return y.values
    elif task == "binary":
        return np.where(y.values == "NEUTRAL", "NEUTRAL", "NON_NEUTRAL")
    raise ValueError("TASK must be '3way' or 'binary'")


def safe_fit(estimator, X, y, sample_weight=None):
    if sample_weight is None:
        return estimator.fit(X, y)
    if hasattr(estimator, "steps"):
        last_step_name = estimator.steps[-1][0]
        try:
            return estimator.fit(X, y, **{f"{last_step_name}__sample_weight": sample_weight})
        except (TypeError, ValueError):
            return estimator.fit(X, y)
    try:
        return estimator.fit(X, y, sample_weight=sample_weight)
    except (TypeError, ValueError):
        return estimator.fit(X, y)


def label_order(task):
    if task == "3way":
        return ["NEGATIVE", "NEUTRAL", "POSITIVE"]
    return ["NEUTRAL", "NON_NEUTRAL"]


def compute_metrics(y_true, y_pred, labels):
    y_true = np.asarray(y_true, dtype=str)
    y_pred = np.asarray(y_pred, dtype=str)
    out = {}
    out["acc"]          = accuracy_score(y_true, y_pred)
    out["balanced_acc"] = balanced_accuracy_score(y_true, y_pred)
    out["macro_prec"]   = precision_score(y_true, y_pred, labels=labels, average="macro",    zero_division=0)
    out["macro_rec"]    = recall_score(y_true, y_pred,    labels=labels, average="macro",    zero_division=0)
    out["macro_f1"]     = f1_score(y_true, y_pred,        labels=labels, average="macro",    zero_division=0)
    out["micro_f1"]     = f1_score(y_true, y_pred,        labels=labels, average="micro",    zero_division=0)
    out["weighted_prec"]= precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    out["weighted_rec"] = recall_score(y_true, y_pred,    labels=labels, average="weighted", zero_division=0)
    out["weighted_f1"]  = f1_score(y_true, y_pred,        labels=labels, average="weighted", zero_division=0)
    out["kappa"]        = cohen_kappa_score(y_true, y_pred)
    out["mcc"]          = matthews_corrcoef(y_true, y_pred)
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    for i, lab in enumerate(labels):
        key = lab.lower()
        out[f"prec_{key}"]    = float(p[i])
        out[f"rec_{key}"]     = float(r[i])
        out[f"f1_{key}"]      = float(f1[i])
        out[f"support_{key}"] = int(sup[i])
    return out


def majority_vote(preds_dict, prefer_order):
    names = list(preds_dict.keys())
    P = np.vstack([preds_dict[n] for n in names])
    out = []
    for j in range(P.shape[1]):
        col = list(P[:, j])
        counts = Counter(col)
        top = counts.most_common()
        best_count = top[0][1]
        tied = {lab for lab, cnt in top if cnt == best_count}
        chosen = None
        for nm in prefer_order:
            if nm in preds_dict and preds_dict[nm][j] in tied:
                chosen = preds_dict[nm][j]
                break
        if chosen is None:
            chosen = sorted(list(tied))[0]
        out.append(chosen)
    return np.array(out, dtype=str)


# ============================================================
# 3) LOAD DATA
# ============================================================
def load_data():
    gold   = pd.read_csv(GOLD_CSV,   encoding="utf-8", encoding_errors="ignore")
    silver = pd.read_csv(SILVER_CSV, encoding="utf-8", encoding_errors="ignore")

    for c in [TEXT_COL, GROUP_COL, GOLD_POL_COL, GOLD_FACT_COL]:
        if c not in gold.columns:
            raise ValueError(f"[GOLD] Missing column '{c}'. Found: {list(gold.columns)}")
    for c in [TEXT_COL, GROUP_COL, SILVER_POL_COL, SILVER_FACT_COL, SILVER_IS_GOLD_COL]:
        if c not in silver.columns:
            raise ValueError(f"[SILVER] Missing column '{c}'. Found: {list(silver.columns)}")

    gold[TEXT_COL]   = gold[TEXT_COL].fillna("").apply(normalize_sentence)
    silver[TEXT_COL] = silver[TEXT_COL].fillna("").apply(normalize_sentence)

    gold[GOLD_POL_COL]   = gold[GOLD_POL_COL].map(standardize_label)
    gold[GOLD_FACT_COL]  = gold[GOLD_FACT_COL].map(standardize_label)
    silver[SILVER_POL_COL]  = silver[SILVER_POL_COL].map(standardize_label)
    silver[SILVER_FACT_COL] = silver[SILVER_FACT_COL].map(standardize_label)

    gold   = gold[gold[GOLD_POL_COL].isin(VALID_POL_3)].copy()
    gold   = gold[gold[GOLD_FACT_COL].isin(VALID_FACT)].copy()
    silver = silver[silver[SILVER_IS_GOLD_COL] == False].copy()
    silver = silver[silver[SILVER_POL_COL].isin(VALID_POL_3)].copy()
    silver = silver[silver[SILVER_FACT_COL].isin(VALID_FACT)].copy()

    gold["y_gold"]     = make_target(gold[GOLD_POL_COL],   TASK)
    silver["y_silver"] = make_target(silver[SILVER_POL_COL], TASK)

    gold   = gold[~pd.isna(gold["y_gold"])].reset_index(drop=True)
    silver = silver[~pd.isna(silver["y_silver"])].reset_index(drop=True)

    print("[INFO] GOLD:",   gold.shape,   "| class dist:", pd.Series(gold["y_gold"]).value_counts().to_dict())
    print("[INFO] SILVER:", silver.shape, "| class dist:", pd.Series(silver["y_silver"]).value_counts().to_dict())
    return gold, silver


# ============================================================
# 4) BUILD POOL & PRECOMPUTE SHARED FEATURES
# ============================================================
def build_pool(gold, silver):
    gold_pool         = gold.copy();   gold_pool["_source"]   = "gold"
    silver_pool       = silver.copy(); silver_pool["_source"] = "silver"
    pool = pd.concat([gold_pool, silver_pool], ignore_index=True)
    print("[INFO] POOL:", pool.shape, "| gold rows:", len(gold_pool), "| silver rows:", len(silver_pool))
    return pool, gold_pool, silver_pool


def precompute_features(pool):
    print("[INFO] Loading W2V:", W2V_MODEL_NAME)
    w2v     = api.load(W2V_MODEL_NAME)
    w2v_dim = w2v.vector_size

    def sent2vec_w2v(text):
        toks = str(text).split()
        vecs = [w2v[t] for t in toks if t in w2v.key_to_index]
        if not vecs:
            return np.zeros(w2v_dim, dtype=np.float32)
        return np.mean(vecs, axis=0).astype(np.float32)

    print("[INFO] Precomputing W2V...")
    X_w2v_all = np.vstack([sent2vec_w2v(s) for s in pool[TEXT_COL]])

    print("[INFO] Training Doc2Vec on pool (unsupervised)...")
    documents = [TaggedDocument(words=str(t).split(), tags=[i]) for i, t in enumerate(pool[TEXT_COL])]
    d2v = Doc2Vec(vector_size=DOC2VEC_DIM, window=DOC2VEC_WINDOW, min_count=DOC2VEC_MIN_COUNT,
                  workers=4, epochs=DOC2VEC_EPOCH, seed=RANDOM_STATE)
    d2v.build_vocab(documents)
    d2v.train(documents, total_examples=len(documents), epochs=DOC2VEC_EPOCH)

    print("[INFO] Inferring C2V...")
    X_c2v_all = np.vstack([d2v.infer_vector(str(t).split()) for t in pool[TEXT_COL]]).astype(np.float32)

    def structural_features(text):
        s    = str(text)
        toks = s.split()
        n_tok = len(toks)
        return [
            n_tok, len(s),
            (sum(len(t) for t in toks) / n_tok) if n_tok else 0.0,
            s.count("!"), s.count("?"), s.count(","), s.count("."),
            sum(c.isdigit() for c in s),
            sum(c.isdigit() for c in s) / max(len(s), 1),
        ]

    print("[INFO] Structural features...")
    X_struct_all = np.array([structural_features(s) for s in pool[TEXT_COL]], dtype=np.float32)

    print("[INFO] POS features (spaCy)...")
    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
    POS_BUCKETS = ["NOUN", "VERB", "ADJ", "ADV", "PRON", "NUM", "ADP", "AUX"]

    def pos_features(text):
        doc    = nlp(str(text))
        total  = len(doc)
        counts = {p: 0 for p in POS_BUCKETS}
        for tok in doc:
            if tok.pos_ in counts:
                counts[tok.pos_] += 1
        if total == 0:
            return [0.0] * len(POS_BUCKETS)
        return [counts[p] / total for p in POS_BUCKETS]

    X_pos_all = np.array([pos_features(s) for s in pool[TEXT_COL]], dtype=np.float32)

    def load_icd_terms(path):
        if not os.path.exists(path):
            return {}
        icd = pd.read_csv(path, dtype=str)
        if not {"code", "term"}.issubset(icd.columns):
            raise ValueError("ICD CSV must have columns: code, term")
        return {str(t).strip().lower(): 1 for t in icd["term"].dropna() if str(t).strip()}

    def load_mesh_terms(path):
        if not os.path.exists(path):
            return {}
        m = pd.read_csv(path, dtype=str)
        term_col = "term" if "term" in m.columns else "descriptor_name"
        return {str(t).strip().lower(): 1 for t in m[term_col].dropna() if str(t).strip()}

    lex = {}
    lex.update(load_icd_terms(ICD10_CSV_PATH))
    lex.update(load_mesh_terms(MESH_CSV_PATH))

    kp = None
    if lex:
        kp = KeywordProcessor(case_sensitive=False)
        for term in lex:
            kp.add_keyword(term)

    def find_issues(text):
        return list(set(kp.extract_keywords(text))) if kp else []

    print("[INFO] Concept features...")
    pool["issues"] = pool[TEXT_COL].apply(find_issues)
    has_issue = pool["issues"].apply(lambda x: 1 if x else 0).values[:, None]
    n_issues  = pool["issues"].apply(len).values[:, None]

    all_issues = [a for lst in pool["issues"] for a in lst]
    top_issues = list(pd.Series(all_issues).value_counts().head(TOP_K_DISEASES).index) if all_issues else []
    issue_to_idx = {iss: i for i, iss in enumerate(top_issues)}

    X_issue_onehot = np.zeros((len(pool), len(top_issues)), dtype=np.float32)
    for i, issues in enumerate(pool["issues"]):
        for iss in issues:
            j = issue_to_idx.get(iss)
            if j is not None:
                X_issue_onehot[i, j] = 1.0

    X_concept_all = np.hstack([has_issue, n_issues, X_issue_onehot]).astype(np.float32)

    return (
        X_w2v_all, X_c2v_all, X_struct_all, X_pos_all, X_concept_all,
        sparse.csr_matrix(X_struct_all),
        sparse.csr_matrix(X_pos_all),
        sparse.csr_matrix(X_concept_all),
    )


# ============================================================
# 5) MODEL FACTORIES
# ============================================================
def bow_rf_pipeline():
    return Pipeline(steps=[
        ("svd", TruncatedSVD(n_components=BOW_RF_SVD_COMPONENTS, random_state=RANDOM_STATE)),
        ("rf", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE)),
    ])


def get_models_for_sparse():
    models = {
        "SVM":    LinearSVC(random_state=RANDOM_STATE, class_weight="balanced"),
        "NB_MNB": MultinomialNB(alpha=0.5),
        "NB_CNB": ComplementNB(alpha=0.5),
    }
    if ENABLE_RF_BOW:
        models["RF"] = bow_rf_pipeline()
    return models


def get_models_for_dense():
    return {
        "SVM":    LinearSVC(random_state=RANDOM_STATE, class_weight="balanced"),
        "NB_GNB": GaussianNB(),
        "LR":     LogisticRegression(max_iter=2000, n_jobs=-1, class_weight="balanced", random_state=RANDOM_STATE),
        "RF":     RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE),
    }


def build_fact_prob_features(train_texts, test_texts, gold_train_mask, y_fact_gold):
    vect  = TfidfVectorizer(max_features=FACT_VECT_MAX_FEATURES, ngram_range=FACT_VECT_NGRAM_RANGE,
                            lowercase=False, token_pattern=r"(?u)\b\w+\b")
    Xtr_all  = vect.fit_transform(train_texts)
    Xte      = vect.transform(test_texts)
    Xtr_gold = Xtr_all[gold_train_mask]
    ytr_gold = np.asarray(y_fact_gold, dtype=str)

    fact_clf = LogisticRegression(max_iter=3000, n_jobs=-1, class_weight="balanced",
                                  random_state=RANDOM_STATE, multi_class="auto")
    fact_clf.fit(Xtr_gold, ytr_gold)

    cls = list(fact_clf.classes_)
    idx = {c: i for i, c in enumerate(cls)}

    def align(P):
        out = np.zeros((P.shape[0], len(FACT_LABELS)), dtype=np.float32)
        for j, lab in enumerate(FACT_LABELS):
            if lab in idx:
                out[:, j] = P[:, idx[lab]]
        return out

    return align(fact_clf.predict_proba(Xtr_all)), align(fact_clf.predict_proba(Xte))


# ============================================================
# 6) GROUP CV
# ============================================================
def run_group_cv(gold, silver_pool, pool, X_w2v_all, X_c2v_all,
                 X_struct_all, X_pos_all, X_concept_all,
                 X_struct_sp, X_pos_sp, X_concept_sp):

    gold_groups = gold[GROUP_COL].astype(str).values
    y_gold      = gold["y_gold"].astype(str).values
    LABELS      = label_order(TASK)

    if HAS_SGF:
        splitter   = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        split_iter = splitter.split(gold, y_gold, groups=gold_groups)
    else:
        print("[WARN] StratifiedGroupKFold not available; using GroupKFold (not stratified).")
        splitter   = GroupKFold(n_splits=N_SPLITS)
        split_iter = splitter.split(gold, y_gold, groups=gold_groups)

    gold_pool = pool[pool["_source"] == "gold"]
    results   = []
    print("\n[INFO] Starting GroupCV (evaluate ONLY on gold)...")

    for fold, (tr_idx, te_idx) in enumerate(split_iter, start=1):
        gold_train = gold.iloc[tr_idx].copy()
        gold_test  = gold.iloc[te_idx].copy()
        test_files = set(gold_test[GROUP_COL].astype(str).tolist())

        gold_train_row_ids = gold_train.index.to_numpy()
        gold_test_row_ids  = gold_test.index.to_numpy()

        if USE_SILVER_FOR_TRAINING:
            silver_ok = silver_pool[~silver_pool[GROUP_COL].astype(str).isin(test_files)].copy()
            silver_ok_row_ids = len(gold_pool) + silver_ok.index.to_numpy()
            train_row_ids = np.concatenate([gold_train_row_ids, silver_ok_row_ids])
            y_train = np.concatenate([
                gold_train["y_gold"].astype(str).values,
                silver_ok["y_silver"].astype(str).values,
            ])
            w_train = np.concatenate([
                np.ones(len(gold_train_row_ids), dtype=np.float32),
                np.full(len(silver_ok_row_ids), SILVER_WEIGHT, dtype=np.float32),
            ])
        else:
            train_row_ids = gold_train_row_ids
            y_train = gold_train["y_gold"].astype(str).values
            w_train = np.ones(len(train_row_ids), dtype=np.float32)

        test_row_ids = gold_test_row_ids
        y_test = gold_test["y_gold"].astype(str).values

        print(f"\n[FOLD {fold}] train={len(train_row_ids)} (gold={len(gold_train_row_ids)})  test={len(test_row_ids)}")

        # TF-IDF (fold-safe)
        tfidf    = TfidfVectorizer(max_features=MAX_FEATURES_TFIDF, ngram_range=NGRAM_RANGE,
                                   lowercase=False, token_pattern=r"(?u)\b\w+\b")
        X_bow_tr = tfidf.fit_transform(pool.iloc[train_row_ids][TEXT_COL].values)
        X_bow_te = tfidf.transform(pool.iloc[test_row_ids][TEXT_COL].values)

        # Shared sparse blocks
        Xst_tr,  Xst_te  = X_struct_sp[train_row_ids],  X_struct_sp[test_row_ids]
        Xpos_tr, Xpos_te = X_pos_sp[train_row_ids],     X_pos_sp[test_row_ids]
        Xcon_tr, Xcon_te = X_concept_sp[train_row_ids], X_concept_sp[test_row_ids]

        # Shared dense blocks
        X_w2v_tr, X_w2v_te = X_w2v_all[train_row_ids], X_w2v_all[test_row_ids]
        X_c2v_tr, X_c2v_te = X_c2v_all[train_row_ids], X_c2v_all[test_row_ids]
        Xst_tr_d,  Xst_te_d  = X_struct_all[train_row_ids],  X_struct_all[test_row_ids]
        Xpos_tr_d, Xpos_te_d = X_pos_all[train_row_ids],     X_pos_all[test_row_ids]
        Xcon_tr_d, Xcon_te_d = X_concept_all[train_row_ids], X_concept_all[test_row_ids]

        # Fact probability features (fold-safe)
        if USE_FACT_PROB_FEATURE:
            train_texts = pool.iloc[train_row_ids][TEXT_COL].values
            test_texts  = pool.iloc[test_row_ids][TEXT_COL].values
            gold_train_mask = np.zeros(len(train_row_ids), dtype=bool)
            gold_train_mask[:len(gold_train_row_ids)] = True
            y_fact_gold = gold_train[GOLD_FACT_COL].astype(str).values
            P_fact_tr, P_fact_te = build_fact_prob_features(
                train_texts, test_texts, gold_train_mask, y_fact_gold
            )
            Xfact_tr_sp, Xfact_te_sp = sparse.csr_matrix(P_fact_tr), sparse.csr_matrix(P_fact_te)
            Xfact_tr_d,  Xfact_te_d  = P_fact_tr, P_fact_te
        else:
            Xfact_tr_sp = sparse.csr_matrix((len(train_row_ids), 0))
            Xfact_te_sp = sparse.csr_matrix((len(test_row_ids), 0))
            Xfact_tr_d  = np.zeros((len(train_row_ids), 0), dtype=np.float32)
            Xfact_te_d  = np.zeros((len(test_row_ids), 0),  dtype=np.float32)

        # Incremental feature sets
        hs = lambda *parts: sparse.hstack(parts, format="csr")
        hd = lambda *parts: np.hstack(parts)

        feature_sets = {
            "BoW":                               (X_bow_tr, X_bow_te),
            "BoW + ST":                          (hs(X_bow_tr, Xst_tr), hs(X_bow_te, Xst_te)),
            "BoW + ST + POS":                    (hs(X_bow_tr, Xst_tr, Xpos_tr), hs(X_bow_te, Xst_te, Xpos_te)),
            "BoW + ST + POS + CONCEPT":          (hs(X_bow_tr, Xst_tr, Xpos_tr, Xcon_tr), hs(X_bow_te, Xst_te, Xpos_te, Xcon_te)),
            "BoW + ST + POS + CONCEPT + FACT":   (hs(X_bow_tr, Xst_tr, Xpos_tr, Xcon_tr, Xfact_tr_sp), hs(X_bow_te, Xst_te, Xpos_te, Xcon_te, Xfact_te_sp)),
        }
        dense_sets = [
            ("W2V",                             X_w2v_tr, X_w2v_te),
            ("W2V + ST",                        hd(X_w2v_tr, Xst_tr_d), hd(X_w2v_te, Xst_te_d)),
            ("W2V + ST + POS",                  hd(X_w2v_tr, Xst_tr_d, Xpos_tr_d), hd(X_w2v_te, Xst_te_d, Xpos_te_d)),
            ("W2V + ST + POS + CONCEPT",        hd(X_w2v_tr, Xst_tr_d, Xpos_tr_d, Xcon_tr_d), hd(X_w2v_te, Xst_te_d, Xpos_te_d, Xcon_te_d)),
            ("W2V + ST + POS + CONCEPT + FACT", hd(X_w2v_tr, Xst_tr_d, Xpos_tr_d, Xcon_tr_d, Xfact_tr_d), hd(X_w2v_te, Xst_te_d, Xpos_te_d, Xcon_te_d, Xfact_te_d)),
            ("C2V",                             X_c2v_tr, X_c2v_te),
            ("C2V + ST",                        hd(X_c2v_tr, Xst_tr_d), hd(X_c2v_te, Xst_te_d)),
            ("C2V + ST + POS",                  hd(X_c2v_tr, Xst_tr_d, Xpos_tr_d), hd(X_c2v_te, Xst_te_d, Xpos_te_d)),
            ("C2V + ST + POS + CONCEPT",        hd(X_c2v_tr, Xst_tr_d, Xpos_tr_d, Xcon_tr_d), hd(X_c2v_te, Xst_te_d, Xpos_te_d, Xcon_te_d)),
            ("C2V + ST + POS + CONCEPT + FACT", hd(X_c2v_tr, Xst_tr_d, Xpos_tr_d, Xcon_tr_d, Xfact_tr_d), hd(X_c2v_te, Xst_te_d, Xpos_te_d, Xcon_te_d, Xfact_te_d)),
        ]

        # ---- Sparse (BoW) models ----
        sparse_models = get_models_for_sparse()
        for feat, (Xtr, Xte) in feature_sets.items():
            preds_for_vote = {}
            for clf_name, clf in sparse_models.items():
                clf2 = clone(clf)
                safe_fit(clf2, Xtr, y_train, sample_weight=w_train)
                y_pred = clf2.predict(Xte)
                m = compute_metrics(y_test, y_pred, LABELS)
                results.append({"fold": fold, "base": "BoW", "feature": feat, "clf": clf_name,
                                 "task": TASK, "use_silver": USE_SILVER_FOR_TRAINING, **m})
                if clf_name in ["SVM", "NB_CNB", "RF"]:
                    preds_for_vote[clf_name] = y_pred.astype(str)
            if ENABLE_VOTE and len(preds_for_vote) >= 2:
                y_vote = majority_vote(preds_for_vote, prefer_order=["SVM", "RF", "NB_CNB"])
                m = compute_metrics(y_test, y_vote, LABELS)
                results.append({"fold": fold, "base": "BoW", "feature": feat, "clf": "VOTE(SVM+NB_CNB+RF)",
                                 "task": TASK, "use_silver": USE_SILVER_FOR_TRAINING, **m})

        # ---- Dense (W2V/C2V) models ----
        dense_models = get_models_for_dense()
        for feat, Xtr, Xte in dense_sets:
            base = "W2V" if feat.startswith("W2V") else "C2V"
            preds_for_vote = {}
            for clf_name, clf in dense_models.items():
                clf2 = clone(clf)
                safe_fit(clf2, Xtr, y_train, sample_weight=w_train)
                y_pred = clf2.predict(Xte)
                m = compute_metrics(y_test, y_pred, LABELS)
                results.append({"fold": fold, "base": base, "feature": feat, "clf": clf_name,
                                 "task": TASK, "use_silver": USE_SILVER_FOR_TRAINING, **m})
                if clf_name in ["LR", "SVM", "RF", "NB_GNB"]:
                    preds_for_vote[clf_name] = y_pred.astype(str)
            if ENABLE_VOTE and len(preds_for_vote) >= 2:
                y_vote = majority_vote(preds_for_vote, prefer_order=["LR", "SVM", "RF", "NB_GNB"])
                m = compute_metrics(y_test, y_vote, LABELS)
                results.append({"fold": fold, "base": base, "feature": feat, "clf": "VOTE(LR+SVM+RF+NB_GNB)",
                                 "task": TASK, "use_silver": USE_SILVER_FOR_TRAINING, **m})

    return results


# ============================================================
# 7) SAVE RESULTS
# ============================================================
def save_results(results):
    df_res = pd.DataFrame(results)
    df_res.to_csv(RESULTS_LONG_CSV, index=False)

    summary = (df_res.groupby(["base", "feature", "clf"])
                     .agg(acc=("acc", "mean"), balanced_acc=("balanced_acc", "mean"),
                          macro_f1=("macro_f1", "mean"), weighted_f1=("weighted_f1", "mean"),
                          micro_f1=("micro_f1", "mean"), mcc=("mcc", "mean"), kappa=("kappa", "mean"))
                     .reset_index()
                     .sort_values(["macro_f1", "balanced_acc", "mcc", "acc"], ascending=False))
    summary.to_csv(RESULTS_TABLE_CSV, index=False)

    print("\n[INFO] Saved:")
    print(" -", RESULTS_LONG_CSV)
    print(" -", RESULTS_TABLE_CSV)
    print("\n[TOP 15 mean results]")
    print(summary.head(15).to_string(index=False))


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    gold, silver = load_data()
    pool, gold_pool, silver_pool = build_pool(gold, silver)
    (X_w2v_all, X_c2v_all, X_struct_all, X_pos_all, X_concept_all,
     X_struct_sp, X_pos_sp, X_concept_sp) = precompute_features(pool)

    results = run_group_cv(
        gold, silver_pool, pool,
        X_w2v_all, X_c2v_all, X_struct_all, X_pos_all, X_concept_all,
        X_struct_sp, X_pos_sp, X_concept_sp,
    )
    save_results(results)
