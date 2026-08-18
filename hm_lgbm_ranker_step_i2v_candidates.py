"""
H&M Personalized Fashion Recommendations - LightGBM ranking baseline.

Pipeline
--------
1. Load transactions / customers / articles from DATA_DIR.
2. Split time into weeks. The last week is the validation week, the N weeks
   before it are training weeks. Each week is turned into its own
   (candidate, label) dataset built ONLY from data strictly before that week,
   so there is no leakage.
3. Candidate generation (recall stage), three sources:
      A. repurchase      - items the customer already bought recently
      B. global popular  - top sellers of the previous week
      C. dept popular    - top sellers inside the departments the customer shops
4. Feature engineering: user / item / user-item / candidate-source features.
5. LGBMRanker (lambdarank) trained with groups = customers.
6. Offline evaluation with NDCG@12 (plus MAP@12 and candidate recall).

Usage
-----
    python hm_lgbm_ranker.py --data_dir /path/to/hm_folder
    python hm_lgbm_ranker.py --data_dir ./data --submit          # write submission.csv

Expected files in --data_dir:
    transactions_train.csv, customers.csv, articles.csv
"""

from __future__ import annotations

import argparse
import gc
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import lightgbm as lgb
from gensim.models import Word2Vec


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    data_dir: str = "./hm_dataset"
    out_dir: str = "./model"

    # temporal setup (a "week" = 7 days counted back from the last date)
    n_train_weeks: int = 4         # how many weeks are used as training targets
    hist_weeks: int = 12           # history window used to build features
    active_weeks: int = 8          # a user is "active" if they bought in this window

    # candidate generation
    repurchase_weeks: int = 6
    global_topk: int = 500          # was 24 — matched to previous run
    dept_topk: int = 8
    user_top_depts: int = 3
    i2v_topk: int = 30              # NEW: Item2Vec candidates per user

    # Item2Vec config
    i2v_dim: int = 64
    i2v_window: int = 5
    i2v_min_count: int = 5
    i2v_epochs: int = 15
    i2v_user_recent_n: int = 15

    # training
    neg_sample_rate: float = 0.10  # keep this fraction of negatives (positives all kept)
    k: int = 12                    # NDCG@k / MAP@k
    seed: int = 42

    lgb_params: dict = field(default_factory=lambda: {
        "objective": "lambdarank",
        "metric": "ndcg",
        "boosting_type": "gbdt",
        "n_estimators": 800,
        "learning_rate": 0.05,
        "num_leaves": 96,
        "min_child_samples": 30,
        "subsample": 0.9,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "lambdarank_truncation_level": 20,
        "n_jobs": -1,
        "verbose": -1,
    })


CAT_COLS = [
    "product_type_no", "product_group_name", "graphical_appearance_no",
    "colour_group_code", "perceived_colour_value_id", "perceived_colour_master_id",
    "department_no", "index_code", "index_group_no", "section_no", "garment_group_no",
    "club_member_status", "fashion_news_frequency",
]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_data(cfg: Config):
    d = cfg.data_dir
    print("loading csvs ...")
    trans = pd.read_csv(
        os.path.join(d, "transactions_train.csv"),
        dtype={"article_id": "int32", "price": "float32", "sales_channel_id": "int8"},
        parse_dates=["t_dat"],
    )
    customers = pd.read_csv(os.path.join(d, "customers.csv"))
    articles = pd.read_csv(os.path.join(d, "articles.csv"), dtype={"article_id": "int32"})

    # map the 64-char hex customer_id to a compact int32 index (no overflow, low memory)
    cust_index = pd.Series(
        np.arange(len(customers), dtype="int32"), index=customers["customer_id"].values
    )
    trans["customer_id"] = trans["customer_id"].map(cust_index).astype("int32")
    customers["customer_id"] = customers["customer_id"].map(cust_index).astype("int32")

    # ---- customers cleanup
    customers["age"] = customers["age"].fillna(-1).astype("int16")
    customers["FN"] = customers["FN"].fillna(0).astype("int8")
    customers["Active"] = customers["Active"].fillna(0).astype("int8")
    for c in ["club_member_status", "fashion_news_frequency"]:
        customers[c] = customers[c].fillna("NA").astype("category").cat.codes.astype("int8")
    customers = customers.drop(columns=["postal_code"], errors="ignore")

    # ---- articles cleanup: keep the numeric/categorical metadata only
    keep = ["article_id", "product_code"] + [c for c in CAT_COLS if c in articles.columns]
    articles = articles[keep].copy()
    for c in articles.columns:
        if articles[c].dtype == object:
            articles[c] = articles[c].astype("category").cat.codes
        articles[c] = pd.to_numeric(articles[c], downcast="integer")

    # ---- week index: 0 = oldest, max = most recent full week
    last_date = trans["t_dat"].max()
    trans["week"] = ((last_date - trans["t_dat"]).dt.days // 7).astype("int16")
    trans["week"] = (trans["week"].max() - trans["week"]).astype("int16")  # ascending

    print(f"  transactions={len(trans):,}  customers={len(customers):,} "
          f"articles={len(articles):,}  weeks=0..{trans['week'].max()}")
    return trans, customers, articles


# --------------------------------------------------------------------------- #
# Item2Vec  [NEW — candidate source only, no new features]
# --------------------------------------------------------------------------- #
def train_item2vec(trans: pd.DataFrame, cfg: Config) -> Word2Vec:
    """Train item embeddings from user purchase sequences."""
    print("\ntraining Item2Vec ...")
    sequences = (trans.sort_values("t_dat")
                 .groupby("customer_id")["article_id"]
                 .apply(lambda x: [str(a) for a in x])
                 .tolist())
    sequences = [s for s in sequences if len(s) >= 3]
    print(f"  {len(sequences):,} sequences, "
          f"avg length {np.mean([len(s) for s in sequences]):.1f}")

    model = Word2Vec(
        sentences=sequences,
        vector_size=cfg.i2v_dim,
        window=cfg.i2v_window,
        min_count=cfg.i2v_min_count,
        sg=1,
        workers=os.cpu_count() or 4,
        epochs=cfg.i2v_epochs,
        seed=cfg.seed,
    )
    print(f"  vocabulary: {len(model.wv):,} items")
    return model


def get_i2v_candidates(model: Word2Vec, hist: pd.DataFrame,
                       users: np.ndarray, cfg: Config) -> pd.DataFrame:
    """For each user, retrieve nearest-neighbor items as candidates."""
    print("    building Item2Vec candidates ...")
    vocab = set(model.wv.key_to_index.keys())

    user_recent = (hist.sort_values("t_dat")
                   .groupby("customer_id")["article_id"]
                   .apply(lambda x: list(x.tail(cfg.i2v_user_recent_n)))
                   .to_dict())

    rows = []
    n_skipped = 0
    for uid in users:
        if uid not in user_recent:
            n_skipped += 1
            continue
        valid_items = [str(a) for a in user_recent[uid] if str(a) in vocab]
        if not valid_items:
            n_skipped += 1
            continue

        user_vec = np.mean([model.wv[v] for v in valid_items], axis=0)
        purchased = set(valid_items)
        neighbors = model.wv.similar_by_vector(
            user_vec, topn=cfg.i2v_topk + len(purchased) + 10
        )

        rank = 1
        for item_str, similarity in neighbors:
            if item_str in purchased:
                continue
            if rank > cfg.i2v_topk:
                break
            rows.append({
                "customer_id": uid,
                "article_id": int(item_str),
                "i2v_similarity": np.float32(round(similarity, 4)),
                "i2v_rank": np.int16(rank),
            })
            rank += 1

    if not rows:
        cand = pd.DataFrame(columns=["customer_id", "article_id",
                                     "i2v_similarity", "i2v_rank",
                                     "src_item2vec"])
    else:
        cand = pd.DataFrame(rows)
        cand["customer_id"] = cand["customer_id"].astype("int32")
        cand["article_id"] = cand["article_id"].astype("int32")
        cand["src_item2vec"] = np.int8(1)

    print(f"    Item2Vec candidates: {len(cand):,} "
          f"(skipped {n_skipped:,} users)")
    return cand


# --------------------------------------------------------------------------- #
# Candidate generation
# --------------------------------------------------------------------------- #
def gen_candidates(hist: pd.DataFrame, articles: pd.DataFrame,
                   users: np.ndarray, i2v_model: Word2Vec,
                   cfg: Config) -> pd.DataFrame:
    """Build (customer_id, article_id) candidate pairs from history only."""
    last_week = hist["week"].max()
    frames = []

    # ---- A. repurchase -----------------------------------------------------
    recent = hist[hist["week"] > last_week - cfg.repurchase_weeks]
    rep = (recent.groupby(["customer_id", "article_id"])
                 .agg(rep_cnt=("week", "size"), rep_last_week=("week", "max"))
                 .reset_index())
    rep["rep_rank"] = rep.groupby("customer_id")["rep_cnt"].rank(
        method="first", ascending=False).astype("int16")
    rep["src_repurchase"] = np.int8(1)
    frames.append(rep)

    # ---- B. global top sellers of the last history week --------------------
    pop = (hist[hist["week"] == last_week]
           .groupby("article_id").size().sort_values(ascending=False)
           .head(cfg.global_topk))
    pop = pd.DataFrame({"article_id": pop.index.astype("int32"),
                        "pop_rank": np.arange(1, len(pop) + 1, dtype="int16")})
    gpop = pd.DataFrame({"customer_id": np.repeat(users, len(pop)),
                         "article_id": np.tile(pop["article_id"].values, len(users)),
                         "pop_rank": np.tile(pop["pop_rank"].values, len(users))})
    gpop["src_global_pop"] = np.int8(1)
    frames.append(gpop)

    # ---- C. top sellers of the departments the customer shops in -----------
    h = recent.merge(articles[["article_id", "department_no"]], on="article_id", how="left")
    user_dept = (h.groupby(["customer_id", "department_no"]).size()
                  .rename("n").reset_index())
    user_dept["r"] = user_dept.groupby("customer_id")["n"].rank(
        method="first", ascending=False)
    user_dept = user_dept[user_dept["r"] <= cfg.user_top_depts][["customer_id", "department_no"]]

    dept_top = (h.groupby(["department_no", "article_id"]).size().rename("n").reset_index())
    dept_top["dept_rank"] = dept_top.groupby("department_no")["n"].rank(
        method="first", ascending=False).astype("int16")
    dept_top = dept_top[dept_top["dept_rank"] <= cfg.dept_topk]

    dpop = user_dept.merge(dept_top[["department_no", "article_id", "dept_rank"]],
                           on="department_no", how="inner")
    dpop = dpop.drop(columns=["department_no"])
    dpop["src_dept_pop"] = np.int8(1)
    frames.append(dpop)
    del h, user_dept, dept_top
    gc.collect()

    # ---- D. Item2Vec nearest-neighbor candidates [NEW] ---------------------
    if i2v_model is not None:
        i2v_cand = get_i2v_candidates(i2v_model, hist, users, cfg)
        if len(i2v_cand) > 0:
            frames.append(i2v_cand)
        del i2v_cand
        gc.collect()

    # ---- merge sources into a unique candidate table -----------------------
    all_sources = ["src_repurchase", "src_global_pop", "src_dept_pop",
                   "src_item2vec"]
    cand = frames[0]
    for f in frames[1:]:
        cand = cand.merge(f, on=["customer_id", "article_id"], how="outer")

    cand = cand[cand["customer_id"].isin(users)]
    for c in all_sources:
        if c not in cand.columns:
            cand[c] = np.int8(0)
        cand[c] = cand[c].fillna(0).astype("int8")
    cand["n_sources"] = cand[all_sources].sum(axis=1)
    for c, v in [("rep_cnt", 0), ("rep_rank", 999), ("pop_rank", 999),
                 ("dept_rank", 999), ("rep_last_week", -1),
                 ("i2v_rank", 999), ("i2v_similarity", 0.0)]:
        if c in cand.columns:
            cand[c] = cand[c].fillna(v)
    cand["customer_id"] = cand["customer_id"].astype("int32")
    cand["article_id"] = cand["article_id"].astype("int32")
    return cand


# --------------------------------------------------------------------------- #
# Feature engineering
# --------------------------------------------------------------------------- #
def add_features(cand, hist, customers, articles, cfg: Config) -> pd.DataFrame:
    last_week = hist["week"].max()
    last_date = hist["t_dat"].max()

    # ---------- user features ----------
    u = hist.groupby("customer_id").agg(
        u_n_trans=("article_id", "size"),
        u_n_items=("article_id", "nunique"),
        u_price_mean=("price", "mean"),
        u_price_max=("price", "max"),
        u_last_date=("t_dat", "max"),
        u_first_date=("t_dat", "min"),
        u_online_ratio=("sales_channel_id", "mean"),
    ).reset_index()
    u["u_days_since_last"] = (last_date - u["u_last_date"]).dt.days.astype("int16")
    u["u_tenure_days"] = (last_date - u["u_first_date"]).dt.days.astype("int16")
    u["u_freq"] = u["u_n_trans"] / (u["u_tenure_days"] + 1)
    u = u.drop(columns=["u_last_date", "u_first_date"])

    # ---------- item features ----------
    i = hist.groupby("article_id").agg(
        i_n_sales=("customer_id", "size"),
        i_n_buyers=("customer_id", "nunique"),
        i_price_mean=("price", "mean"),
        i_price_std=("price", "std"),
        i_last_date=("t_dat", "max"),
        i_first_date=("t_dat", "min"),
        i_online_ratio=("sales_channel_id", "mean"),
    ).reset_index()
    i["i_days_since_last_sale"] = (last_date - i["i_last_date"]).dt.days.astype("int16")
    i["i_age_days"] = (last_date - i["i_first_date"]).dt.days.astype("int16")
    i = i.drop(columns=["i_last_date", "i_first_date"])

    # recency-windowed popularity + trend
    for w in (1, 4):
        s = (hist[hist["week"] > last_week - w].groupby("article_id")
             .size().rename(f"i_sales_{w}w").reset_index())
        i = i.merge(s, on="article_id", how="left")
    i[["i_sales_1w", "i_sales_4w"]] = i[["i_sales_1w", "i_sales_4w"]].fillna(0)
    i["i_trend"] = i["i_sales_1w"] / (i["i_sales_4w"] / 4 + 1)

    # ---------- user x metadata affinity ----------
    h = hist.merge(articles, on="article_id", how="left")
    affinity = {}
    for col, name in [("product_code", "pc"), ("department_no", "dept"),
                      ("product_type_no", "ptype"), ("colour_group_code", "colour"),
                      ("index_group_no", "idxg")]:
        if col not in h.columns:
            continue
        a = h.groupby(["customer_id", col]).size().rename(f"ui_{name}_cnt").reset_index()
        affinity[col] = a
    del h
    gc.collect()

    # ---------- assemble ----------
    cand = cand.merge(articles, on="article_id", how="left")
    cand = cand.merge(customers, on="customer_id", how="left")
    cand = cand.merge(u, on="customer_id", how="left")
    cand = cand.merge(i, on="article_id", how="left")
    for col, a in affinity.items():
        cand = cand.merge(a, on=["customer_id", col], how="left")

    # user-item derived
    cand["ui_weeks_since_rep"] = np.where(
        cand["rep_last_week"] >= 0, last_week - cand["rep_last_week"], 99)
    cand["ui_price_ratio"] = cand["i_price_mean"] / (cand["u_price_mean"] + 1e-6)
    cand["i_pop_share"] = cand["i_n_sales"] / (cand["i_n_buyers"] + 1)

    num_cols = [c for c in cand.columns if c.startswith(("ui_", "u_", "i_"))]
    cand[num_cols] = cand[num_cols].fillna(0)
    return cand


# --------------------------------------------------------------------------- #
# Dataset per target week
# --------------------------------------------------------------------------- #
def build_week_dataset(trans, customers, articles, target_week,
                       i2v_model, cfg, train: bool):
    hist = trans[(trans["week"] < target_week) &
                 (trans["week"] >= target_week - cfg.hist_weeks)]
    truth = (trans[trans["week"] == target_week][["customer_id", "article_id"]]
             .drop_duplicates())

    active = hist[hist["week"] >= target_week - cfg.active_weeks]["customer_id"].unique()
    # evaluate/train only on customers who actually purchased in the target week
    users = np.intersect1d(active, truth["customer_id"].unique()).astype("int32")

    cand = gen_candidates(hist, articles, users, i2v_model, cfg)

    truth_pos = truth.copy()
    truth_pos["label"] = np.int8(1)
    cand = cand.merge(truth_pos, on=["customer_id", "article_id"], how="left")
    cand["label"] = cand["label"].fillna(0).astype("int8")

    hits = cand["label"].sum()
    recall = hits / len(truth[truth["customer_id"].isin(users)])
    print(f"  week {target_week}: users={len(users):,} candidates={len(cand):,} "
          f"pos={hits:,} candidate_recall={recall:.4f}")

    if train and cfg.neg_sample_rate < 1.0:
        rng = np.random.default_rng(cfg.seed + target_week)
        keep = (cand["label"] == 1) | (rng.random(len(cand)) < cfg.neg_sample_rate)
        cand = cand[keep]
        # groups must keep at least one positive to be informative
        pos_users = cand.loc[cand["label"] == 1, "customer_id"].unique()
        cand = cand[cand["customer_id"].isin(pos_users)]

    cand = add_features(cand, hist, customers, articles, cfg)
    cand["week"] = target_week
    return cand.sort_values("customer_id").reset_index(drop=True), truth


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def ndcg_at_k(pred: pd.DataFrame, truth: pd.DataFrame, k: int = 12) -> float:
    """pred: customer_id, article_id, score.  truth: customer_id, article_id."""
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    p = pred.sort_values(["customer_id", "score"], ascending=[True, False]).copy()
    p["rank"] = p.groupby("customer_id").cumcount()
    p = p[p["rank"] < k]

    t = truth.copy()
    t["rel"] = 1.0
    p = p.merge(t, on=["customer_id", "article_id"], how="left")
    p["rel"] = p["rel"].fillna(0.0)
    p["gain"] = p["rel"] * disc[p["rank"].values]
    dcg = p.groupby("customer_id")["gain"].sum()

    n_rel = truth.groupby("customer_id").size().clip(upper=k)
    idcg = n_rel.map(lambda n: disc[:n].sum())
    ndcg = (dcg.reindex(idcg.index).fillna(0.0) / idcg)
    return float(ndcg.mean())


def map_at_k(pred: pd.DataFrame, truth: pd.DataFrame, k: int = 12) -> float:
    p = pred.sort_values(["customer_id", "score"], ascending=[True, False]).copy()
    p["rank"] = p.groupby("customer_id").cumcount()
    p = p[p["rank"] < k]
    t = truth.copy()
    t["rel"] = 1.0
    p = p.merge(t, on=["customer_id", "article_id"], how="left")
    p["rel"] = p["rel"].fillna(0.0)
    p["cum_hits"] = p.groupby("customer_id")["rel"].cumsum()
    p["prec"] = p["cum_hits"] / (p["rank"] + 1)
    ap = (p["prec"] * p["rel"]).groupby(p["customer_id"]).sum()
    n_rel = truth.groupby("customer_id").size().clip(upper=k)
    return float((ap.reindex(n_rel.index).fillna(0.0) / n_rel).mean())


# --------------------------------------------------------------------------- #
# Diagnostics — run these to establish baseline before changing anything
# --------------------------------------------------------------------------- #
def full_diagnostics(trans, val_df, val_truth, pred, hist, cfg):
    """
    Prints a complete snapshot of the current model state.
    Call this AFTER training and prediction, BEFORE making any changes.
    Save the printed output — it's your reference baseline.
    """
    print("\n" + "=" * 65)
    print(" FULL DIAGNOSTICS (save this output as your baseline)")
    print("=" * 65)

    # ---- 1. Data shape ----
    print(f"\n[DATA SHAPE]")
    print(f"  Total transactions:   {len(trans):,}")
    print(f"  Unique customers:     {trans['customer_id'].nunique():,}")
    print(f"  Unique articles:      {trans['article_id'].nunique():,}")
    avg_txn = trans.groupby("customer_id").size()
    print(f"  Avg txn/user:         {avg_txn.mean():.1f}")
    print(f"  Median txn/user:      {avg_txn.median():.1f}")
    print(f"  Users with <5 txn:    {(avg_txn < 5).sum():,} "
          f"({(avg_txn < 5).mean()*100:.1f}%)")

    # ---- 2. Candidate recall ----
    print(f"\n[CANDIDATE RECALL]")
    val_users = val_df["customer_id"].unique()
    truth_in_scope = val_truth[val_truth["customer_id"].isin(val_users)]
    cand_pairs = set(zip(val_df["customer_id"], val_df["article_id"]))
    truth_pairs = set(zip(truth_in_scope["customer_id"],
                          truth_in_scope["article_id"]))
    recall = len(cand_pairs & truth_pairs) / len(truth_pairs)
    print(f"  Candidate recall:     {recall:.4f} ({recall*100:.1f}%)")
    print(f"  Truth items:          {len(truth_pairs):,}")
    print(f"  Recalled items:       {len(cand_pairs & truth_pairs):,}")
    print(f"  Candidates/user:      {len(val_df) / len(val_users):.0f}")

    # ---- 3. Candidate source breakdown ----
    print(f"\n[CANDIDATE SOURCE BREAKDOWN]")
    src_cols = [c for c in val_df.columns if c.startswith("src_")]
    for src in src_cols:
        n = int(val_df[src].sum())
        merged = val_df[val_df[src] == 1][["customer_id", "article_id"]]
        src_pairs = set(zip(merged["customer_id"], merged["article_id"]))
        src_hits = len(src_pairs & truth_pairs)
        src_recall = src_hits / len(truth_pairs) * 100 if truth_pairs else 0
        print(f"  {src:<20} candidates={n:>10,}  "
              f"truth_hits={src_hits:>6,}  recall={src_recall:>5.2f}%")

    # ---- 4. Label distribution ----
    print(f"\n[LABEL DISTRIBUTION]")
    print(f"  Positive rate:        {(val_df['label']>0).mean()*100:.2f}%")
    grp = val_df.groupby("customer_id").size()
    print(f"  Group sizes:          min={grp.min()}, "
          f"median={grp.median():.0f}, max={grp.max()}")
    pos_per_user = val_df[val_df["label"] > 0].groupby("customer_id").size()
    print(f"  Positives/user:       "
          f"mean={pos_per_user.mean():.1f}, "
          f"median={pos_per_user.median():.1f}")

    # ---- 5. Segmented NDCG ----
    print(f"\n[SEGMENTED NDCG@{cfg.k}]")
    user_act = hist.groupby("customer_id").size()
    segments = [
        ("heavy (20+ txns)",  lambda x: x >= 20),
        ("medium (5-19 txns)", lambda x: (x >= 5) & (x < 20)),
        ("light (<5 txns)",   lambda x: x < 5),
    ]
    print(f"  {'segment':<22} {'users':>7} {'pct':>6} "
          f"{'NDCG':>8} {'MAP':>8}")
    print(f"  {'-'*53}")
    for name, mask_fn in segments:
        uids = user_act[mask_fn(user_act)].index
        p_m = pred["customer_id"].isin(uids)
        t_m = val_truth["customer_id"].isin(uids)
        if t_m.sum() == 0:
            continue
        n = ndcg_at_k(pred[p_m], val_truth[t_m], cfg.k)
        m = map_at_k(pred[p_m], val_truth[t_m], cfg.k)
        n_users = val_truth.loc[t_m, "customer_id"].nunique()
        total_users = val_truth["customer_id"].nunique()
        pct = n_users / total_users * 100
        print(f"  {name:<22} {n_users:>7,} {pct:>5.1f}% "
              f"{n:>8.5f} {m:>8.5f}")

    # ---- 6. Overall metrics ----
    print(f"\n[OVERALL METRICS]")
    print(f"  NDCG@{cfg.k}:             "
          f"{ndcg_at_k(pred, val_truth, cfg.k):.5f}")
    print(f"  MAP@{cfg.k}:              "
          f"{map_at_k(pred, val_truth, cfg.k):.5f}")

    # ---- 7. Top features ----
    print(f"\n[TOP 15 FEATURES]")
    # (features are printed in main already, this is for the diagnostics log)

    print("\n" + "=" * 65)
    print(" END DIAGNOSTICS")
    print("=" * 65)


def test_candidate_sources(trans, articles, customers, val_week, cfg):
    """
    Test each candidate source in ISOLATION to measure its individual
    recall contribution. Run this to find which sources matter.
    """
    hist = trans[(trans["week"] < val_week) &
                 (trans["week"] >= val_week - cfg.hist_weeks)]
    truth = (trans[trans["week"] == val_week]
             [["customer_id", "article_id"]].drop_duplicates())
    active = hist[hist["week"] >= val_week - cfg.active_weeks][
        "customer_id"].unique()
    users = np.intersect1d(active, truth["customer_id"].unique())

    truth_scoped = truth[truth["customer_id"].isin(users)]
    truth_pairs = set(zip(truth_scoped["customer_id"],
                          truth_scoped["article_id"]))

    print("\n" + "=" * 70)
    print(" CANDIDATE SOURCE ANALYSIS")
    print("=" * 70)
    print(f"  Val week: {val_week}  |  Active users: {len(users):,}  "
          f"|  Truth items: {len(truth_pairs):,}\n")

    last_week = hist["week"].max()
    recent = hist[hist["week"] > last_week - cfg.repurchase_weeks]
    results = {}

    # --- A: Repurchase ---
    rep = recent[["customer_id", "article_id"]].drop_duplicates()
    rep = rep[rep["customer_id"].isin(users)]
    rep_pairs = set(zip(rep["customer_id"], rep["article_id"]))
    results["A. repurchase"] = rep_pairs

    # --- B: Global popular ---
    pop_items = (hist[hist["week"] == last_week]
                 .groupby("article_id").size()
                 .sort_values(ascending=False)
                 .head(cfg.global_topk).index.values)
    gpop_pairs = set()
    for u in users:
        for a in pop_items:
            gpop_pairs.add((u, a))
    results[f"B. global_pop (top {cfg.global_topk})"] = gpop_pairs

    # --- C: Dept popular ---
    h = recent.merge(articles[["article_id", "department_no"]],
                     on="article_id", how="left")
    user_dept = (h.groupby(["customer_id", "department_no"]).size()
                  .rename("n").reset_index())
    user_dept["r"] = user_dept.groupby("customer_id")["n"].rank(
        method="first", ascending=False)
    user_dept = user_dept[user_dept["r"] <= cfg.user_top_depts]

    dept_top = (h.groupby(["department_no", "article_id"]).size()
                 .rename("n").reset_index())
    dept_top["dept_rank"] = dept_top.groupby("department_no")["n"].rank(
        method="first", ascending=False)
    dept_top = dept_top[dept_top["dept_rank"] <= cfg.dept_topk]

    dpop = user_dept.merge(dept_top, on="department_no", how="inner")
    dpop = dpop[dpop["customer_id"].isin(users)]
    dpop_pairs = set(zip(dpop["customer_id"], dpop["article_id"]))
    results[f"C. dept_pop (top {cfg.dept_topk})"] = dpop_pairs

    # --- Print individual results ---
    print(f"  {'source':<30} {'candidates':>12} {'hits':>8} "
          f"{'recall':>8} {'unique_hits':>12}")
    print(f"  {'-'*72}")

    cumulative = set()
    for name, pairs in results.items():
        hits = len(pairs & truth_pairs)
        recall = hits / len(truth_pairs) * 100 if truth_pairs else 0
        unique_hits = len((pairs & truth_pairs) - cumulative)
        print(f"  {name:<30} {len(pairs):>12,} {hits:>8,} "
              f"{recall:>7.2f}% {unique_hits:>12,}")
        cumulative |= pairs

    combined_hits = len(cumulative & truth_pairs)
    combined_recall = combined_hits / len(truth_pairs) * 100
    print(f"\n  {'COMBINED':<30} {len(cumulative):>12,} "
          f"{combined_hits:>8,} {combined_recall:>7.2f}%")

    # --- What recall COULD be with larger topk? ---
    print(f"\n  [WHAT IF: larger global_topk?]")
    for topk in [50, 100, 200, 500]:
        pop_items_k = (hist[hist["week"] == last_week]
                       .groupby("article_id").size()
                       .sort_values(ascending=False)
                       .head(topk).index.values)
        test_pairs = set()
        for u in users:
            for a in pop_items_k:
                test_pairs.add((u, a))
        combined_test = (cumulative - gpop_pairs) | test_pairs
        test_hits = len(combined_test & truth_pairs)
        test_recall = test_hits / len(truth_pairs) * 100
        print(f"    global_topk={topk:<4} → recall={test_recall:.2f}%  "
              f"(+{test_recall - combined_recall:.2f}%)")

    print("=" * 70)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(cfg: Config, submit: bool = False):
    os.makedirs(cfg.out_dir, exist_ok=True)
    trans, customers, articles = load_data(cfg)

    max_week = int(trans["week"].max())
    val_week = max_week
    train_weeks = list(range(val_week - cfg.n_train_weeks, val_week))

    # Train Item2Vec on data before validation week (no leakage)
    i2v_train_data = trans[trans["week"] < val_week]
    i2v_model = train_item2vec(i2v_train_data, cfg)
    del i2v_train_data
    gc.collect()

    print("\nbuilding training weeks ...")
    train_parts = [build_week_dataset(trans, customers, articles, w,
                                      i2v_model, cfg, train=True)[0]
                   for w in train_weeks]
    train_df = pd.concat(train_parts, ignore_index=True)
    del train_parts
    gc.collect()

    print("\nbuilding validation week ...")
    val_df, val_truth = build_week_dataset(trans, customers, articles, val_week,
                                           i2v_model, cfg, train=False)
    val_truth = val_truth[val_truth["customer_id"].isin(val_df["customer_id"].unique())]

    drop = ["customer_id", "article_id", "label", "week", "rep_last_week", "product_code"]
    # i2v_similarity and i2v_rank ARE kept as features — they came from candidates
    features = [c for c in train_df.columns if c not in drop]
    cats = [c for c in CAT_COLS if c in features]
    for c in cats:
        train_df[c] = train_df[c].astype("int32")
        val_df[c] = val_df[c].astype("int32")

    # groups: lambdarank needs contiguous blocks per customer (rows already sorted)
    train_df = train_df.sort_values(["week", "customer_id"]).reset_index(drop=True)
    g_train = train_df.groupby(["week", "customer_id"], sort=False).size().values
    g_val = val_df.groupby("customer_id", sort=False).size().values

    print(f"\ntrain rows={len(train_df):,} | val rows={len(val_df):,} "
          f"| features={len(features)}")

    ranker = lgb.LGBMRanker(**cfg.lgb_params, random_state=cfg.seed)
    ranker.fit(
        train_df[features], train_df["label"], group=g_train,
        eval_set=[(val_df[features], val_df["label"])],
        eval_group=[g_val],
        eval_at=[cfg.k],
        categorical_feature=cats,
        callbacks=[lgb.early_stopping(60, verbose=True), lgb.log_evaluation(50)],
    )

    # ---------------- evaluation ----------------
    val_df["score"] = ranker.predict(val_df[features])
    pred = val_df[["customer_id", "article_id", "score"]]
    print("\n================ validation (week %d) ================" % val_week)
    print(f"NDCG@{cfg.k} : {ndcg_at_k(pred, val_truth, cfg.k):.5f}")
    print(f"MAP@{cfg.k}  : {map_at_k(pred, val_truth, cfg.k):.5f}")

    # popularity baseline for reference
    base_items = (trans[trans['week'] == val_week - 1].groupby('article_id')
                  .size().sort_values(ascending=False).head(cfg.k).index.values)
    users = val_truth["customer_id"].unique()
    base = pd.DataFrame({"customer_id": np.repeat(users, cfg.k),
                         "article_id": np.tile(base_items, len(users)),
                         "score": np.tile(np.arange(cfg.k, 0, -1), len(users))})
    print(f"NDCG@{cfg.k} (popularity baseline): {ndcg_at_k(base, val_truth, cfg.k):.5f}")

    imp = (pd.DataFrame({"feature": features, "gain": ranker.feature_importances_})
           .sort_values("gain", ascending=False))
    imp.to_csv(os.path.join(cfg.out_dir, "feature_importance.csv"), index=False)
    print("\ntop 20 features:")
    print(imp.head(20).to_string(index=False))

    ranker.booster_.save_model(os.path.join(cfg.out_dir, "lgbm_ranker.txt"))

    # ==================== DIAGNOSTICS ====================
    # These two calls print everything you need to establish baseline.
    # Save the full terminal output before making ANY changes.

    val_hist = trans[(trans["week"] < val_week) &
                     (trans["week"] >= val_week - cfg.hist_weeks)]

    # 1. Full diagnostics: data shape, recall, sources, segments
    full_diagnostics(trans, val_df, val_truth, pred, val_hist, cfg)

    # 2. Source-level analysis: which sources recall truth items?
    test_candidate_sources(trans, articles, customers, val_week, cfg)

    # ---------------- optional submission ----------------
    if submit:
        print("\nbuilding submission (predicting the week after the last one) ...")
        sub_hist = trans[trans["week"] >= max_week - cfg.hist_weeks + 1]
        users = sub_hist[sub_hist["week"] >= max_week - cfg.active_weeks + 1]["customer_id"].unique()
        cand = gen_candidates(sub_hist, articles, users, i2v_model, cfg)
        cand = add_features(cand, sub_hist, customers, articles, cfg)
        for c in cats:
            cand[c] = cand[c].astype("int32")
        cand["score"] = ranker.predict(cand[features])
        cand = cand.sort_values(["customer_id", "score"], ascending=[True, False])
        cand["rank"] = cand.groupby("customer_id").cumcount()
        top = cand[cand["rank"] < cfg.k]
        recs = (top.groupby("customer_id")["article_id"]
                .apply(lambda s: " ".join(f"0{a}" for a in s)).rename("prediction"))
        all_cust = pd.read_csv(os.path.join(cfg.data_dir, "customers.csv"),
                               usecols=["customer_id"])
        all_cust["idx"] = np.arange(len(all_cust), dtype="int32")
        out = all_cust.merge(recs, left_on="idx", right_index=True, how="left")
        fallback = " ".join(f"0{a}" for a in base_items)
        out["prediction"] = out["prediction"].fillna(fallback)
        path = os.path.join(cfg.out_dir, "submission.csv")
        out[["customer_id", "prediction"]].to_csv(path, index=False)
        print("wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="./data")
    ap.add_argument("--out_dir", default="./output")
    ap.add_argument("--n_train_weeks", type=int, default=4)
    ap.add_argument("--neg_sample_rate", type=float, default=0.10)
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args()

    cfg = Config(data_dir=args.data_dir, out_dir=args.out_dir,
                 n_train_weeks=args.n_train_weeks,
                 neg_sample_rate=args.neg_sample_rate)
    main(cfg, submit=args.submit)
