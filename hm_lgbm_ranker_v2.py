"""
H&M LightGBM Ranker — V2 with Item2Vec
========================================

Key improvements over v1:
  [FIX-1–6] All previous fixes (see v1 docstring)
  [FIX-8]   Item2Vec candidate generation — trains item embeddings from
            purchase sequences, retrieves nearest-neighbor items per user.
            This is the single biggest recall booster.
  [FIX-9]   Item2Vec similarity features — i2v_similarity (user–item cosine),
            i2v_rank, and user-level embedding stats become ranker features.
  [FIX-10]  Segmented evaluation — breaks NDCG by user activity level so
            you can see where the model works vs. where cold-start kills it.
  [FIX-11]  Global topk raised to 100 for broader popularity recall.

Usage:
    pip install gensim lightgbm pandas numpy
    python hm_lgbm_ranker_v2.py --data_dir /path/to/hm_folder
"""

from __future__ import annotations

import argparse
import gc
import os
from collections import Counter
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

    # temporal setup
    n_train_weeks: int = 8
    hist_weeks: int = 16
    active_weeks: int = 10

    # candidate generation
    repurchase_weeks: int = 8
    global_topk: int = 100          # [FIX-11] was 48
    dept_topk: int = 12
    user_top_depts: int = 5
    cf_topk: int = 20
    age_group_topk: int = 12
    i2v_topk: int = 30              # [FIX-8] Item2Vec candidates per user

    # Item2Vec
    i2v_dim: int = 64               # embedding dimension
    i2v_window: int = 5             # context window
    i2v_min_count: int = 5          # ignore items with fewer purchases
    i2v_epochs: int = 15
    i2v_user_recent_n: int = 15     # how many recent items to use per user

    # training
    neg_sample_rate: float = 0.25
    min_neg_per_group: int = 10
    k: int = 12
    seed: int = 42

    lgb_params: dict = field(default_factory=lambda: {
        "objective": "lambdarank",
        "metric": "ndcg",
        "boosting_type": "gbdt",
        "n_estimators": 1500,
        "learning_rate": 0.03,
        "num_leaves": 127,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_lambda": 2.0,
        "reg_alpha": 0.1,
        "lambdarank_truncation_level": 12,
        "max_depth": -1,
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

    cust_index = pd.Series(
        np.arange(len(customers), dtype="int32"), index=customers["customer_id"].values
    )
    trans["customer_id"] = trans["customer_id"].map(cust_index).astype("int32")
    customers["customer_id"] = customers["customer_id"].map(cust_index).astype("int32")

    # ---- customers cleanup
    customers["age"] = customers["age"].fillna(-1).astype("int16")
    customers["age_bucket"] = pd.cut(
        customers["age"], bins=[-2, 0, 20, 30, 40, 50, 60, 100],
        labels=[0, 1, 2, 3, 4, 5, 6]
    ).astype("int8")
    customers["FN"] = customers["FN"].fillna(0).astype("int8")
    customers["Active"] = customers["Active"].fillna(0).astype("int8")
    for c in ["club_member_status", "fashion_news_frequency"]:
        customers[c] = customers[c].fillna("NA").astype("category").cat.codes.astype("int8")
    customers = customers.drop(columns=["postal_code"], errors="ignore")

    # ---- articles cleanup
    keep = ["article_id", "product_code"] + [c for c in CAT_COLS if c in articles.columns]
    articles = articles[keep].copy()
    for c in articles.columns:
        if articles[c].dtype == object:
            articles[c] = articles[c].astype("category").cat.codes
        articles[c] = pd.to_numeric(articles[c], downcast="integer")

    # ---- week index
    last_date = trans["t_dat"].max()
    trans["week"] = ((last_date - trans["t_dat"]).dt.days // 7).astype("int16")
    trans["week"] = (trans["week"].max() - trans["week"]).astype("int16")
    trans["dow"] = trans["t_dat"].dt.dayofweek.astype("int8")

    print(f"  transactions={len(trans):,}  customers={len(customers):,} "
          f"articles={len(articles):,}  weeks=0..{trans['week'].max()}")
    return trans, customers, articles


# --------------------------------------------------------------------------- #
# Item2Vec  [FIX-8]
# --------------------------------------------------------------------------- #
def train_item2vec(trans: pd.DataFrame, cfg: Config) -> Word2Vec:
    """Train item embeddings from user purchase sequences."""
    print("\ntraining Item2Vec ...")

    # each user's chronological purchase history = one "sentence"
    sequences = (trans.sort_values("t_dat")
                 .groupby("customer_id")["article_id"]
                 .apply(lambda x: [str(a) for a in x])
                 .tolist())

    # filter short sequences (< 3 items gives no meaningful context)
    sequences = [s for s in sequences if len(s) >= 3]
    avg_len = np.mean([len(s) for s in sequences])
    print(f"  {len(sequences):,} sequences, avg length {avg_len:.1f}")

    model = Word2Vec(
        sentences=sequences,
        vector_size=cfg.i2v_dim,
        window=cfg.i2v_window,
        min_count=cfg.i2v_min_count,
        sg=1,                   # skip-gram works better for recommendations
        workers=os.cpu_count(),
        epochs=cfg.i2v_epochs,
        seed=cfg.seed,
    )
    print(f"  vocabulary size: {len(model.wv):,} items")
    return model


def get_user_embedding(model: Word2Vec, item_ids: list[int]) -> np.ndarray | None:
    """Compute a user's embedding as the mean of their recent item vectors."""
    vocab = model.wv.key_to_index
    valid = [str(a) for a in item_ids if str(a) in vocab]
    if not valid:
        return None
    vectors = np.array([model.wv[v] for v in valid])
    return vectors.mean(axis=0)


def get_i2v_candidates(model: Word2Vec, hist: pd.DataFrame,
                       users: np.ndarray, cfg: Config) -> pd.DataFrame:
    """For each user, retrieve Item2Vec nearest-neighbor candidates."""
    print("    building Item2Vec candidates ...")
    vocab = set(model.wv.key_to_index.keys())

    # each user's most recent N items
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
        recent_items = user_recent[uid]
        valid_items = [str(a) for a in recent_items if str(a) in vocab]
        if not valid_items:
            n_skipped += 1
            continue

        # user embedding = mean of recent item embeddings
        user_vec = np.mean([model.wv[v] for v in valid_items], axis=0)

        # find nearest items not already purchased
        purchased = set(valid_items)
        # request extra to account for filtering purchased items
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

    cand = pd.DataFrame(rows)
    if len(cand) == 0:
        # return empty df with correct schema
        cand = pd.DataFrame(columns=["customer_id", "article_id",
                                     "i2v_similarity", "i2v_rank", "src_item2vec"])
    else:
        cand["customer_id"] = cand["customer_id"].astype("int32")
        cand["article_id"] = cand["article_id"].astype("int32")
        cand["src_item2vec"] = np.int8(1)

    print(f"    Item2Vec candidates: {len(cand):,} "
          f"(skipped {n_skipped:,} users with no valid items)")
    return cand


def compute_i2v_features(cand: pd.DataFrame, model: Word2Vec,
                         hist: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    [FIX-9] Compute Item2Vec similarity features for ALL candidates,
    not just those from the Item2Vec source.

    This gives the ranker a personalized relevance score for every candidate.
    """
    vocab = model.wv.key_to_index

    # precompute user embeddings
    user_recent = (hist.sort_values("t_dat")
                   .groupby("customer_id")["article_id"]
                   .apply(lambda x: list(x.tail(cfg.i2v_user_recent_n)))
                   .to_dict())

    user_embeddings = {}
    for uid in cand["customer_id"].unique():
        if uid not in user_recent:
            continue
        valid = [str(a) for a in user_recent[uid] if str(a) in vocab]
        if valid:
            user_embeddings[uid] = np.mean([model.wv[v] for v in valid], axis=0)

    # compute cosine similarity between user embedding and candidate item embedding
    sims = np.full(len(cand), 0.0, dtype="float32")
    for idx in range(len(cand)):
        uid = cand.iloc[idx]["customer_id"]
        aid = str(cand.iloc[idx]["article_id"])
        if uid in user_embeddings and aid in vocab:
            u_vec = user_embeddings[uid]
            i_vec = model.wv[aid]
            dot = np.dot(u_vec, i_vec)
            norm = np.linalg.norm(u_vec) * np.linalg.norm(i_vec) + 1e-8
            sims[idx] = dot / norm

    cand["i2v_sim_all"] = sims

    # user-level embedding stats: how "mainstream" is the user's taste?
    # (distance from the global mean embedding)
    all_vectors = model.wv.vectors
    global_mean = all_vectors.mean(axis=0)
    u_mainstream = {}
    for uid, u_vec in user_embeddings.items():
        dot = np.dot(u_vec, global_mean)
        norm = np.linalg.norm(u_vec) * np.linalg.norm(global_mean) + 1e-8
        u_mainstream[uid] = dot / norm

    cand["u_i2v_mainstream"] = cand["customer_id"].map(u_mainstream).fillna(0).astype("float32")

    return cand


# --------------------------------------------------------------------------- #
# Candidate generation
# --------------------------------------------------------------------------- #
def gen_candidates(hist: pd.DataFrame, articles: pd.DataFrame,
                   customers: pd.DataFrame, users: np.ndarray,
                   i2v_model: Word2Vec | None,
                   cfg: Config) -> pd.DataFrame:
    """Build (customer_id, article_id) candidate pairs from history only."""
    last_week = hist["week"].max()
    frames = []

    # ---- A. repurchase --------------------------------------------------------
    recent = hist[hist["week"] > last_week - cfg.repurchase_weeks]
    rep = (recent.groupby(["customer_id", "article_id"])
                 .agg(rep_cnt=("week", "size"), rep_last_week=("week", "max"))
                 .reset_index())
    rep["rep_rank"] = rep.groupby("customer_id")["rep_cnt"].rank(
        method="first", ascending=False).astype("int16")
    rep["src_repurchase"] = np.int8(1)
    frames.append(rep)

    # ---- B. global top sellers ------------------------------------------------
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

    # ---- C. dept popular ------------------------------------------------------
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

    # ---- D. Item-CF: co-purchase candidates -----------------------------------
    print("    building item-CF candidates ...")
    user_items = recent.groupby("customer_id")["article_id"].apply(set)

    copurch = Counter()
    for items in user_items.values:
        items = list(items)
        if len(items) > 50:
            items = items[:50]
        for idx_a, a in enumerate(items):
            for b in items[idx_a + 1:]:
                copurch[(a, b)] += 1
                copurch[(b, a)] += 1

    copurch_df = pd.DataFrame(
        [(a, b, c) for (a, b), c in copurch.items()],
        columns=["article_id", "co_article_id", "co_cnt"]
    )
    copurch_df["co_rank"] = copurch_df.groupby("article_id")["co_cnt"].rank(
        method="first", ascending=False)
    copurch_df = copurch_df[copurch_df["co_rank"] <= cfg.cf_topk]

    user_recent_pairs = recent[["customer_id", "article_id"]].drop_duplicates()
    cf_cand = user_recent_pairs.merge(
        copurch_df[["article_id", "co_article_id", "co_rank"]],
        on="article_id", how="inner"
    )
    cf_cand = cf_cand.rename(columns={"article_id": "source_article",
                                       "co_article_id": "article_id"})
    cf_cand = (cf_cand.groupby(["customer_id", "article_id"])
               .agg(cf_rank=("co_rank", "min")).reset_index())
    cf_cand["src_cf"] = np.int8(1)
    cf_cand = cf_cand[cf_cand["customer_id"].isin(users)]
    frames.append(cf_cand)
    del copurch, copurch_df, cf_cand
    gc.collect()

    # ---- E. Age-group popular items -------------------------------------------
    age_map = customers[["customer_id", "age_bucket"]].copy()
    h_age = recent.merge(age_map, on="customer_id", how="left")
    age_pop = (h_age.groupby(["age_bucket", "article_id"]).size()
               .rename("n").reset_index())
    age_pop["age_rank"] = age_pop.groupby("age_bucket")["n"].rank(
        method="first", ascending=False).astype("int16")
    age_pop = age_pop[age_pop["age_rank"] <= cfg.age_group_topk]

    user_age = age_map[age_map["customer_id"].isin(users)]
    agpop = user_age.merge(
        age_pop[["age_bucket", "article_id", "age_rank"]],
        on="age_bucket", how="inner"
    )[["customer_id", "article_id", "age_rank"]]
    agpop["src_age_pop"] = np.int8(1)
    frames.append(agpop)
    del h_age, age_pop, agpop
    gc.collect()

    # ---- F. [FIX-8] Item2Vec nearest-neighbor candidates ----------------------
    if i2v_model is not None:
        i2v_cand = get_i2v_candidates(i2v_model, hist, users, cfg)
        if len(i2v_cand) > 0:
            frames.append(i2v_cand)
        del i2v_cand
        gc.collect()

    # ---- merge all sources ----------------------------------------------------
    all_sources = ["src_repurchase", "src_global_pop", "src_dept_pop",
                   "src_cf", "src_age_pop", "src_item2vec"]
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
                 ("cf_rank", 999), ("age_rank", 999),
                 ("i2v_rank", 999), ("i2v_similarity", 0.0)]:
        if c in cand.columns:
            cand[c] = cand[c].fillna(v)

    cand["customer_id"] = cand["customer_id"].astype("int32")
    cand["article_id"] = cand["article_id"].astype("int32")

    print(f"    total candidates: {len(cand):,}")
    return cand


# --------------------------------------------------------------------------- #
# Feature engineering
# --------------------------------------------------------------------------- #
def add_features(cand, hist, customers, articles,
                 i2v_model: Word2Vec | None, cfg: Config) -> pd.DataFrame:
    last_week = hist["week"].max()
    last_date = hist["t_dat"].max()

    # ---------- user features ----------
    u = hist.groupby("customer_id").agg(
        u_n_trans=("article_id", "size"),
        u_n_items=("article_id", "nunique"),
        u_price_mean=("price", "mean"),
        u_price_max=("price", "max"),
        u_price_min=("price", "min"),
        u_price_std=("price", "std"),
        u_last_date=("t_dat", "max"),
        u_first_date=("t_dat", "min"),
        u_online_ratio=("sales_channel_id", "mean"),
    ).reset_index()
    u["u_days_since_last"] = (last_date - u["u_last_date"]).dt.days.astype("int16")
    u["u_tenure_days"] = (last_date - u["u_first_date"]).dt.days.astype("int16")
    u["u_freq"] = u["u_n_trans"] / (u["u_tenure_days"] + 1)
    u = u.drop(columns=["u_last_date", "u_first_date"])

    u["u_recency_bucket"] = pd.cut(
        u["u_days_since_last"], bins=[-1, 7, 14, 30, 60, 9999],
        labels=[0, 1, 2, 3, 4]
    ).astype("int8")

    # user diversity — entropy of departments purchased
    h_dept = hist.merge(articles[["article_id", "department_no"]], on="article_id", how="left")
    dept_counts = h_dept.groupby(["customer_id", "department_no"]).size().reset_index(name="cnt")
    dept_total = dept_counts.groupby("customer_id")["cnt"].sum().rename("total")
    dept_counts = dept_counts.merge(dept_total, on="customer_id")
    dept_counts["p"] = dept_counts["cnt"] / dept_counts["total"]
    dept_counts["entropy_term"] = -dept_counts["p"] * np.log2(dept_counts["p"] + 1e-10)
    u_entropy = (dept_counts.groupby("customer_id")["entropy_term"]
                 .sum().rename("u_dept_entropy").reset_index())
    u = u.merge(u_entropy, on="customer_id", how="left")
    u["u_dept_entropy"] = u["u_dept_entropy"].fillna(0)
    del h_dept, dept_counts, dept_total, u_entropy
    gc.collect()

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

    # recency-windowed popularity
    for w in (1, 2, 4):
        s = (hist[hist["week"] > last_week - w].groupby("article_id")
             .size().rename(f"i_sales_{w}w").reset_index())
        i = i.merge(s, on="article_id", how="left")
    for col in ["i_sales_1w", "i_sales_2w", "i_sales_4w"]:
        i[col] = i[col].fillna(0)

    # trend and acceleration
    i["i_trend"] = i["i_sales_1w"] / (i["i_sales_4w"] / 4 + 1)
    i["i_trend_2w"] = i["i_sales_1w"] / (i["i_sales_2w"] / 2 + 1)
    i["i_sales_w2_only"] = i["i_sales_2w"] - i["i_sales_1w"]
    i["i_accel"] = (i["i_sales_1w"] - i["i_sales_w2_only"]) / (i["i_sales_w2_only"] + 1)

    # repeat-buy ratio
    repeat = hist.groupby("article_id").agg(
        total_txn=("customer_id", "size"),
        unique_buyers=("customer_id", "nunique"),
    ).reset_index()
    repeat["i_repeat_ratio"] = ((repeat["total_txn"] - repeat["unique_buyers"])
                                / (repeat["total_txn"] + 1))
    i = i.merge(repeat[["article_id", "i_repeat_ratio"]], on="article_id", how="left")

    # weekend ratio
    if "dow" in hist.columns:
        weekend = (hist[hist["dow"].isin([5, 6])].groupby("article_id")
                   .size().rename("wknd").reset_index())
        total = hist.groupby("article_id").size().rename("tot").reset_index()
        wk = weekend.merge(total, on="article_id", how="right")
        wk["i_weekend_ratio"] = wk["wknd"].fillna(0) / (wk["tot"] + 1)
        i = i.merge(wk[["article_id", "i_weekend_ratio"]], on="article_id", how="left")
        del weekend, total, wk

    # price z-score within category
    i_with_dept = i.merge(articles[["article_id", "department_no"]], on="article_id", how="left")
    dept_price = (i_with_dept.groupby("department_no")["i_price_mean"]
                  .agg(["mean", "std"]).reset_index())
    dept_price.columns = ["department_no", "dept_price_mean", "dept_price_std"]
    i_with_dept = i_with_dept.merge(dept_price, on="department_no", how="left")
    i["i_price_zscore"] = ((i_with_dept["i_price_mean"] - i_with_dept["dept_price_mean"])
                           / (i_with_dept["dept_price_std"] + 1e-6))
    del i_with_dept, dept_price

    # ---------- user x metadata affinity ----------
    h = hist.merge(articles, on="article_id", how="left")
    affinity = {}
    for col, name in [("product_code", "pc"), ("department_no", "dept"),
                      ("product_type_no", "ptype"), ("colour_group_code", "colour"),
                      ("index_group_no", "idxg"),
                      ("section_no", "sec"), ("garment_group_no", "ggrp")]:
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

    # user-item derived features
    cand["ui_weeks_since_rep"] = np.where(
        cand["rep_last_week"] >= 0, last_week - cand["rep_last_week"], 99)
    cand["ui_price_ratio"] = cand["i_price_mean"] / (cand["u_price_mean"] + 1e-6)
    cand["i_pop_share"] = cand["i_n_sales"] / (cand["i_n_buyers"] + 1)

    # price range match
    cand["ui_price_above_max"] = (cand["i_price_mean"] - cand["u_price_max"]).clip(lower=0)
    cand["ui_price_below_min"] = (cand["u_price_min"] - cand["i_price_mean"]).clip(lower=0)

    # normalized affinity
    for aff_col in ["ui_pc_cnt", "ui_dept_cnt", "ui_ptype_cnt",
                    "ui_colour_cnt", "ui_idxg_cnt", "ui_sec_cnt", "ui_ggrp_cnt"]:
        if aff_col in cand.columns:
            cand[f"{aff_col}_norm"] = cand[aff_col] / (cand["u_n_trans"] + 1)

    # [FIX-9] Item2Vec features for ALL candidates
    if i2v_model is not None:
        print("    computing Item2Vec similarity features ...")
        cand = compute_i2v_features(cand, i2v_model, hist, cfg)

    num_cols = [c for c in cand.columns if c.startswith(("ui_", "u_", "i_"))]
    cand[num_cols] = cand[num_cols].fillna(0)
    return cand


# --------------------------------------------------------------------------- #
# Dataset per target week
# --------------------------------------------------------------------------- #
def build_week_dataset(trans, customers, articles, target_week,
                       i2v_model: Word2Vec | None, cfg, train: bool):
    hist = trans[(trans["week"] < target_week) &
                 (trans["week"] >= target_week - cfg.hist_weeks)]
    truth = (trans[trans["week"] == target_week][["customer_id", "article_id"]]
             .drop_duplicates())

    active = hist[hist["week"] >= target_week - cfg.active_weeks]["customer_id"].unique()
    users = np.intersect1d(active, truth["customer_id"].unique()).astype("int32")

    cand = gen_candidates(hist, articles, customers, users, i2v_model, cfg)

    # graded relevance
    truth_counts = (trans[trans["week"] == target_week]
                    .groupby(["customer_id", "article_id"]).size()
                    .rename("buy_count").reset_index())
    truth_counts["label"] = truth_counts["buy_count"].clip(upper=3).astype("float32")

    cand = cand.merge(truth_counts[["customer_id", "article_id", "label"]],
                      on=["customer_id", "article_id"], how="left")
    cand["label"] = cand["label"].fillna(0).astype("float32")

    hits = (cand["label"] > 0).sum()
    total_truth = len(truth[truth["customer_id"].isin(users)])
    recall = hits / total_truth if total_truth > 0 else 0
    print(f"  week {target_week}: users={len(users):,} candidates={len(cand):,} "
          f"pos={hits:,} candidate_recall={recall:.4f}")

    # negative sampling
    if train and cfg.neg_sample_rate < 1.0:
        rng = np.random.default_rng(cfg.seed + target_week)
        is_pos = cand["label"] > 0
        sampled = rng.random(len(cand)) < cfg.neg_sample_rate
        keep = is_pos | sampled

        # guarantee minimum negatives per group
        neg_per_user = cand.loc[~is_pos & keep].groupby("customer_id").size()
        under_min = neg_per_user[neg_per_user < cfg.min_neg_per_group].index
        for uid in under_min:
            uid_neg_idx = cand.index[(cand["customer_id"] == uid) & (~is_pos) & (~keep)]
            needed = cfg.min_neg_per_group - int(neg_per_user.get(uid, 0))
            if needed > 0 and len(uid_neg_idx) > 0:
                pick = rng.choice(uid_neg_idx,
                                  size=min(needed, len(uid_neg_idx)), replace=False)
                keep.iloc[pick] = True

        cand = cand[keep]
        pos_users = cand.loc[cand["label"] > 0, "customer_id"].unique()
        cand = cand[cand["customer_id"].isin(pos_users)]

    cand = add_features(cand, hist, customers, articles, i2v_model, cfg)
    cand["week"] = target_week
    return cand.sort_values("customer_id").reset_index(drop=True), truth


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def ndcg_at_k(pred: pd.DataFrame, truth: pd.DataFrame, k: int = 12) -> float:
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


def segmented_eval(pred, truth, hist, k=12):
    """[FIX-10] Evaluate NDCG broken down by user activity level."""
    user_activity = hist.groupby("customer_id").size()
    segments = {
        "heavy (20+ txns)":  user_activity[user_activity >= 20].index,
        "medium (5-19)":     user_activity[(user_activity >= 5) & (user_activity < 20)].index,
        "light (< 5)":       user_activity[user_activity < 5].index,
    }
    print(f"\n{'segment':<22} {'users':>8} {'NDCG@'+str(k):>10} {'MAP@'+str(k):>10}")
    print("-" * 52)
    for name, user_ids in segments.items():
        p_mask = pred["customer_id"].isin(user_ids)
        t_mask = truth["customer_id"].isin(user_ids)
        if t_mask.sum() == 0:
            continue
        n = ndcg_at_k(pred[p_mask], truth[t_mask], k)
        m = map_at_k(pred[p_mask], truth[t_mask], k)
        n_users = truth.loc[t_mask, "customer_id"].nunique()
        print(f"  {name:<20} {n_users:>8,} {n:>10.5f} {m:>10.5f}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(cfg: Config, submit: bool = False):
    os.makedirs(cfg.out_dir, exist_ok=True)
    trans, customers, articles = load_data(cfg)

    max_week = int(trans["week"].max())
    val_week = max_week
    train_weeks = list(range(val_week - cfg.n_train_weeks, val_week))

    # [FIX-8] Train Item2Vec on all data before the validation week
    i2v_train_data = trans[trans["week"] < val_week]
    i2v_model = train_item2vec(i2v_train_data, cfg)
    del i2v_train_data
    gc.collect()

    print("\nbuilding training weeks ...")
    train_parts = []
    for w in train_weeks:
        part, _ = build_week_dataset(trans, customers, articles, w,
                                     i2v_model, cfg, train=True)
        train_parts.append(part)
    train_df = pd.concat(train_parts, ignore_index=True)
    del train_parts
    gc.collect()

    print("\nbuilding validation week ...")
    val_df, val_truth = build_week_dataset(trans, customers, articles, val_week,
                                           i2v_model, cfg, train=False)
    val_truth = val_truth[val_truth["customer_id"].isin(val_df["customer_id"].unique())]

    drop = ["customer_id", "article_id", "label", "week", "rep_last_week",
            "product_code", "age_bucket"]
    features = [c for c in train_df.columns if c not in drop]
    cats = [c for c in CAT_COLS if c in features]
    for c in cats:
        train_df[c] = train_df[c].astype("int32")
        val_df[c] = val_df[c].astype("int32")

    train_df = train_df.sort_values(["week", "customer_id"]).reset_index(drop=True)
    g_train = train_df.groupby(["week", "customer_id"], sort=False).size().values
    g_val = val_df.groupby("customer_id", sort=False).size().values

    print(f"\ntrain rows={len(train_df):,} | val rows={len(val_df):,} "
          f"| features={len(features)}")
    print(f"features: {features}\n")

    ranker = lgb.LGBMRanker(**cfg.lgb_params, random_state=cfg.seed)
    ranker.fit(
        train_df[features], train_df["label"], group=g_train,
        eval_set=[(val_df[features], val_df["label"])],
        eval_group=[g_val],
        eval_at=[cfg.k],
        categorical_feature=cats,
        callbacks=[lgb.early_stopping(80, verbose=True), lgb.log_evaluation(50)],
    )

    # ---------------- evaluation ----------------
    val_df["score"] = ranker.predict(val_df[features])
    pred = val_df[["customer_id", "article_id", "score"]]

    print("\n" + "=" * 55)
    print(f" VALIDATION  (week {val_week})")
    print("=" * 55)
    ndcg = ndcg_at_k(pred, val_truth, cfg.k)
    mapk = map_at_k(pred, val_truth, cfg.k)
    print(f"  NDCG@{cfg.k} : {ndcg:.5f}")
    print(f"  MAP@{cfg.k}  : {mapk:.5f}")

    # popularity baseline
    base_items = (trans[trans['week'] == val_week - 1].groupby('article_id')
                  .size().sort_values(ascending=False).head(cfg.k).index.values)
    base_users = val_truth["customer_id"].unique()
    base = pd.DataFrame({"customer_id": np.repeat(base_users, cfg.k),
                         "article_id": np.tile(base_items, len(base_users)),
                         "score": np.tile(np.arange(cfg.k, 0, -1), len(base_users))})
    print(f"  NDCG@{cfg.k} (popularity baseline): "
          f"{ndcg_at_k(base, val_truth, cfg.k):.5f}")

    # [FIX-10] segmented evaluation
    val_hist = trans[(trans["week"] < val_week) &
                     (trans["week"] >= val_week - cfg.hist_weeks)]
    segmented_eval(pred, val_truth, val_hist, cfg.k)

    # feature importance
    imp = (pd.DataFrame({"feature": features, "gain": ranker.feature_importances_})
           .sort_values("gain", ascending=False))
    imp.to_csv(os.path.join(cfg.out_dir, "feature_importance.csv"), index=False)
    print("\ntop 30 features:")
    print(imp.head(30).to_string(index=False))

    ranker.booster_.save_model(os.path.join(cfg.out_dir, "lgbm_ranker.txt"))

    # save Item2Vec model too
    i2v_path = os.path.join(cfg.out_dir, "item2vec.model")
    i2v_model.save(i2v_path)
    print(f"\nsaved Item2Vec model to {i2v_path}")

    # ---------------- optional submission ----------------
    if submit:
        print("\nbuilding submission ...")
        sub_hist = trans[trans["week"] >= max_week - cfg.hist_weeks + 1]
        users = sub_hist[sub_hist["week"] >= max_week - cfg.active_weeks + 1][
            "customer_id"].unique()
        cand = gen_candidates(sub_hist, articles, customers, users, i2v_model, cfg)
        cand = add_features(cand, sub_hist, customers, articles, i2v_model, cfg)
        for c in cats:
            if c in cand.columns:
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
    ap.add_argument("--n_train_weeks", type=int, default=8)
    ap.add_argument("--neg_sample_rate", type=float, default=0.25)
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args()

    cfg = Config(data_dir=args.data_dir, out_dir=args.out_dir,
                 n_train_weeks=args.n_train_weeks,
                 neg_sample_rate=args.neg_sample_rate)
    main(cfg, submit=args.submit)
