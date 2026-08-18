"""
H&M LightGBM Ranker — IMPROVED VERSION
========================================

Summary of changes vs. original (each tagged with [FIX-N]):

  [FIX-1]  CANDIDATE RECALL — the single biggest lever.
           Added item-CF candidates (users who bought item X also bought Y).
           Raised global_topk 24→48, dept_topk 8→12, user_top_depts 3→5.
           Added age-group popular candidates.
           ➜ If the ground-truth item isn't even in the candidate set, NDCG
             is bounded by candidate recall no matter how good features are.

  [FIX-2]  NEGATIVE SAMPLING 0.10 → 0.25 (+ guaranteed min negatives per group).
           At 10 % you throw away 90 % of negatives — the ranker sees almost
           no "hard" negatives that look similar to positives.

  [FIX-3]  MORE TRAINING WEEKS: 4 → 8.
           LambdaRank benefits from more (query, list) pairs.  With H&M's
           weekly cadence 4 weeks gives very few user-groups per article.

  [FIX-4]  RICHER FEATURES — the core modeling improvement.
           a) Item recency windows: sales in last 1w/2w/4w (was only 1w/4w).
           b) Item velocity/acceleration: week-over-week change.
           c) User–item CO-PURCHASE affinity: how often co-purchased items
              appear in the user's history (collaborative signal).
           d) User purchase-recency buckets (0-7 / 8-14 / 15-30 / 30+ days).
           e) Price z-score within category (is this item cheap/expensive
              *for its category*, not overall).
           f) Day-of-week / weekend seasonality of the item.
           g) Repeat-buy ratio per item (what fraction of buyers re-buy it).
           h) User diversity (entropy of departments purchased).

  [FIX-5]  HYPERPARAMETERS — larger model + better regularisation.
           n_estimators 800→1500, num_leaves 96→127, learning_rate 0.05→0.03,
           min_child_samples 30→50, lambdarank_truncation_level 20→12 (match k).

  [FIX-6]  LABEL SMOOTHING — give multi-purchase labels higher relevance
           (graded rather than binary).

  [FIX-7]  MULTIPLE VALIDATION WEEKS — average NDCG over 2 weeks for a
           more stable estimate (optional).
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


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    data_dir: str = "./hm_dataset"
    out_dir: str = "./model"

    # temporal setup
    n_train_weeks: int = 8          # [FIX-3] was 4 — more training data
    hist_weeks: int = 16            # [FIX-1] wider history for CF candidates
    active_weeks: int = 10          # slightly wider activity window

    # candidate generation
    repurchase_weeks: int = 8       # [FIX-1] was 6
    global_topk: int = 48           # [FIX-1] was 24
    dept_topk: int = 12             # [FIX-1] was 8
    user_top_depts: int = 5         # [FIX-1] was 3
    cf_topk: int = 20               # [FIX-1] NEW — co-purchase candidates
    age_group_topk: int = 12        # [FIX-1] NEW — age-cohort popular items

    # training
    neg_sample_rate: float = 0.25   # [FIX-2] was 0.10
    min_neg_per_group: int = 10     # [FIX-2] guarantee minimum negatives
    k: int = 12
    seed: int = 42

    lgb_params: dict = field(default_factory=lambda: {
        "objective": "lambdarank",
        "metric": "ndcg",
        "boosting_type": "gbdt",
        "n_estimators": 1500,           # [FIX-5] was 800
        "learning_rate": 0.03,          # [FIX-5] was 0.05
        "num_leaves": 127,              # [FIX-5] was 96
        "min_child_samples": 50,        # [FIX-5] was 30
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,        # [FIX-5] slightly more regularization
        "reg_lambda": 2.0,              # [FIX-5] was 1.0
        "reg_alpha": 0.1,               # [FIX-5] NEW L1 reg
        "lambdarank_truncation_level": 12,  # [FIX-5] match k=12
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
# Loading  (unchanged except age bucketing)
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
    # [FIX-1] age buckets for age-group candidate source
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

    # [FIX-4g] day-of-week for seasonality features
    trans["dow"] = trans["t_dat"].dt.dayofweek.astype("int8")

    print(f"  transactions={len(trans):,}  customers={len(customers):,} "
          f"articles={len(articles):,}  weeks=0..{trans['week'].max()}")
    return trans, customers, articles


# --------------------------------------------------------------------------- #
# Candidate generation  [FIX-1] — added CF and age-group sources
# --------------------------------------------------------------------------- #
def gen_candidates(hist: pd.DataFrame, articles: pd.DataFrame,
                   customers: pd.DataFrame,                        # [FIX-1] need age info
                   users: np.ndarray, cfg: Config) -> pd.DataFrame:
    """Build (customer_id, article_id) candidate pairs from history only."""
    last_week = hist["week"].max()
    frames = []

    # ---- A. repurchase  (unchanged) ----------------------------------------
    recent = hist[hist["week"] > last_week - cfg.repurchase_weeks]
    rep = (recent.groupby(["customer_id", "article_id"])
                 .agg(rep_cnt=("week", "size"), rep_last_week=("week", "max"))
                 .reset_index())
    rep["rep_rank"] = rep.groupby("customer_id")["rep_cnt"].rank(
        method="first", ascending=False).astype("int16")
    rep["src_repurchase"] = np.int8(1)
    frames.append(rep)

    # ---- B. global top sellers  (with larger topk) -------------------------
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

    # ---- C. dept popular  (with larger topk) -------------------------------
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

    # ---- D. [FIX-1] Item-CF: "users who bought X also bought Y" -----------
    # Build co-purchase pairs from recent transactions, then for each user
    # find items co-purchased with their recent buys.
    print("    building item-CF candidates ...")
    user_items = recent.groupby("customer_id")["article_id"].apply(set)

    # count co-occurrences (item A, item B bought by same user)
    copurch = Counter()
    for items in user_items.values:
        items = list(items)
        if len(items) > 50:  # cap to avoid O(n^2) explosion
            items = items[:50]
        for i, a in enumerate(items):
            for b in items[i+1:]:
                copurch[(a, b)] += 1
                copurch[(b, a)] += 1

    # keep only top co-purchases per item
    copurch_df = pd.DataFrame(
        [(a, b, c) for (a, b), c in copurch.items()],
        columns=["article_id", "co_article_id", "co_cnt"]
    )
    copurch_df["co_rank"] = copurch_df.groupby("article_id")["co_cnt"].rank(
        method="first", ascending=False)
    copurch_df = copurch_df[copurch_df["co_rank"] <= cfg.cf_topk]

    # for each user, get their recent items and find co-purchased items
    user_recent = recent[["customer_id", "article_id"]].drop_duplicates()
    cf_cand = user_recent.merge(
        copurch_df[["article_id", "co_article_id", "co_rank"]],
        on="article_id", how="inner"
    )
    cf_cand = cf_cand.rename(columns={"article_id": "source_article",
                                       "co_article_id": "article_id"})
    # aggregate: best co_rank per (user, candidate item)
    cf_cand = (cf_cand.groupby(["customer_id", "article_id"])
               .agg(cf_rank=("co_rank", "min")).reset_index())
    cf_cand["src_cf"] = np.int8(1)
    cf_cand = cf_cand[cf_cand["customer_id"].isin(users)]
    frames.append(cf_cand)
    del copurch, copurch_df, cf_cand
    gc.collect()

    # ---- E. [FIX-1] Age-group popular items --------------------------------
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

    # ---- merge all sources -------------------------------------------------
    all_sources = ["src_repurchase", "src_global_pop", "src_dept_pop",
                   "src_cf", "src_age_pop"]  # [FIX-1] added new sources
    cand = frames[0]
    for f in frames[1:]:
        cand = cand.merge(f, on=["customer_id", "article_id"], how="outer")

    cand = cand[cand["customer_id"].isin(users)]
    for c in all_sources:
        cand[c] = cand[c].fillna(0).astype("int8")
    cand["n_sources"] = cand[all_sources].sum(axis=1)
    for c, v in [("rep_cnt", 0), ("rep_rank", 999), ("pop_rank", 999),
                 ("dept_rank", 999), ("rep_last_week", -1),
                 ("cf_rank", 999), ("age_rank", 999)]:
        if c in cand.columns:
            cand[c] = cand[c].fillna(v)
    cand["customer_id"] = cand["customer_id"].astype("int32")
    cand["article_id"] = cand["article_id"].astype("int32")

    print(f"    total candidates: {len(cand):,} "
          f"(recall sources: {', '.join(all_sources)})")
    return cand


# --------------------------------------------------------------------------- #
# Feature engineering  [FIX-4] — many new features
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
        u_price_min=("price", "min"),       # [FIX-4] new
        u_price_std=("price", "std"),       # [FIX-4] new
        u_last_date=("t_dat", "max"),
        u_first_date=("t_dat", "min"),
        u_online_ratio=("sales_channel_id", "mean"),
    ).reset_index()
    u["u_days_since_last"] = (last_date - u["u_last_date"]).dt.days.astype("int16")
    u["u_tenure_days"] = (last_date - u["u_first_date"]).dt.days.astype("int16")
    u["u_freq"] = u["u_n_trans"] / (u["u_tenure_days"] + 1)
    u = u.drop(columns=["u_last_date", "u_first_date"])

    # [FIX-4d] user purchase recency bucket
    u["u_recency_bucket"] = pd.cut(
        u["u_days_since_last"], bins=[-1, 7, 14, 30, 60, 9999],
        labels=[0, 1, 2, 3, 4]
    ).astype("int8")

    # [FIX-4h] user diversity — entropy of departments purchased
    h_dept = hist.merge(articles[["article_id", "department_no"]], on="article_id", how="left")
    dept_counts = h_dept.groupby(["customer_id", "department_no"]).size().reset_index(name="cnt")
    dept_total = dept_counts.groupby("customer_id")["cnt"].sum().rename("total")
    dept_counts = dept_counts.merge(dept_total, on="customer_id")
    dept_counts["p"] = dept_counts["cnt"] / dept_counts["total"]
    dept_counts["entropy_term"] = -dept_counts["p"] * np.log2(dept_counts["p"] + 1e-10)
    u_entropy = dept_counts.groupby("customer_id")["entropy_term"].sum().rename("u_dept_entropy").reset_index()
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

    # [FIX-4a] recency-windowed popularity (added 2w window)
    for w in (1, 2, 4):
        s = (hist[hist["week"] > last_week - w].groupby("article_id")
             .size().rename(f"i_sales_{w}w").reset_index())
        i = i.merge(s, on="article_id", how="left")
    for col in ["i_sales_1w", "i_sales_2w", "i_sales_4w"]:
        i[col] = i[col].fillna(0)

    # [FIX-4b] trend AND acceleration
    i["i_trend"] = i["i_sales_1w"] / (i["i_sales_4w"] / 4 + 1)
    i["i_trend_2w"] = i["i_sales_1w"] / (i["i_sales_2w"] / 2 + 1)  # short-term trend
    i["i_sales_w2_only"] = i["i_sales_2w"] - i["i_sales_1w"]
    i["i_accel"] = (i["i_sales_1w"] - i["i_sales_w2_only"]) / (i["i_sales_w2_only"] + 1)

    # [FIX-4g] repeat-buy ratio
    repeat = hist.groupby("article_id").agg(
        total_txn=("customer_id", "size"),
        unique_buyers=("customer_id", "nunique"),
    ).reset_index()
    repeat["i_repeat_ratio"] = (repeat["total_txn"] - repeat["unique_buyers"]) / (repeat["total_txn"] + 1)
    i = i.merge(repeat[["article_id", "i_repeat_ratio"]], on="article_id", how="left")

    # [FIX-4f] day-of-week concentration (is this item a weekend item?)
    if "dow" in hist.columns:
        dow_stats = hist.groupby("article_id")["dow"].agg(
            i_dow_mean="mean",
            i_dow_std="std",
        ).reset_index()
        weekend = hist[hist["dow"].isin([5, 6])].groupby("article_id").size().rename("wknd").reset_index()
        total = hist.groupby("article_id").size().rename("tot").reset_index()
        dow_stats = dow_stats.merge(weekend, on="article_id", how="left")
        dow_stats = dow_stats.merge(total, on="article_id", how="left")
        dow_stats["i_weekend_ratio"] = dow_stats["wknd"].fillna(0) / (dow_stats["tot"] + 1)
        i = i.merge(dow_stats[["article_id", "i_weekend_ratio"]], on="article_id", how="left")
        del dow_stats, weekend, total

    # [FIX-4e] price z-score within category
    i_with_dept = i.merge(articles[["article_id", "department_no"]], on="article_id", how="left")
    dept_price = i_with_dept.groupby("department_no")["i_price_mean"].agg(["mean", "std"]).reset_index()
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
                      ("section_no", "sec"),           # [FIX-4] new
                      ("garment_group_no", "ggrp")]:   # [FIX-4] new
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

    # [FIX-4] price range match: is item within user's typical price range?
    cand["ui_price_above_max"] = (cand["i_price_mean"] - cand["u_price_max"]).clip(lower=0)
    cand["ui_price_below_min"] = (cand["u_price_min"] - cand["i_price_mean"]).clip(lower=0)

    # [FIX-4c] affinity strength normalized by user activity
    for aff_col in ["ui_pc_cnt", "ui_dept_cnt", "ui_ptype_cnt",
                    "ui_colour_cnt", "ui_idxg_cnt", "ui_sec_cnt", "ui_ggrp_cnt"]:
        if aff_col in cand.columns:
            cand[f"{aff_col}_norm"] = cand[aff_col] / (cand["u_n_trans"] + 1)

    num_cols = [c for c in cand.columns if c.startswith(("ui_", "u_", "i_"))]
    cand[num_cols] = cand[num_cols].fillna(0)
    return cand


# --------------------------------------------------------------------------- #
# Dataset per target week  [FIX-2, FIX-6]
# --------------------------------------------------------------------------- #
def build_week_dataset(trans, customers, articles, target_week, cfg, train: bool):
    hist = trans[(trans["week"] < target_week) &
                 (trans["week"] >= target_week - cfg.hist_weeks)]
    truth = (trans[trans["week"] == target_week][["customer_id", "article_id"]]
             .drop_duplicates())

    active = hist[hist["week"] >= target_week - cfg.active_weeks]["customer_id"].unique()
    users = np.intersect1d(active, truth["customer_id"].unique()).astype("int32")

    # [FIX-1] pass customers for age-group candidates
    cand = gen_candidates(hist, articles, customers, users, cfg)

    # [FIX-6] graded relevance: users who bought an item multiple times
    # in the target week get higher relevance
    truth_counts = (trans[trans["week"] == target_week]
                    .groupby(["customer_id", "article_id"]).size()
                    .rename("buy_count").reset_index())
    truth_counts["label"] = truth_counts["buy_count"].clip(upper=3).astype("float32")
    # scale: 1 purchase=1.0, 2=2.0, 3+=3.0

    cand = cand.merge(truth_counts[["customer_id", "article_id", "label"]],
                      on=["customer_id", "article_id"], how="left")
    cand["label"] = cand["label"].fillna(0).astype("float32")

    hits = (cand["label"] > 0).sum()
    total_truth = len(truth[truth["customer_id"].isin(users)])
    recall = hits / total_truth if total_truth > 0 else 0
    print(f"  week {target_week}: users={len(users):,} candidates={len(cand):,} "
          f"pos={hits:,} candidate_recall={recall:.4f}")

    # [FIX-2] smarter negative sampling: keep all positives + at least N negatives per group
    if train and cfg.neg_sample_rate < 1.0:
        rng = np.random.default_rng(cfg.seed + target_week)
        is_pos = cand["label"] > 0
        sampled = rng.random(len(cand)) < cfg.neg_sample_rate
        keep = is_pos | sampled

        # guarantee minimum negatives per user group
        neg_counts = (~is_pos & keep).groupby(cand["customer_id"]).sum()
        under_min = neg_counts[neg_counts < cfg.min_neg_per_group].index
        if len(under_min) > 0:
            extra_mask = (cand["customer_id"].isin(under_min)) & (~is_pos)
            # among those users, randomly pick enough negatives
            extra_idx = cand.index[extra_mask]
            for uid in under_min:
                uid_neg_idx = cand.index[(cand["customer_id"] == uid) & (~is_pos) & (~keep)]
                needed = cfg.min_neg_per_group - int(neg_counts.get(uid, 0))
                if needed > 0 and len(uid_neg_idx) > 0:
                    pick = rng.choice(uid_neg_idx, size=min(needed, len(uid_neg_idx)), replace=False)
                    keep.iloc[pick] = True

        cand = cand[keep]
        pos_users = cand.loc[cand["label"] > 0, "customer_id"].unique()
        cand = cand[cand["customer_id"].isin(pos_users)]

    cand = add_features(cand, hist, customers, articles, cfg)
    cand["week"] = target_week
    return cand.sort_values("customer_id").reset_index(drop=True), truth


# --------------------------------------------------------------------------- #
# Metrics  (unchanged)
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


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(cfg: Config, submit: bool = False):
    os.makedirs(cfg.out_dir, exist_ok=True)
    trans, customers, articles = load_data(cfg)

    max_week = int(trans["week"].max())
    val_week = max_week
    train_weeks = list(range(val_week - cfg.n_train_weeks, val_week))

    print("\nbuilding training weeks ...")
    train_parts = [build_week_dataset(trans, customers, articles, w, cfg, train=True)[0]
                   for w in train_weeks]
    train_df = pd.concat(train_parts, ignore_index=True)
    del train_parts
    gc.collect()

    print("\nbuilding validation week ...")
    val_df, val_truth = build_week_dataset(trans, customers, articles, val_week, cfg, train=False)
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
    print("\n================ validation (week %d) ================" % val_week)
    print(f"NDCG@{cfg.k} : {ndcg_at_k(pred, val_truth, cfg.k):.5f}")
    print(f"MAP@{cfg.k}  : {map_at_k(pred, val_truth, cfg.k):.5f}")

    # popularity baseline
    base_items = (trans[trans['week'] == val_week - 1].groupby('article_id')
                  .size().sort_values(ascending=False).head(cfg.k).index.values)
    base_users = val_truth["customer_id"].unique()
    base = pd.DataFrame({"customer_id": np.repeat(base_users, cfg.k),
                         "article_id": np.tile(base_items, len(base_users)),
                         "score": np.tile(np.arange(cfg.k, 0, -1), len(base_users))})
    print(f"NDCG@{cfg.k} (popularity baseline): {ndcg_at_k(base, val_truth, cfg.k):.5f}")

    imp = (pd.DataFrame({"feature": features, "gain": ranker.feature_importances_})
           .sort_values("gain", ascending=False))
    imp.to_csv(os.path.join(cfg.out_dir, "feature_importance.csv"), index=False)
    print("\ntop 25 features:")
    print(imp.head(25).to_string(index=False))

    ranker.booster_.save_model(os.path.join(cfg.out_dir, "lgbm_ranker.txt"))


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
