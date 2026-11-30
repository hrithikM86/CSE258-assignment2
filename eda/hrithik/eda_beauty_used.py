#!/usr/bin/env python3
"""
Exploratory data analysis for Amazon Beauty 2014 5-core (+ product metadata).

Usage
-----
    python eda_beauty.py --reviews reviews_Beauty_5.json.gz \
                         --meta    meta_Beauty.json.gz \
                         --out     eda_out

Inputs (https://cseweb.ucsd.edu/~jmcauley/datasets/amazon/links.html)
    reviews_Beauty_5.json.gz : one JSON object per line
        (reviewerID, asin, overall, unixReviewTime, reviewText, summary, helpful)
    meta_Beauty.json.gz      : one Python-dict / JSON object per line
        (asin, title, description, brand, price, ...)

Outputs (in --out)
    figures/E1_activity.{pdf,png}        history length + item frequency
    figures/E2_ratings_time.{pdf,png}    star distribution, monthly activity, mean rating by year
    figures/E3_text_ties.{pdf,png}       catalog-text coverage/length + split-boundary ties
    figures/E4_rating_dynamics.{pdf,png} rating transitions, rating vs popularity, rating vs activity
    figures/E5_popularity_sequence.{pdf,png} concentration, top-K target coverage, inter-review gaps
    eda_summary.json                     every number used in the report
    eda_body.tex                         drop-in body text/figures for the report's EDA section
    eda_checks.txt                       comparison with the counts printed in the report (Table 1)

Everything is deterministic (no sampling, no random numbers).
The split logic mirrors the report: per-user stable sort by timestamp (ties keep
raw-file order); last event = test, second-to-last = validation, rest = training.
"""
# %% imports
import argparse, ast, gzip, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY, BLUE, RED, GRAY = "#1F3A5F", "#2E6DA4", "#C0392B", "#7F8C8D"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 130,
    "savefig.bbox": "tight",
})
MAX_LEN = 50  # maximum history length used by the sequential models (report, Sec. 5)


# %% loading
def _lines(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield line


def load_reviews(path):
    rows = []
    for l in _lines(path):
        d = json.loads(l)
        h = d.get("helpful") or [0, 0]
        rows.append((d["reviewerID"], d["asin"], float(d["overall"]),
                     int(d["unixReviewTime"]),
                     len((d.get("reviewText") or "").split()),
                     int(h[0]), int(h[1])))
    df = pd.DataFrame(rows, columns=["user", "item", "rating", "ts",
                                     "review_words", "helpful_yes", "helpful_total"])
    df["order"] = np.arange(len(df))          # raw-file order, used for stable ties
    return df


def load_meta(path, keep):
    """Return DataFrame(asin, title_words, desc_words, has_text) for asins in `keep`."""
    out = {}
    for l in _lines(path):
        try:
            d = json.loads(l)
        except json.JSONDecodeError:
            d = ast.literal_eval(l)           # 2014 metadata is a Python literal
        a = d.get("asin")
        if a in keep and a not in out:
            t = (d.get("title") or "").strip()
            s = (d.get("description") or "").strip()
            out[a] = (len(t.split()) if t else 0, len(s.split()) if s else 0)
    m = pd.DataFrame([(a, *v) for a, v in out.items()],
                     columns=["item", "title_words", "desc_words"])
    full = pd.DataFrame({"item": sorted(keep)}).merge(m, on="item", how="left").fillna(0)
    full["has_text"] = (full.title_words > 0) | (full.desc_words > 0)
    full["in_meta"] = full.item.isin(out.keys())
    return full


# %% split (mirrors report Sec. 3.2)
def make_split(df):
    df = df.sort_values(["user", "ts", "order"], kind="stable").reset_index(drop=True)
    g = df.groupby("user", sort=False)
    df["n"] = g["item"].transform("size")
    df["pos"] = g.cumcount()
    df["from_end"] = df["n"] - 1 - df["pos"]
    df["split"] = np.where(df.from_end == 0, "test",
                  np.where(df.from_end == 1, "val", "train"))
    df["prev_ts"] = g["ts"].shift(1)
    df["gap_days"] = (df["ts"] - df["prev_ts"]) / 86400.0
    df["prev_rating"] = g["rating"].shift(1)
    df["prev_item"] = g["item"].shift(1)
    return df


# %% analysis
def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def analyse(df, meta):
    S = {}
    tr = df[df.split == "train"]
    va = df[df.split == "val"]
    te = df[df.split == "test"]

    # --- scale ---
    n_users, n_items, n_rev = df.user.nunique(), df.item.nunique(), len(df)
    S["users"], S["items"], S["reviews"] = n_users, n_items, n_rev
    S["train_events"], S["val_events"], S["test_events"] = len(tr), len(va), len(te)
    S["density"] = n_rev / (n_users * n_items)
    S["sparsity"] = 1 - S["density"]

    # --- time ---
    dt = pd.to_datetime(df.ts, unit="s", utc=True)
    S["date_min"], S["date_max"] = str(dt.min().date()), str(dt.max().date())
    S["span_years"] = float((dt.max() - dt.min()).days / 365.25)
    S["n_distinct_dates"] = int(dt.dt.date.nunique())
    S["reviews_by_year"] = {int(k): int(v) for k, v in dt.dt.year.value_counts().sort_index().items()}
    S["reviews_by_month_of_year"] = {int(k): int(v) for k, v in dt.dt.month.value_counts().sort_index().items()}
    S["reviews_by_weekday"] = {int(k): int(v) for k, v in dt.dt.weekday.value_counts().sort_index().items()}
    first = df.groupby("user").ts.min(); last = df.groupby("user").ts.max()
    S["user_active_span_days_median"] = float(((last - first) / 86400).median())
    ifirst = df.groupby("item").ts.min()
    S["items_first_review_year"] = {int(k): int(v) for k, v in
                                    pd.to_datetime(ifirst, unit="s").dt.year.value_counts().sort_index().items()}

    # --- ratings ---
    vc = df.rating.value_counts().sort_index()
    S["star_counts"] = {str(int(k)): int(v) for k, v in vc.items()}
    S["star_share"] = {str(int(k)): float(v / n_rev) for k, v in vc.items()}
    S["rating_mean"], S["rating_std"] = float(df.rating.mean()), float(df.rating.std())
    S["rating_mean_by_year"] = {int(k): float(v) for k, v in
                                df.groupby(dt.dt.year).rating.mean().items()}
    ur = df.groupby("user").rating.agg(["mean", "std", "size"])
    S["user_mean_rating_q"] = {q: float(ur["mean"].quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
    S["user_all_five_star_share"] = float((df.groupby("user").rating.min() == 5).mean())
    S["user_within_user_std_median"] = float(ur["std"].median())
    ir = df.groupby("item").rating.agg(["mean", "size"])
    S["item_mean_rating_q"] = {q: float(ir["mean"].quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}

    # --- user / item activity ---
    hl = df.groupby("user").size()
    S["history_len"] = {"min": int(hl.min()), "mean": float(hl.mean()),
                        "median": float(hl.median()), "p90": float(hl.quantile(.9)),
                        "p99": float(hl.quantile(.99)), "max": int(hl.max())}
    S["frac_hist_gt_maxlen"] = float((hl > MAX_LEN).mean())          # full history longer than 50
    S["frac_train_hist_gt_maxlen"] = float((tr.groupby("user").size() > MAX_LEN).mean())
    S["frac_events_lost_to_truncation"] = float(np.maximum(hl - MAX_LEN, 0).sum() / hl.sum())
    S["frac_users_with_exactly_5"] = float((hl == 5).mean())
    itf = tr.groupby("item").size().reindex(sorted(df.item.unique()), fill_value=0)   # train frequency
    ifull = df.groupby("item").size()
    S["item_freq_all"] = {"min": int(ifull.min()), "median": float(ifull.median()),
                          "mean": float(ifull.mean()), "p90": float(ifull.quantile(.9)),
                          "p99": float(ifull.quantile(.99)), "max": int(ifull.max())}
    S["item_train_freq"] = {"zero_items": int((itf == 0).sum()), "median": float(itf.median()),
                            "p90": float(itf.quantile(.9)), "max": int(itf.max())}
    s = np.sort(ifull.values)[::-1]
    cs = np.cumsum(s) / s.sum()
    S["share_top1pct_items"] = float(cs[max(int(0.01 * len(s)) - 1, 0)])
    S["share_top10pct_items"] = float(cs[max(int(0.10 * len(s)) - 1, 0)])
    S["share_top20pct_items"] = float(cs[max(int(0.20 * len(s)) - 1, 0)])
    S["gini_items"], S["gini_users"] = gini(ifull.values), gini(hl.values)

    # --- split diagnostics ---
    last3 = df[df.from_end <= 2][["user", "from_end", "ts"]].pivot(index="user", columns="from_end", values="ts")
    tie_vt = last3[0] == last3[1]          # test ts == val ts
    tie_tv = last3[1] == last3[2]          # val ts == last train ts
    either = tie_vt | tie_tv
    S["ties"] = {"train_val": int(tie_tv.sum()), "val_test": int(tie_vt.sum()),
                 "both": int((tie_vt & tie_tv).sum()), "either": int(either.sum()),
                 "none": int((~either).sum())}
    seen = set(tr.item)
    S["val_unseen_targets"] = int((~va.item.isin(seen)).sum())
    S["test_unseen_targets"] = int((~te.item.isin(seen | set(va.item))).sum())      # test sees val feedback too
    S["test_unseen_in_train_only"] = int((~te.item.isin(seen)).sum())
    S["val_user_mean_overlap_note"] = "unseen = item with zero training interactions"

    # --- catalog text ---
    S["items_with_text"] = int(meta.has_text.sum())
    S["items_without_text"] = int((~meta.has_text).sum())
    S["items_missing_from_meta"] = int((~meta.in_meta).sum())
    S["items_with_title"] = int((meta.title_words > 0).sum())
    S["items_with_desc"] = int((meta.desc_words > 0).sum())
    for col in ("title_words", "desc_words"):
        x = meta.loc[meta[col] > 0, col]
        S[col] = {"median": float(x.median()), "p90": float(x.quantile(.9)), "max": int(x.max())} if len(x) else {}
    S["frac_desc_gt_128_words"] = float((meta.desc_words > 128).mean())   # approx MiniLM 256 word-piece limit
    S["frac_review_text_words_median"] = float(df.review_words.median())
    S["review_words"] = {"median": float(df.review_words.median()), "p90": float(df.review_words.quantile(.9))}
    # text coverage of interactions (what share of events involve an item with text)
    txt = meta.set_index("item").has_text
    S["frac_events_with_text_item"] = float(df.item.map(txt).mean())

    # --- rating dynamics ---
    d2 = df.dropna(subset=["prev_rating"])
    T = pd.crosstab(d2.prev_rating, d2.rating, normalize="index")
    S["rating_transition"] = {str(int(i)): {str(int(j)): float(T.loc[i, j]) for j in T.columns} for i in T.index}
    S["corr_prev_next_rating"] = float(np.corrcoef(d2.prev_rating, d2.rating)[0, 1])
    S["p_next5_given_prev5"] = float(T.loc[5.0, 5.0]) if 5.0 in T.index and 5.0 in T.columns else None
    S["p_next5_given_prev_le2"] = float((d2[d2.prev_rating <= 2].rating == 5).mean()) if (d2.prev_rating <= 2).any() else None
    pop_bins = pd.qcut(ifull.rank(method="first"), 10, labels=False)
    S["mean_rating_by_item_pop_decile"] = {int(k): float(v) for k, v in ir["mean"].groupby(pop_bins).mean().items()}
    helpful = df[df.helpful_total >= 5]
    S["helpful_share_gt0"] = float((df.helpful_total > 0).mean())
    S["review_words_vs_rating"] = {str(int(k)): float(v) for k, v in df.groupby("rating").review_words.median().items()}

    # --- temporal / sequential structure ---
    g = d2.gap_days
    S["gap_days"] = {"median": float(g.median()), "p90": float(g.quantile(.9)),
                     "frac_zero": float((g == 0).mean()), "frac_le_1": float((g <= 1).mean()),
                     "frac_ge_30": float((g >= 30).mean())}
    # concentration of *targets* on popular items (train frequency)
    rank = itf.rank(ascending=False, method="first")
    for K in (10, 100, 1000):
        top = set(rank[rank <= K].index)
        S[f"test_target_in_top{K}_pop"] = float(te.item.isin(top).mean())
        S[f"val_target_in_top{K}_pop"] = float(va.item.isin(top).mean())
    # does the last item "predict" the next one? (item->item transitions seen in training)
    tp = tr.dropna(subset=["prev_item"])
    pairs = set(zip(tp.prev_item, tp.item))
    last_train = tr.groupby("user").item.last()
    tv_prev = va.set_index("user").item
    S["val_transition_seen_in_train"] = float(np.mean([(last_train.get(u), t) in pairs for u, t in tv_prev.items()]))
    S["val_target_already_in_user_history"] = float(np.mean(
        [t in h for t, h in zip(va.item, tr.groupby("user").item.apply(set).reindex(va.user).values)]))
    return S, dict(hl=hl, ifull=ifull, itf=itf, ur=ur, ir=ir, dt=dt, T=T, last3=last3,
                   tie=(tie_tv, tie_vt, either), d2=d2, te=te, rank=rank, pop_bins=pop_bins)


# %% plotting
def _save(fig, outdir, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, "figures", f"{name}.{ext}"))
    plt.close(fig)


def _q_lines(ax, x, color=NAVY):
    for q, ls, yf in ((.5, "-", .97), (.9, "--", .80)):
        v = np.quantile(x, q)
        ax.axvline(v, color=color, ls=ls, lw=1)
        ax.text(v, ax.get_ylim()[1] ** yf if ax.get_yscale() == "log" else ax.get_ylim()[1] * yf,
                f" p{int(q*100)}={v:g}", color=color, fontsize=7, va="top")


def plot_all(S, A, meta, out):
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    hl, ifull, itf, dt = A["hl"], A["ifull"], A["itf"], A["dt"]

    # E1: activity
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    cap = int(hl.quantile(.995))
    ax[0].hist(np.clip(hl, 0, cap), bins=np.arange(5, cap + 2) - .5, color=BLUE)
    ax[0].axvline(MAX_LEN, color=RED, lw=1.2)
    ax[0].set_yscale("log"); ax[0].set_xlabel(f"reviews per user (clipped at p99.5={cap})"); ax[0].set_ylabel("users")
    ax[0].set_title("(a) User history length")
    _q_lines(ax[0], hl)
    ax[0].text(MAX_LEN, ax[0].get_ylim()[1] * .3, f" length-{MAX_LEN} cap\n {S['frac_hist_gt_maxlen']:.1%} of users above",
               color=RED, fontsize=7)
    f = ifull.values
    bins = np.unique(np.logspace(np.log10(5), np.log10(f.max() + 1), 40))
    ax[1].hist(f, bins=bins, color=NAVY)
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlabel("reviews per item (log bins)"); ax[1].set_ylabel("items")
    ax[1].set_title("(b) Item frequency (all events)")
    _q_lines(ax[1], f)
    fig.tight_layout(); _save(fig, out, "E1_activity")

    # E2: ratings & time
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
    st = pd.Series(S["star_share"]); st.index = st.index.astype(int)
    ax[0].bar(st.index, st.values, color=BLUE)
    for k, v in st.items():
        ax[0].text(k, v, f"{v:.1%}", ha="center", va="bottom", fontsize=7)
    ax[0].set_xticks([1,2,3,4,5]); ax[0].set_xlabel("star rating"); ax[0].set_ylabel("share of reviews"); ax[0].set_title("(a) Star distribution")
    mon = dt.dt.tz_localize(None).dt.to_period("M").value_counts().sort_index()
    ax[1].plot(mon.index.to_timestamp(), mon.values, color=NAVY, lw=1)
    ax[1].set_title("(b) Reviews per month"); ax[1].set_ylabel("reviews")
    import matplotlib.dates as mdates
    ax[1].xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=5)); ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ym = pd.Series(S["rating_mean_by_year"]); yc = pd.Series(S["reviews_by_year"])
    ax[2].plot(ym.index, ym.values, marker="o", color=RED, lw=1); ax[2].xaxis.get_major_locator().set_params(integer=True)
    ax[2].set_title("(c) Mean rating by year"); ax[2].set_ylabel("mean stars")
    ax2 = ax[2].twinx(); ax2.bar(yc.index, yc.values, color=GRAY, alpha=.25); ax2.grid(False)
    ax2.set_ylabel("reviews", color=GRAY); ax2.spines["right"].set_visible(True)
    fig.tight_layout(); _save(fig, out, "E2_ratings_time")

    # E3: text & ties
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
    cov = pd.Series({"title": S["items_with_title"], "description": S["items_with_desc"],
                     "title or desc.": S["items_with_text"], "neither": S["items_without_text"]})
    ax[0].bar(range(4), cov.values, color=[BLUE, BLUE, NAVY, RED])
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels(cov.index, rotation=25, fontsize=7)
    for i, v in enumerate(cov.values):
        ax[0].text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=7)
    ax[0].set_ylabel("products"); ax[0].set_title("(a) Catalog text coverage")
    d = meta.desc_words[meta.desc_words > 0]
    ax[1].hist(np.clip(d, 0, 600), bins=40, color=BLUE)
    ax[1].axvline(128, color=RED, lw=1, ls="--")
    ax[1].text(0.97, 0.97, "dashed: 128-word reference\n(token truncation not measured)", transform=ax[1].transAxes, fontsize=6.5, color=RED, va="top", ha="right")
    ax[1].set_xlabel("description words (clipped at 600)"); ax[1].set_ylabel("products")
    ax[1].set_title("(b) Description length")
    t = S["ties"]
    lab = ["train|val", "val|test", "both", "either", "none"]
    val = [t["train_val"], t["val_test"], t["both"], t["either"], t["none"]]
    ax[2].bar(lab, val, color=[BLUE, BLUE, NAVY, RED, GRAY])
    for i, v in enumerate(val):
        ax[2].text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=7)
    ax[2].set_ylabel("users"); ax[2].tick_params(axis="x", rotation=25, labelsize=7)
    ax[2].set_title("(c) Timestamp ties at split boundaries")
    fig.tight_layout(); _save(fig, out, "E3_text_ties")

    # E4: rating dynamics
    fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.6))
    T = A["T"]
    im = ax[0].imshow(T.values, cmap="Blues", vmin=0, vmax=T.values.max(), origin="lower")
    ax[0].set_xticks(range(len(T.columns))); ax[0].set_xticklabels([int(c) for c in T.columns])
    ax[0].set_yticks(range(len(T.index))); ax[0].set_yticklabels([int(c) for c in T.index])
    for i in range(T.shape[0]):
        for j in range(T.shape[1]):
            ax[0].text(j, i, f"{T.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                       color="white" if T.values[i, j] > .5 * T.values.max() else "black")
    ax[0].set_xlabel("next rating"); ax[0].set_ylabel("previous rating"); ax[0].grid(False)
    ax[0].set_title("(a) P(next | previous rating)")
    pd_ = pd.Series(S["mean_rating_by_item_pop_decile"])
    ax[1].plot(pd_.index + 1, pd_.values, marker="o", color=NAVY)
    ax[1].set_xlabel("item popularity decile (10 = most reviewed)"); ax[1].set_ylabel("mean of item mean ratings")
    ax[1].set_title("(b) Rating vs. item popularity")
    ur = A["ur"].copy()
    ub = pd.cut(ur["size"], [4, 5, 7, 10, 20, 50, 10 ** 5], labels=["5", "6-7", "8-10", "11-20", "21-50", ">50"])
    g = ur.groupby(ub, observed=True)["mean"].mean()
    ax[2].bar(range(len(g)), g.values, color=BLUE); ax[2].set_xticks(range(len(g))); ax[2].set_xticklabels(g.index)
    ax[2].set_ylim(max(1, g.min() - .4), min(5, g.max() + .2))
    ax[2].tick_params(axis="x", labelsize=7); ax[2].set_xlabel("user history length"); ax[2].set_ylabel("mean of user mean ratings")
    ax[2].set_title("(c) Rating vs. user activity")
    fig.tight_layout(); _save(fig, out, "E4_rating_dynamics")

    # E5: popularity & sequence
    fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.6))
    s = np.sort(ifull.values)[::-1]; x = np.arange(1, len(s) + 1) / len(s)
    ax[0].plot(x * 100, np.cumsum(s) / s.sum() * 100, color=NAVY)
    ax[0].plot([0, 100], [0, 100], color=GRAY, ls=":")
    ax[0].set_xlabel("% of items (popular first)"); ax[0].set_ylabel("% of reviews")
    ax[0].set_title(f"(a) Concentration (Gini {S['gini_items']:.2f})")
    Ks = np.unique(np.logspace(0, np.log10(len(A['itf'])), 60).astype(int))
    rk = A["rank"]; tgt_rank = rk.reindex(A["te"].item).values
    cov = [(tgt_rank <= k).mean() for k in Ks]
    ax[1].plot(Ks, cov, color=RED); ax[1].set_xscale("log")
    ax[1].set_xlabel("K most popular train items"); ax[1].set_ylabel("share of test targets")
    ax[1].set_title("(b) Test-target coverage by top-K")
    g = A["d2"].gap_days.clip(lower=1 / 24)
    ax[2].hist(np.log10(g), bins=40, color=BLUE)
    ax[2].set_xlabel("log10 days since previous review\n(same-day events pooled at -1.4)")
    ax[2].set_ylabel("review events"); ax[2].set_title("(c) Inter-review gaps")
    fig.tight_layout(); _save(fig, out, "E5_popularity_sequence")


# %% latex body
def pct(x, d=1):
    return f"{100 * x:.{d}f}\\%"


def write_tex(S, out):
    h = S["history_len"]
    L = []
    L.append(r"""% Auto-generated by eda_beauty.py -- replace the body of Section 4 with this file
% (keep \section{Exploratory Analysis}\label{sec:eda}). Requires: figures/E*.pdf
""")
    L.append(r"""\begin{table}[htbp]\centering\small
\caption{Measured dataset statistics (computed from the review and metadata files).}
\begin{tabular}{lr}\toprule\textbf{Statistic} & \textbf{Value}\\\midrule""")
    rows = [("Users / products / reviews", f"{S['users']:,} / {S['items']:,} / {S['reviews']:,}"),
            ("Matrix density", f"{100*S['density']:.4f}\\%"),
            ("Review dates (first -- last)", f"{S['date_min']} -- {S['date_max']}"),
            ("History length: median / mean / p99 / max", f"{h['median']:g} / {h['mean']:.1f} / {h['p99']:g} / {h['max']}"),
            (f"Users with full history longer than {MAX_LEN}", pct(S['frac_hist_gt_maxlen'])),
            ("Share of reviews on the top 10\\% of items", pct(S['share_top10pct_items'])),
            ("Mean rating / share of 5-star reviews", f"{S['rating_mean']:.2f} / {pct(S['star_share'].get('5', 0))}"),
            ("Products with usable title or description", f"{S['items_with_text']:,}"),
            ("Median gap between a user's reviews (days)", f"{S['gap_days']['median']:g}")]
    for a, b in rows:
        L.append(f"{a} & {b}\\\\")
    L.append(r"\bottomrule\end{tabular}\label{tab:eda}\end{table}" + "\n")

    def fig(name, cap, lab, w="\\linewidth"):
        return (f"\\begin{{figure}}[htbp]\\centering\\includegraphics[width={w}]{{figures/{name}.pdf}}\n"
                f"\\caption{{{cap}}}\\label{{{lab}}}\\end{{figure}}\n")

    L.append(f"""\\textbf{{Activity (Figure~\\ref{{fig:E1}}).}} Users have a median of {h['median']:g} reviews (mean {h['mean']:.1f}, p99 {h['p99']:g}, max {h['max']}); {pct(S['frac_users_with_exactly_5'])} of users sit exactly at the 5-core floor. {pct(S['frac_hist_gt_maxlen'])} of users have a full history longer than {MAX_LEN}, so the length-{MAX_LEN} window drops {pct(S['frac_events_lost_to_truncation'])} of all events. Item frequency: median {S['item_freq_all']['median']:g} reviews per item, maximum {S['item_freq_all']['max']}.\n""")
    L.append(fig("E1_activity", "User history length (log counts) and item review frequency. Solid/dashed lines mark the median and 90th percentile; the red line marks the model's maximum history length.", "fig:E1"))
    L.append(f"""\\textbf{{Ratings and time (Figure~\\ref{{fig:E2}}).}} Reviews span {S['date_min']} to {S['date_max']} ({S['span_years']:.1f} years). The mean rating is {S['rating_mean']:.2f} (sd {S['rating_std']:.2f}); {pct(S['star_share'].get('5', 0))} of reviews give five stars and {pct(S['star_share'].get('1', 0))} give one star, (see Figure~\\ref{{fig:E2}}a for the full distribution). Median within-user rating sd is {S['user_within_user_std_median']:.2f}, and {pct(S['user_all_five_star_share'])} of users gave only five-star ratings.\n""")
    L.append(fig("E2_ratings_time", "Star-rating distribution, monthly review volume, and mean rating (line) with review volume (bars) per year.", "fig:E2"))
    t = S["ties"]
    L.append(f"""\\textbf{{Catalog text and split diagnostics (Figure~\\ref{{fig:E3}}).}} {S['items_with_text']:,} of {S['items']:,} products have a usable title or description and {S['items_without_text']:,} have neither; {pct(S['frac_events_with_text_item'], 2)} of review events involve a product with text. Median description length is {S['desc_words'].get('median', float('nan')):g} words and {pct(S['frac_desc_gt_128_words'])} of products exceed 128 words, where default truncation of the sentence encoder may apply. {t['either']:,} users have a timestamp tie at a split boundary ({t['train_val']:,} at train--validation, {t['val_test']:,} at validation--test) and {t['none']:,} have none. {S['val_unseen_targets']} validation and {S['test_unseen_in_train_only']} test targets have zero training interactions.\n""")
    L.append(fig("E3_text_ties", "Catalog-text availability, description length, and boundary-tie counts.", "fig:E3"))
    L.append(f"""\\textbf{{Rating dynamics (Figure~\\ref{{fig:E4}}).}} Consecutive ratings by the same user are correlated ($r={S['corr_prev_next_rating']:.2f}$): after a five-star review the next rating is five stars with probability {S['p_next5_given_prev5']:.2f}, compared with {S['p_next5_given_prev_le2']:.2f} after a rating of two or below. This is descriptive evidence about the information that historical ratings carry; it does not by itself explain model gains.\n""")
    L.append(fig("E4_rating_dynamics", "Rating transition probabilities, mean item rating by popularity decile, and mean user rating by history length.", "fig:E4"))
    L.append(f"""\\textbf{{Popularity and sequence structure (Figure~\\ref{{fig:E5}}).}} The top 1\\% / 10\\% of items account for {pct(S['share_top1pct_items'])} / {pct(S['share_top10pct_items'])} of reviews (item Gini {S['gini_items']:.2f}). The 10 / 100 / 1000 most popular training items cover {pct(S['test_target_in_top10_pop'])} / {pct(S['test_target_in_top100_pop'])} / {pct(S['test_target_in_top1000_pop'])} of test targets. The median gap between consecutive reviews by a user is {S['gap_days']['median']:g} days, and {pct(S['gap_days']['frac_le_1'])} of consecutive reviews are at most one day apart, which is why tied timestamps matter. For {pct(S['val_transition_seen_in_train'])} of users the (last training item $\\rightarrow$ validation target) pair was already observed in training; {pct(S['val_target_already_in_user_history'])} of validation targets repeat an item in the user's own history.\n""")
    L.append(fig("E5_popularity_sequence", "Review concentration across items, test-target coverage by the K most popular items, and time gaps between consecutive reviews.", "fig:E5"))
    open(os.path.join(out, "eda_body.tex"), "w").write("\n".join(L))


# %% consistency check against the report
REPORT = {"users": 22363, "items": 12101, "reviews": 198502, "train_events": 153776,
          "val_events": 22363, "test_events": 22363, "items_with_text": 12094,
          "items_without_text": 7, "val_unseen_targets": 51, "test_unseen_in_train_only": 138}
REPORT_TIES = {"either": 14360, "none": 8003}


def check(S, out):
    lines = ["Check against counts printed in the report (Table 1):"]
    for k, v in REPORT.items():
        lines.append(f"  {'OK      ' if S[k] == v else 'MISMATCH'} {k}: computed {S[k]}  report {v}")
    for k, v in REPORT_TIES.items():
        lines.append(f"  {'OK      ' if S['ties'][k] == v else 'MISMATCH'} ties.{k}: computed {S['ties'][k]}  report {v}")
    txt = "\n".join(lines)
    open(os.path.join(out, "eda_checks.txt"), "w").write(txt + "\n")
    print(txt)


# %% main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviews", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", default="eda_out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = make_split(load_reviews(a.reviews))
    meta = load_meta(a.meta, set(df.item))
    S, A = analyse(df, meta)
    plot_all(S, A, meta, a.out)
    json.dump(S, open(os.path.join(a.out, "eda_summary.json"), "w"), indent=2)
    write_tex(S, a.out)
    check(S, a.out)
    print(f"Done. Figures, eda_summary.json and eda_body.tex are in {a.out}/")


if __name__ == "__main__":
    main()
