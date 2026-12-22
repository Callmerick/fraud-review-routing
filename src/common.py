"""Chronological split, shared classifier and capacity-limited review policies."""
import json
import os

import numpy as np
import pandas as pd

from sklearn.metrics import (precision_recall_curve, average_precision_score,
                             roc_auc_score, confusion_matrix)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_CSV = os.path.join(ROOT, "data", "raw", "creditcard.csv")
ANALYSIS_DIR = os.path.join(ROOT, "output")
FIG_DIR = os.path.join(ANALYSIS_DIR, "figures")
RESULTS_JSON = os.path.join(ANALYSIS_DIR, "results.json")
RESULTS_CSV = os.path.join(ANALYSIS_DIR, "results.csv")

RNG_SEED = 42


def load_data(path=DATA_CSV):
    """Load the ULB credit-card fraud dataset and split chronologically.

    The data are ordered by the Time column (seconds since the first
    transaction). We use the first 70% of transactions (in time) for training
    and the last 30% for testing, so the evaluation never sees a test
    transaction whose timestamps precede a training transaction. This removes
    the leakage that a random split would introduce in a real-time detection
    setting.
    """
    df = pd.read_csv(path)
    df = df.sort_values("Time").reset_index(drop=True)
    n = len(df)
    cut = int(n * 0.7)
    train = df.iloc[:cut].reset_index(drop=True)
    test = df.iloc[cut:].reset_index(drop=True)

    feats = [c for c in df.columns if c not in ("Time", "Class")]
    X_train = train[feats].values.astype(np.float32)
    y_train = train["Class"].values.astype(np.int64)
    X_test = test[feats].values.astype(np.float32)
    y_test = test["Class"].values.astype(np.int64)
    return df, X_train, y_train, X_test, y_test, train, test, feats


def train_model(X_train, y_train, seed=RNG_SEED):
    """Train the shared XGBoost baseline classifier.

    A single classifier is trained once and shared by all three routing
    strategies so that any performance difference is attributable to the
    routing policy, not to a different base model. Class imbalance is handled
    with scale_pos_weight set to the empirical negative/positive ratio.
    """
    import xgboost as xgb
    ratio = float((y_train == 0).sum()) / max((y_train == 1).sum(), 1)
    model = xgb.XGBClassifier(
        n_estimators=120,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=ratio,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=4,
        verbosity=0,
    )
    model.fit(X_train, y_train)
    return model


def model_scores(model, X_test):
    """Return the fraud-class probability for each test transaction."""
    proba = model.predict_proba(X_test)
    return proba[:, 1]


# ---------------------------------------------------------------------------
# Routing policies
#
# Each policy returns a *defer score*: higher score => more valuable to send
# to a human analyst. Given a review-capacity budget k (a number of cases),
# the policy defers the k cases with the highest defer score; the remaining
# cases are auto-released (decided by the model as non-fraud).
# ---------------------------------------------------------------------------
def defer_scores_threshold(p, amount, alpha=0.8):
    """S1: confidence-ranked routing.

    Defer the k cases the model assigns the highest fraud probability. This is
    a review-queue ranking, not a selective-classification abstention: the
    analyst receives the cases the model is most confident are fraudulent, so
    the analyst acts as a second screen on the model's riskiest predictions.
    """
    return p.copy()


def defer_scores_two_dim(p, amount, alpha=0.8, w=0.5):
    """S2: two-dimensional risk-confidence routing.

    Combines a risk level (transaction amount) with model confidence (p).
    Risk is the empirical quantile of Amount; confidence is p. The composite
    score is a convex combination that upgrades high-amount cases even when
    their confidence is only moderate, matching a compliance preference for
    prioritising high-exposure cases.
    """
    amount_q = _rank_quantile(amount)
    p_q = _rank_quantile(p)
    return w * amount_q + (1.0 - w) * p_q


def defer_scores_ldt(p, amount, alpha=0.8):
    """S3: uncertainty-based deferral surrogate.

    In the absence of ground-truth analyst decisions we cannot fit a real
    learning-to-defer policy; instead we defer the cases the model is most
    uncertain about. For a binary classifier emitting fraud probability p, the
    uncertainty proxy used here is the expected error min(p, 1-p) of the hard
    decision, which peaks at p = 0.5. We return the negation of |p - 0.5| so
    that the least certain cases rank first. The XGBoost probabilities are not
    calibrated (scale_pos_weight is applied without a calibration stage), so
    min(p, 1-p) is an uncertainty heuristic, not a calibrated error estimate.
    """
    return -np.abs(p - 0.5)


def _rank_quantile(x):
    """Empirical rank quantile of x in [0, 1]."""
    n = len(x)
    order = np.argsort(np.argsort(x))  # rank 0..n-1
    return order / max(n - 1, 1)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_policy(defer_score, y, k, alpha, amount=None):
    """Evaluate a routing policy for a fixed review capacity k.

    The k cases with the highest defer score are deferred to the analyst; the
    analyst correctly flags a deferred fraud with probability alpha (the
    analyst's sensitivity, conditional on a fraud being deferred) and misses
    it with probability (1 - alpha). The auto-released cases are treated as
    non-fraud by the model, so any fraud among them is a missed fraud.

    All counts are expected values under the probabilistic analyst model.
    When ``amount`` is provided, the amount-weighted capture rate is also
    computed: the share of total fraudulent monetary exposure that the
    pipeline is expected to recover, weighting each deferred fraud by its
    transaction amount.
    """
    n = len(y)
    k = int(round(k))
    if not 0 <= k <= n or not 0 <= alpha <= 1:
        raise ValueError("Invalid capacity or sensitivity")
    order = np.argsort(-defer_score)
    deferred_idx = order[:k]
    auto_idx = order[k:]

    n_fraud = int((y == 1).sum())
    fraud_deferred = int((y[deferred_idx] == 1).sum())
    fraud_auto = int((y[auto_idx] == 1).sum())

    # analyst finds fraud among deferred with prob alpha (expected value)
    detected = fraud_deferred * alpha
    missed = n_fraud - detected

    metrics = {
        "n": n,
        "k": k,
        "defer_ratio": k / n,
        "n_fraud": n_fraud,
        "fraud_deferred": fraud_deferred,
        "fraud_auto": fraud_auto,
        "detected": detected,
        "missed": missed,
        "recall": detected / n_fraud if n_fraud else 0.0,
        "precision_auto_release": (len(auto_idx) - fraud_auto) / len(auto_idx)
        if len(auto_idx) else 0.0,
    }
    if amount is not None:
        amt = np.asarray(amount, dtype=np.float64)
        total_fraud_amount = float(amt[y == 1].sum())
        amt_deferred_fraud = float(amt[deferred_idx][y[deferred_idx] == 1].sum())
        metrics["amount_deferred_fraud"] = amt_deferred_fraud
        metrics["amount_capture_rate"] = (
            amt_deferred_fraud * alpha / total_fraud_amount
            if total_fraud_amount else 0.0)
    return metrics


def total_cost(metrics, c, L=1.0):
    """Total operational cost = c * deferred_cases + L * missed_frauds.

    L is normalised to 1.0 (one missed fraud = one unit of loss), so the
    analyst unit cost c is expressed as a *ratio* to the missed-fraud loss.
    This keeps the sensitivity analysis scale-free, as required by the paper.
    """
    return metrics["k"] * c + metrics["missed"] * L


def run(alpha=0.8):
    """Run the full experiment and persist results."""
    import xgboost  # noqa: F401  (import-check only)

    df, X_train, y_train, X_test, y_test, train, test, feats = load_data()
    model = train_model(X_train, y_train)
    p = model_scores(model, X_test)
    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    np.savez_compressed(os.path.join(ANALYSIS_DIR, "predictions.npz"),
                        labels=y_test, scores=p, amount=X_test[:, feats.index("Amount")])
    model.save_model(os.path.join(ANALYSIS_DIR, "classifier.ubj"))
    amount = X_test[:, feats.index("Amount")]

    # baseline: pure model (threshold 0.5) and pure human
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y_test == 1)).sum())
    fp = int(((pred == 1) & (y_test == 0)).sum())
    fn = int(((pred == 0) & (y_test == 1)).sum())
    tn = int(((pred == 0) & (y_test == 0)).sum())
    n_fraud = int((y_test == 1).sum())
    n_neg = int((y_test == 0).sum())

    model_auprc = average_precision_score(y_test, p)
    model_auroc = roc_auc_score(y_test, p)

    # pure model detected fraud (all fraud the model flags as positive)
    pure_model_detected = tp
    pure_model_missed = fn
    # pure human: review everything, finds alpha * n_fraud
    pure_human_detected = n_fraud * alpha
    pure_human_missed = n_fraud * (1 - alpha)

    strategies = {
        "S1_threshold": defer_scores_threshold,
        "S2_two_dim": defer_scores_two_dim,
        "S3_ldt": defer_scores_ldt,
    }

    # capacity sweep (fraction of test cases deferred to analyst)
    capacity_ratios = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20]

    results = {
        "dataset": {
            "n_total": len(df),
            "n_train": len(train),
            "n_test": len(test),
            "n_fraud_train": int((y_train == 1).sum()),
            "n_fraud_test": n_fraud,
            "n_neg_test": n_neg,
            "fraud_rate_test": n_fraud / len(y_test),
            "features": feats,
        },
        "model": {
            "auprc": model_auprc,
            "auroc": model_auroc,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "pure_model_detected": pure_model_detected,
            "pure_model_missed": pure_model_missed,
            "pure_human_detected": pure_human_detected,
            "pure_human_missed": pure_human_missed,
        },
        "alpha": alpha,
        "capacity_ratios": capacity_ratios,
        "strategies": {},
    }

    for name, fn in strategies.items():
        dscore = fn(p, amount, alpha)
        rows = []
        for r in capacity_ratios:
            k = int(round(r * len(y_test)))
            m = evaluate_policy(dscore, y_test, k, alpha, amount=amount)
            m["capacity_ratio"] = r
            rows.append(m)
        results["strategies"][name] = rows

    # cost analysis at a representative capacity (5%): fixed k, sweep c
    cost_ratios = [0.02, 0.05, 0.10, 0.20, 0.50]
    cost = {}
    for name, fn in strategies.items():
        dscore = fn(p, amount, alpha)
        k = int(round(0.05 * len(y_test)))
        m = evaluate_policy(dscore, y_test, k, alpha, amount=amount)
        cost[name] = {"metrics": m, "costs": {}, "optimal": {}}
        for c in cost_ratios:
            cost[name]["costs"][str(c)] = total_cost(m, c)
        # optimal-capacity cost: for each c, pick the grid capacity k that
        # minimises total cost. The ranking *can* now change with c.
        for c in cost_ratios:
            best = None
            for r in capacity_ratios:
                kk = int(round(r * len(y_test)))
                mm = evaluate_policy(dscore, y_test, kk, alpha, amount=amount)
                tc = total_cost(mm, c)
                if best is None or tc < best["cost"]:
                    best = {
                        "capacity_ratio": r,
                        "k": kk,
                        "cost": tc,
                        "recall": mm["recall"],
                        "missed": mm["missed"],
                        "fraud_deferred": mm["fraud_deferred"],
                    }
            cost[name]["optimal"][str(c)] = best
    # pure baselines cost
    cost["pure_model"] = {"costs": {}}
    for c in cost_ratios:
        cost["pure_model"]["costs"][str(c)] = pure_model_missed  # no analyst cost
    cost["pure_human"] = {"costs": {}}
    for c in cost_ratios:
        cost["pure_human"]["costs"][str(c)] = len(y_test) * c + n_fraud * (1 - alpha)

    results["cost_sensitivity"] = {"cost_ratios": cost_ratios, "curves": cost}

    # robustness: sweep the amount weight of S2 at 5% capacity
    w_sweep = [0.0, 0.25, 0.5, 0.75, 1.0]
    robustness = []
    for w in w_sweep:
        dscore = defer_scores_two_dim(p, amount, alpha, w=w)
        k = int(round(0.05 * len(y_test)))
        m = evaluate_policy(dscore, y_test, k, alpha, amount=amount)
        robustness.append({
            "w": w,
            "fraud_deferred": m["fraud_deferred"],
            "recall": m["recall"],
            "missed": m["missed"],
            "amount_capture_rate": m["amount_capture_rate"],
        })
    results["robustness"] = {"w_sweep": robustness}

    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # also a flat CSV for the tables
    csv_rows = []
    for name, rows in results["strategies"].items():
        for m in rows:
            csv_rows.append({
                "strategy": name,
                "capacity_ratio": m["capacity_ratio"],
                "k": m["k"],
                "defer_ratio": round(m["defer_ratio"], 6),
                "fraud_deferred": m["fraud_deferred"],
                "fraud_auto": m["fraud_auto"],
                "detected": round(m["detected"], 2),
                "missed": round(m["missed"], 2),
                "recall": round(m["recall"], 6),
            })
    pd.DataFrame(csv_rows).to_csv(RESULTS_CSV, index=False)

    return results


if __name__ == "__main__":
    r = run()
    print(json.dumps({
        "dataset": r["dataset"],
        "model": r["model"],
        "alpha": r["alpha"],
    }, indent=2))
