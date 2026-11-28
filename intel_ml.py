"""
Runtime ML & Intel Fusion Module for Operation DEAD DROP.

Loads pre-trained models (models/intel_clf.joblib, models/ping_reg.joblib) and
processes each map's live intel pack dynamically:
- intel_live.csv: classifies report reliability P(accurate) and revises against KB
- sigint_pings.csv: KMeans clustering of intercepted transmissions
- listening_posts.csv: distance regression + spatial trilateration heatmap
"""
import math
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from sim import SIZE


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
_CLF_CACHE = None
_REG_CACHE = None


class IntelEngine:
    """Fuses pre-mission intel, SIGINT clustering, and listening-post regression."""

    def __init__(self, sim, clear_threshold=0.80, mine_threshold=0.55):
        global _CLF_CACHE, _REG_CACHE
        self.clear_threshold = clear_threshold
        self.mine_threshold = mine_threshold

        if _CLF_CACHE is None:
            _CLF_CACHE = joblib.load(os.path.join(MODEL_DIR, "intel_clf.joblib"))
        if _REG_CACHE is None:
            _REG_CACHE = joblib.load(os.path.join(MODEL_DIR, "ping_reg.joblib"))
        self.clf = _CLF_CACHE
        self.reg = _REG_CACHE

        self.reports = self._load_and_score_intel(sim.map_path("intel_live.csv"))
        self.sigint_heatmap = self._cluster_sigint(sim.map_path("sigint_pings.csv"))
        self.trilat_heatmap = self._regress_listening_posts(sim.map_path("listening_posts.csv"))

    def _load_and_score_intel(self, path):
        if not os.path.exists(path):
            return []
        df = pd.read_csv(path)
        if df.empty:
            return []
        feature_cols = ["claim", "source", "age_hrs", "corroborations", "signal"]
        probs = self.clf.predict_proba(df[feature_cols])[:, 1]
        reports = []
        for idx, row in df.iterrows():
            reports.append({
                "report_id": row["report_id"],
                "cell": (int(row["row"]), int(row["col"])),
                "claim": str(row["claim"]).upper(),
                "source": str(row["source"]).upper(),
                "p_accurate": float(probs[idx]),
                "dropped": False,
                "drop_reason": None,
            })
        return reports

    def _cluster_sigint(self, path):
        """Cluster (x, y) SIGINT pings and map cluster density onto the 8x8 grid."""
        heatmap = np.zeros((SIZE + 1, SIZE + 1), dtype=float)
        if not os.path.exists(path):
            return heatmap
        df = pd.read_csv(path)
        if len(df) < 3:
            return heatmap

        coords = df[["x", "y"]].values  # x=col, y=row
        k = min(3, len(df))
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(coords)
        counts = np.bincount(labels, minlength=k)
        centers = km.cluster_centers_  # (x=col, y=row)

        for r in range(1, SIZE + 1):
            for c in range(1, SIZE + 1):
                score = 0.0
                for ci in range(k):
                    cx, cy = centers[ci]
                    d2 = (c - cx) ** 2 + (r - cy) ** 2
                    score += (counts[ci] / len(df)) * math.exp(-d2 / 2.0)
                heatmap[r, c] = score
        if heatmap.max() > 0:
            heatmap /= heatmap.max()
        return heatmap

    def _regress_listening_posts(self, path):
        """Predict distance from each listening post and score cells by residual."""
        heatmap = np.zeros((SIZE + 1, SIZE + 1), dtype=float)
        if not os.path.exists(path):
            return heatmap
        df = pd.read_csv(path)
        if df.empty:
            return heatmap

        X = df[["strength_dbm", "foliage"]].values
        pred_dists = np.clip(self.reg.predict(X), 0.0, 15.0)
        posts = list(zip(df["row"].astype(int), df["col"].astype(int), pred_dists))

        for r in range(1, SIZE + 1):
            for c in range(1, SIZE + 1):
                err = 0.0
                for pr, pc, pd_hat in posts:
                    d_euclid = math.hypot(r - pr, c - pc)
                    err += (d_euclid - pd_hat) ** 2
                heatmap[r, c] = math.exp(-err / (2.0 * len(posts)))
        if heatmap.max() > 0:
            heatmap /= heatmap.max()
        return heatmap

    def revise_with_kb(self, prop_kb):
        """
        Enforce Rule 1: Sensors beat intel.
        Drop any report whose claim contradicts facts proven by the KB.
        Returns list of newly dropped report dicts.
        """
        newly_dropped = []
        for rep in self.reports:
            if rep["dropped"]:
                continue
            cell = rep["cell"]
            claim = rep["claim"]
            contradicted = False
            reason = None

            if claim == "MINE" and prop_kb.is_safe(cell):
                contradicted = True
                reason = f"KB proved {cell} is SAFE"
            elif claim == "CLEAR" and prop_kb.is_mine(cell):
                contradicted = True
                reason = f"KB proved {cell} is MINE"
            elif claim == "FILE" and cell not in prop_kb.get_file_candidates() and prop_kb.proven_file != cell:
                if not prop_kb.file_candidates or cell not in prop_kb.file_candidates:
                    contradicted = True
                    reason = f"KB eliminated {cell} as FILE candidate"

            if contradicted:
                rep["dropped"] = True
                rep["drop_reason"] = reason
                newly_dropped.append(rep)
        return newly_dropped

    def get_file_prior(self, cell):
        """Combined ML file-likelihood prior in [0, 1] for a cell."""
        r, c = cell
        base = 0.5 * self.trilat_heatmap[r, c] + 0.35 * self.sigint_heatmap[r, c]
        for rep in self.reports:
            if not rep["dropped"] and rep["cell"] == cell and rep["claim"] == "FILE":
                if rep["p_accurate"] >= 0.5:
                    base += 0.3 * rep["p_accurate"]
        return min(1.0, base)

    def get_mine_intel_adjustment(self, cell):
        """
        Soft mine risk adjustment from non-dropped intel reports.
        Positive -> higher suspicion of mine; negative -> lower suspicion.
        """
        adj = 0.0
        for rep in self.reports:
            if rep["dropped"] or rep["cell"] != cell:
                continue
            p = min(0.95, rep["p_accurate"])
            if rep["claim"] == "MINE" and p >= self.mine_threshold:
                adj += 0.35 * (p - 0.5)
            elif rep["claim"] == "CLEAR" and p >= 0.65:
                adj -= 0.25 * (p - 0.5)
        return adj

    def adjust_mine_prob_odds(self, p_kb, cell, odds_weight=0.5, max_log_odds=1.5):
        """
        Adjust KB mine probability `p_kb` using non-dropped intel via a bounded
        log-odds update. Report accuracy is capped at 0.95, and the resulting
        probability is strictly bounded in (0, 1) so intel never forces 0 or 1.
        """
        p0 = min(1.0 - 1e-4, max(1e-4, float(p_kb)))
        log_odds = math.log(p0 / (1.0 - p0))
        shift = 0.0
        for rep in self.reports:
            if rep["dropped"] or rep["cell"] != cell:
                continue
            acc = min(0.95, max(0.05, float(rep["p_accurate"])))
            if acc <= 0.5:
                continue
            lr = math.log(acc / (1.0 - acc))
            if rep["claim"] == "MINE":
                shift += odds_weight * lr
            elif rep["claim"] == "CLEAR":
                shift -= odds_weight * lr
        shift = max(-max_log_odds, min(max_log_odds, shift))
        new_log_odds = log_odds + shift
        p_adj = 1.0 / (1.0 + math.exp(-new_log_odds))
        return min(1.0 - 1e-4, max(1e-4, p_adj))
