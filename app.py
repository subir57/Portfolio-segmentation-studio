import io
import html
import json
import math
import re
import tempfile
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.tree import DecisionTreeClassifier
from scipy.stats import chi2_contingency, chi2

st.set_page_config(page_title="Portfolio Segmentation Studio", page_icon="📊", layout="wide")

# --------------------------- Core calculations ---------------------------

SUPPORTED_FORMATS = [
    "csv", "tsv", "txt", "xlsx", "xls", "sas7bdat", "xpt",
    "parquet", "feather", "dta", "sav", "zsav", "por",
    "json", "jsonl", "ndjson", "pkl", "pickle", "rds"
]

def load_portfolio_file(uploaded_file, excel_sheet=0, text_delimiter="Auto-detect",
                        text_encoding="Auto-detect"):
    """
    Load common analytics/statistical data formats into a pandas DataFrame.
    Optional readers are imported only when the corresponding format is used.
    """
    name = uploaded_file.name.lower()
    ext = name.rsplit(".", 1)[-1] if "." in name else ""
    uploaded_file.seek(0)

    if ext == "csv":
        sep = None if text_delimiter == "Auto-detect" else {"Comma": ",", "Tab": "\t", "Semicolon": ";", "Pipe": "|"}[text_delimiter]
        encoding = None if text_encoding == "Auto-detect" else text_encoding
        if sep is None:
            # Try common encodings; Python engine detects delimiters from a sample.
            last_error = None
            for enc in ([encoding] if encoding else ["utf-8-sig", "cp1252", "latin1"]):
                try:
                    uploaded_file.seek(0)
                    return pd.read_csv(uploaded_file, sep=None, engine="python", encoding=enc)
                except Exception as exc:
                    last_error = exc
            raise last_error
        return pd.read_csv(uploaded_file, sep=sep, encoding=encoding or "utf-8-sig")

    if ext in {"tsv", "txt"}:
        sep = {"Auto-detect": None, "Comma": ",", "Tab": "\t", "Semicolon": ";", "Pipe": "|"}.get(text_delimiter, None)
        encoding = None if text_encoding == "Auto-detect" else text_encoding
        return pd.read_csv(uploaded_file, sep=sep, engine="python", encoding=encoding or "utf-8-sig")

    if ext in {"xlsx", "xls"}:
        return pd.read_excel(uploaded_file, sheet_name=excel_sheet)

    if ext == "sas7bdat":
        return pd.read_sas(uploaded_file, format="sas7bdat", encoding="utf-8")

    if ext == "xpt":
        return pd.read_sas(uploaded_file, format="xport", encoding="utf-8")

    if ext == "parquet":
        return pd.read_parquet(uploaded_file)

    if ext == "feather":
        return pd.read_feather(uploaded_file)

    if ext == "dta":
        return pd.read_stata(uploaded_file, convert_categoricals=False)

    if ext in {"sav", "zsav", "por"}:
        try:
            import pyreadstat
        except ImportError as exc:
            raise ImportError("SPSS support requires pyreadstat. Install it with: pip install pyreadstat") from exc
        uploaded_file.seek(0)
        with tempfile.NamedTemporaryFile(suffix=f".{ext}") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp.flush()
            frame, _meta = pyreadstat.read_sav(tmp.name) if ext in {"sav", "zsav"} else pyreadstat.read_por(tmp.name)
        return frame

    if ext in {"json", "jsonl", "ndjson"}:
        uploaded_file.seek(0)
        if ext in {"jsonl", "ndjson"}:
            return pd.read_json(uploaded_file, lines=True)
        try:
            return pd.read_json(uploaded_file)
        except ValueError:
            uploaded_file.seek(0)
            return pd.json_normalize(json.load(uploaded_file))

    if ext in {"pkl", "pickle"}:
        return pd.read_pickle(uploaded_file)

    if ext == "rds":
        try:
            import pyreadr
        except ImportError as exc:
            raise ImportError("RDS support requires pyreadr. Install it with: pip install pyreadr") from exc
        uploaded_file.seek(0)
        with tempfile.NamedTemporaryFile(suffix=".rds") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp.flush()
            result = pyreadr.read_r(tmp.name)
        if not result:
            raise ValueError("The RDS file does not contain a readable data frame.")
        return next(iter(result.values()))

    raise ValueError(f"Unsupported file extension: .{ext}")



def safe_binary_target(series, default_value=None):
    """Return 0/1 target where 1 means default. Also return chosen default label."""
    vals = list(pd.Series(series.dropna().unique()).tolist())
    if len(vals) != 2:
        raise ValueError(f"Default indicator must have exactly 2 non-null classes; found {len(vals)}: {vals[:10]}")
    if default_value is None:
        # Common encodings first; otherwise choose the second sorted/observed class.
        candidates = [v for v in vals if str(v).strip().lower() in {"1", "1.0", "bad", "default", "yes", "y", "true", "t"}]
        default_value = candidates[0] if candidates else vals[-1]
    y = (series == default_value).astype(int)
    return y, default_value

def iv_from_bins(frame, bin_col, y_col="__bad", smoothing=0.5):
    """Smoothed binary IV; returns total IV and per-bin contributions."""
    tmp = frame[[bin_col, y_col]].dropna(subset=[bin_col]).copy()
    if tmp.empty:
        return 0.0, pd.DataFrame()
    grouped = tmp.groupby(bin_col, dropna=False)[y_col].agg(["count", "sum"]).reset_index()
    grouped["good"] = grouped["count"] - grouped["sum"]
    n_good = max(float(grouped["good"].sum()), 0.0)
    n_bad = max(float(grouped["sum"].sum()), 0.0)
    k = max(len(grouped), 1)
    grouped["dist_good"] = (grouped["good"] + smoothing) / (n_good + smoothing * k)
    grouped["dist_bad"] = (grouped["sum"] + smoothing) / (n_bad + smoothing * k)
    grouped["woe"] = np.log(grouped["dist_good"] / grouped["dist_bad"])
    grouped["iv"] = (grouped["dist_good"] - grouped["dist_bad"]) * grouped["woe"]
    grouped["odr"] = grouped["sum"] / grouped["count"]
    return float(grouped["iv"].sum()), grouped

def _best_numeric_split(x, y, min_leaf):
    """Find best one-level CART split for one current node."""
    if len(x) < 2 * min_leaf or pd.Series(x).nunique() < 2:
        return None
    model = DecisionTreeClassifier(
        criterion="gini", max_depth=1, min_samples_leaf=min_leaf, random_state=42
    )
    model.fit(np.asarray(x).reshape(-1, 1), np.asarray(y))
    tree = model.tree_
    if tree.node_count <= 1:
        return None
    threshold = float(tree.threshold[0])
    left = np.asarray(x) <= threshold
    if left.sum() < min_leaf or (~left).sum() < min_leaf:
        return None
    parent_p = np.mean(y)
    parent_impurity = 2 * parent_p * (1 - parent_p)
    def gini(a):
        if len(a) == 0:
            return 0.0
        p = np.mean(a)
        return 2 * p * (1 - p)
    weighted = (left.sum() * gini(np.asarray(y)[left]) + (~left).sum() * gini(np.asarray(y)[~left])) / len(y)
    gain = parent_impurity - weighted
    if gain <= 1e-12:
        return None
    return threshold, gain

def recursive_numeric_bins(x, y, n_segments, min_leaf):
    """Best-first recursive binary splitting, using a depth-1 tree at each node."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=int)
    # Each leaf is represented by row indices; split the eligible leaf with highest weighted gain.
    leaves = [np.arange(len(x))]
    while len(leaves) < n_segments:
        candidates = []
        for li, idx in enumerate(leaves):
            result = _best_numeric_split(x[idx], y[idx], min_leaf)
            if result is not None:
                threshold, gain = result
                candidates.append((gain * len(idx) / max(len(x), 1), li, threshold))
        if not candidates:
            break
        _, leaf_idx, threshold = max(candidates, key=lambda z: z[0])
        idx = leaves.pop(leaf_idx)
        left_idx = idx[x[idx] <= threshold]
        right_idx = idx[x[idx] > threshold]
        leaves.extend([left_idx, right_idx])
    # Sort bins by numeric interval and assign S1... in ascending feature order.
    leaves.sort(key=lambda idx: float(np.min(x[idx])) if len(idx) else math.inf)
    labels = np.empty(len(x), dtype=object)
    cut_points = []
    for j, idx in enumerate(leaves, start=1):
        labels[idx] = f"S{j}"
    for a, b in zip(leaves[:-1], leaves[1:]):
        cut_points.append((float(np.max(x[a])) + float(np.min(x[b]))) / 2)
    return labels, cut_points, len(leaves)

def recursive_category_bins(x, y, n_segments, min_leaf):
    """Tree-based category grouping: order categories by observed ODR, then recursively split."""
    cats = pd.Series(x).astype(str).to_numpy()
    tmp = pd.DataFrame({"cat": cats, "bad": y})
    stats = tmp.groupby("cat")["bad"].agg(["count", "mean"]).sort_values(["mean", "count"])
    ordered = stats.index.tolist()
    mapping = {cat: i for i, cat in enumerate(ordered)}
    encoded = np.array([mapping[c] for c in cats], dtype=float)
    labels, _, actual_k = recursive_numeric_bins(encoded, y, n_segments, min_leaf)
    groups = {}
    for cat, idx in mapping.items():
        group = labels[encoded == idx]
        groups[cat] = str(pd.Series(group).mode().iloc[0])
    return np.array([groups[c] for c in cats], dtype=object), groups, actual_k



def build_recursive_tree(x, y, min_leaf):
    """Return the exact best-first recursive split structure used by recursive_numeric_bins."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=int)
    nodes = {0: {"indices": np.arange(len(x)), "left": None, "right": None,
                 "threshold": None, "gain": None}}
    leaves = [0]
    next_id = 1
    while True:
        candidates = []
        for node_id in leaves:
            idx = nodes[node_id]["indices"]
            result = _best_numeric_split(x[idx], y[idx], min_leaf)
            if result is not None:
                threshold, gain = result
                candidates.append((gain * len(idx) / max(len(x), 1), node_id, threshold, gain))
        if not candidates:
            break
        _, node_id, threshold, gain = max(candidates, key=lambda z: z[0])
        idx = nodes[node_id]["indices"]
        left_idx = idx[x[idx] <= threshold]
        right_idx = idx[x[idx] > threshold]
        left_id, right_id = next_id, next_id + 1
        next_id += 2
        nodes[node_id].update(left=left_id, right=right_id,
                              threshold=float(threshold), gain=float(gain))
        nodes[left_id] = {"indices": left_idx, "left": None, "right": None,
                          "threshold": None, "gain": None}
        nodes[right_id] = {"indices": right_idx, "left": None, "right": None,
                           "threshold": None, "gain": None}
        leaves.remove(node_id)
        leaves.extend([left_id, right_id])
    leaves.sort(key=lambda node_id: float(np.min(x[nodes[node_id]["indices"]])))
    for i, node_id in enumerate(leaves, start=1):
        nodes[node_id]["segment"] = f"S{i}"
    return nodes, leaves


def tree_dot_for_snapshot(part, variable, kind, target_col, default_value, min_leaf):
    """Build Graphviz DOT for one snapshot, matching the automatic segmentation algorithm."""
    work = part.loc[part[variable].notna(), [variable, target_col]].copy()
    if work.empty:
        return None, "No non-missing observations are available."
    y = (work[target_col] == default_value).astype(int).to_numpy()
    if kind == "continuous":
        values = pd.to_numeric(work[variable], errors="coerce")
        valid = values.notna()
        work = work.loc[valid].copy()
        x = values.loc[valid].astype(float).to_numpy()
        y = y[valid.to_numpy()]
        if len(x) < 2 * min_leaf or pd.Series(x).nunique() < 2:
            return None, "Insufficient observations or distinct values to split."
        nodes, leaves = build_recursive_tree(x, y, min_leaf)
        split_text = lambda t: f"{variable} ≤ {t:.6g}?"
        leaf_label = lambda node_id: nodes[node_id]["segment"]
    else:
        cats = work[variable].astype(str).to_numpy()
        stats = pd.DataFrame({"category": cats, "bad": y}).groupby("category")["bad"].agg(["count", "mean"])
        ordered = stats.sort_values(["mean", "count"]).index.tolist()
        cat_to_rank = {cat: i for i, cat in enumerate(ordered)}
        x = np.array([cat_to_rank[c] for c in cats], dtype=float)
        if len(x) < 2 * min_leaf or len(ordered) < 2:
            return None, "Insufficient observations or categories to split."
        nodes, leaves = build_recursive_tree(x, y, min_leaf)
        split_text = lambda t: "ODR-ordered categories ≤ " + str([c for c in ordered if cat_to_rank[c] <= t])
        leaf_label = lambda node_id: nodes[node_id]["segment"]

    # Add population/default/ODR details to every terminal node.
    for node_id in leaves:
        idx = nodes[node_id]["indices"]
        n = len(idx)
        bad = int(y[idx].sum())
        nodes[node_id]["leaf_stats"] = (n, bad, bad / n if n else 0)

    lines = ["digraph SegmentationTree {", 'graph [rankdir=TB, bgcolor="transparent", nodesep="0.35", ranksep="0.5"];',
             'node [shape=box, style="rounded,filled", fontname="Arial", fontsize=10, color="#64748b", fillcolor="#eff6ff", fontcolor="#172554"];',
             'edge [fontname="Arial", fontsize=9, color="#64748b"];']
    for node_id, node in nodes.items():
        if node["left"] is not None:
            label = split_text(node["threshold"]).replace('"', r'\\"')
            lines.append(f'{node_id} [label="{label}\\nSplit gain: {node["gain"]:.4f}", fillcolor="#dbeafe"];')
            lines.append(f'{node_id} -> {node["left"]} [label="Yes"];')
            lines.append(f'{node_id} -> {node["right"]} [label="No"];')
        else:
            if "segment" in node:
                n, bad, odr = node["leaf_stats"]
                label = f'{leaf_label(node_id)}\\nN={n:,} | Defaults={bad:,}\\nODR={odr:.2%}'
                lines.append(f'{node_id} [label="{label}", fillcolor="#dcfce7", color="#16a34a"];')
            else:
                lines.append(f'{node_id} [label="Leaf"];')
    lines.append("}")
    return "\\n".join(lines), None


def classify_columns(df, target_col, snapshot_col, manual_overrides=None):
    manual_overrides = manual_overrides or {}
    result = {}
    for col in df.columns:
        if col in {target_col, snapshot_col}:
            continue
        s = df[col]
        if col in manual_overrides:
            kind = manual_overrides[col]
        elif s.nunique(dropna=True) <= 1:
            kind = "constant"
        elif pd.api.types.is_datetime64_any_dtype(s):
            kind = "date"
        elif pd.api.types.is_numeric_dtype(s):
            kind = "continuous"
        else:
            kind = "categorical"
        result[col] = kind
    return result

def process_variable(df, variable, kind, target_col, snapshot_col, n_segments, min_leaf, default_value):
    rows, detail_rows, mapping_rows = [], [], []
    snapshots = sorted(df[snapshot_col].dropna().unique(), key=lambda z: str(z))
    for snap in snapshots:
        part = df[df[snapshot_col] == snap].copy()
        part["__bad"] = (part[target_col] == default_value).astype(int)
        nonmissing = part[part[variable].notna()].copy()
        if nonmissing.empty:
            continue
        min_n = max(int(min_leaf), 2)
        if kind == "continuous":
            vals = pd.to_numeric(nonmissing[variable], errors="coerce")
            valid = vals.notna()
            nonmissing = nonmissing.loc[valid].copy()
            vals = vals.loc[valid].astype(float)
            if len(nonmissing) < 2 * min_n or vals.nunique() < 2:
                continue
            labels, cuts, actual_k = recursive_numeric_bins(vals.to_numpy(), nonmissing["__bad"].to_numpy(), n_segments, min_n)
            nonmissing["__segment"] = labels
            for i, cut in enumerate(cuts, start=1):
                mapping_rows.append({"variable": variable, "snapshot": snap, "segment": f"S{i}|S{i+1}", "cutoff": cut})
        else:
            nonmissing[variable] = nonmissing[variable].astype(str)
            if nonmissing[variable].nunique() < 2 or len(nonmissing) < 2 * min_n:
                continue
            labels, cat_map, actual_k = recursive_category_bins(
                nonmissing[variable].to_numpy(), nonmissing["__bad"].to_numpy(), n_segments, min_n
            )
            nonmissing["__segment"] = labels
            for cat, seg in cat_map.items():
                mapping_rows.append({"variable": variable, "snapshot": snap, "category": cat, "segment": seg})
        # Missing values are a separate segment, in addition to requested non-missing segments.
        missing = part[part[variable].isna()].copy()
        if len(missing):
            missing["__segment"] = "Missing"
            combined = pd.concat([nonmissing, missing], ignore_index=True)
        else:
            combined = nonmissing
        iv, iv_table = iv_from_bins(combined, "__segment")
        total_n = len(combined)
        total_bad = int(combined["__bad"].sum())
        rows.append({
            "variable": variable, "type": kind, "snapshot": snap,
            "iv": iv, "segments": int(combined["__segment"].nunique()),
            "population": total_n, "defaults": total_bad
        })
        for seg, g in combined.groupby("__segment", dropna=False):
            n = len(g); bad = int(g["__bad"].sum())
            detail_rows.append({
                "variable": variable, "snapshot": snap, "segment": str(seg),
                "count": n, "defaults": bad, "odr": bad / n if n else np.nan,
                "population_share": n / total_n if total_n else np.nan,
                "iv_contribution": float(iv_table.loc[iv_table["__segment"] == seg, "iv"].iloc[0])
                    if not iv_table.empty and (iv_table["__segment"] == seg).any() else 0.0
            })
    return rows, detail_rows, mapping_rows


def apply_manual_snapshot_segmentation(df, variable, kind, target_col, snapshot_col,
                                       snapshot_value, default_value, missing_target,
                                       numeric_cutoffs=None, category_mapping=None):
    """Rebuild one variable/snapshot using user-specified cut-offs/category groups and Missing treatment."""
    part = df[df[snapshot_col] == snapshot_value].copy()
    if part.empty:
        raise ValueError("No records found for the selected snapshot.")
    part["__bad"] = (part[target_col] == default_value).astype(int)
    nonmissing = part[part[variable].notna()].copy()
    mapping_rows = []

    if kind == "continuous":
        vals = pd.to_numeric(nonmissing[variable], errors="coerce")
        valid = vals.notna()
        nonmissing = nonmissing.loc[valid].copy()
        vals = vals.loc[valid].astype(float)
        cuts = sorted(float(v) for v in (numeric_cutoffs or []) if pd.notna(v))
        if len(set(cuts)) != len(cuts):
            raise ValueError("Manual cut-offs must be unique.")
        if any(not np.isfinite(v) for v in cuts):
            raise ValueError("Manual cut-offs must be finite numbers.")
        if cuts and (min(vals) >= cuts[0] or max(vals) <= cuts[-1]):
            # This is allowed only if all intervals still have data; checked below.
            pass
        edges = [-np.inf] + cuts + [np.inf]
        labels = [f"S{i}" for i in range(1, len(edges))]
        nonmissing["__segment"] = pd.cut(vals, bins=edges, labels=labels, include_lowest=True).astype(str)
        counts = nonmissing.groupby("__segment", observed=False).size()
        empty_bins = [lab for lab in labels if counts.get(lab, 0) == 0]
        if empty_bins:
            raise ValueError(f"These manual intervals contain no observations: {', '.join(empty_bins)}. Adjust the cut-offs.")
        for i, cut in enumerate(cuts, start=1):
            mapping_rows.append({"variable":variable,"snapshot":snapshot_value,
                                 "segment":f"S{i} upper boundary","cutoff":cut})
    else:
        if category_mapping is None or category_mapping.empty:
            raise ValueError("Provide a segment assignment for every non-missing category.")
        cat_map = dict(zip(category_mapping["category"].astype(str),
                           category_mapping["segment"].astype(str)))
        observed_cats = nonmissing[variable].astype(str)
        missing_cats = sorted(set(observed_cats.unique()) - set(cat_map))
        if missing_cats:
            raise ValueError("Missing category assignments: " + ", ".join(missing_cats[:10]))
        nonmissing["__segment"] = observed_cats.map(cat_map)
        if nonmissing["__segment"].isna().any():
            raise ValueError("Every category must be assigned to a segment.")
        for cat, seg in cat_map.items():
            mapping_rows.append({"variable":variable,"snapshot":snapshot_value,
                                 "category":cat,"segment":seg})

    missing = part[part[variable].isna()].copy()
    if len(missing):
        missing["__segment"] = "Missing" if missing_target == "Keep separate" else missing_target
    combined = pd.concat([nonmissing, missing], ignore_index=True)
    if combined.empty:
        raise ValueError("No usable observations were found.")
    iv, iv_table = iv_from_bins(combined, "__segment")
    total_n = len(combined)
    total_bad = int(combined["__bad"].sum())
    summary_row = {"variable":variable,"type":kind,"snapshot":snapshot_value,
                   "iv":iv,"segments":int(combined["__segment"].nunique()),
                   "population":total_n,"defaults":total_bad}
    detail_rows = []
    for seg, group in combined.groupby("__segment", dropna=False):
        n_obs = len(group)
        bad = int(group["__bad"].sum())
        contrib = iv_table.loc[iv_table["__segment"] == seg, "iv"]
        detail_rows.append({"variable":variable,"snapshot":snapshot_value,"segment":str(seg),
                            "count":n_obs,"defaults":bad,"odr":bad/n_obs if n_obs else np.nan,
                            "population_share":n_obs/total_n if total_n else np.nan,
                            "iv_contribution":float(contrib.iloc[0]) if len(contrib) else 0.0})
    if len(missing):
        mapping_rows.append({"variable":variable,"snapshot":snapshot_value,
                             "category":"<Missing values>",
                             "segment":"Missing" if missing_target=="Keep separate" else missing_target})
    return summary_row, detail_rows, mapping_rows

def detect_crossovers(detail, variable):
    """All-pairs ODR ordering reversals between consecutive snapshots."""
    d = detail[detail["variable"] == variable].copy()
    if d.empty:
        return pd.DataFrame()
    snaps = sorted(d["snapshot"].unique(), key=lambda z: str(z))
    records = []
    for prev, curr in zip(snaps[:-1], snaps[1:]):
        a = d[d["snapshot"] == prev].set_index("segment")["odr"]
        b = d[d["snapshot"] == curr].set_index("segment")["odr"]
        segs = sorted(set(a.index).intersection(b.index))
        for i in range(len(segs)):
            for j in range(i + 1, len(segs)):
                s1, s2 = segs[i], segs[j]
                old = a[s1] - a[s2]
                new = b[s1] - b[s2]
                if pd.notna(old) and pd.notna(new) and old * new < 0:
                    records.append({
                        "from_snapshot": prev, "to_snapshot": curr,
                        "segment_1": s1, "segment_2": s2,
                        "previous_odr_difference_pp": old * 100,
                        "current_odr_difference_pp": new * 100
                    })
    return pd.DataFrame(records)




def homogeneity_chi_square(detail_for_variable, snapshot_value=None):
    """Pearson chi-square test of equal default proportions across segments."""
    d = detail_for_variable.copy()
    if snapshot_value is not None:
        d = d[d["snapshot"] == snapshot_value]
    if d.empty:
        return None
    grouped = d.groupby("segment", as_index=True)[["count", "defaults"]].sum()
    grouped["goods"] = grouped["count"] - grouped["defaults"]
    grouped = grouped[(grouped["defaults"] >= 0) & (grouped["goods"] >= 0)]
    # Remove empty rows; they carry no information for the contingency test.
    grouped = grouped[(grouped["defaults"] + grouped["goods"]) > 0]
    if len(grouped) < 2 or grouped["defaults"].sum() == 0 or grouped["goods"].sum() == 0:
        return None
    table = grouped[["goods", "defaults"]].to_numpy(dtype=float)
    chi2, p_value, dof, expected = chi2_contingency(table, correction=False)
    return {
        "chi_square": float(chi2),
        "p_value": float(p_value),
        "degrees_freedom": int(dof),
        "segments_tested": int(len(grouped)),
        "observations": int(table.sum()),
        "minimum_expected_count": float(expected.min()),
        "expected_below_5_cells": int((expected < 5).sum()),
        "total_cells": int(expected.size),
        "contingency": grouped.reset_index()
    }

# --------------------------- Streamlit interface ---------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
 :root{--navy:#172B4D;--blue:#3569D4;--teal:#168A72;--amber:#E0A33A;--red:#D65B52;--ink:#25364F;--muted:#718096;--line:#E5EAF1;--canvas:#F6F8FB}
html,body,[class*="css"],[data-testid="stApp"]{font-family:'DM Sans',sans-serif;color:var(--ink)}
[data-testid="stAppViewContainer"]{background:var(--canvas)}
[data-testid="stHeader"]{background:rgba(244,247,251,.86)}
.block-container{padding-top:1.45rem;padding-bottom:3.5rem;max-width:1540px}
h1,h2,h3,h4{font-family:'Manrope',sans-serif;letter-spacing:-.035em;color:var(--navy)}
h1{font-size:2.15rem!important;font-weight:800!important}h2{font-size:1.42rem!important;font-weight:750!important}h3{font-size:1.12rem!important;font-weight:750!important}
.hero{position:relative;overflow:hidden;background:linear-gradient(112deg,#101f39 0%,#1c3764 58%,#2859a8 100%);padding:30px 34px 27px;border:1px solid rgba(255,255,255,.12);border-radius:22px;color:#fff;margin:4px 0 26px;box-shadow:0 16px 38px rgba(19,39,73,.15)}
.hero:after{content:"";position:absolute;width:330px;height:330px;right:-95px;top:-190px;border-radius:50%;border:1px solid rgba(255,255,255,.14);box-shadow:0 0 0 28px rgba(255,255,255,.035),0 0 0 58px rgba(255,255,255,.025)}
.hero h1{color:#fff!important;margin:0 0 8px!important}.hero p{color:#d9e5f8;margin:0;font-size:15px;max-width:760px}
.eyebrow{font-size:10px;letter-spacing:.18em;text-transform:uppercase;font-weight:800;color:#9fc2ff;margin-bottom:9px}

 .section-header{display:flex;align-items:flex-start;gap:11px;margin:25px 0 13px;padding:0 0 10px;border-bottom:1px solid var(--line)}
 .section-marker{flex:0 0 29px;height:29px;display:flex;align-items:center;justify-content:center;border-radius:8px;background:#E8EEF8;color:#315A91;font-size:11px;font-weight:800}
.section-title{color:var(--navy);font-family:'Manrope',sans-serif;font-size:19px;line-height:1.25;font-weight:800;letter-spacing:-.035em}
.section-desc{color:var(--muted);margin-top:5px;margin-bottom:0;font-size:13px;line-height:1.5}
[data-testid="stMetric"]{background:#fff;border:1px solid var(--line);border-radius:11px;padding:12px 15px;box-shadow:none;min-height:88px}
[data-testid="stMetricLabel"]{color:#728198;font-size:12px;font-weight:650}[data-testid="stMetricValue"]{color:var(--navy);font-weight:800;letter-spacing:-.035em}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#101d34 0%,#172b4d 100%);border-right:1px solid rgba(255,255,255,.06)}
[data-testid="stSidebar"] *{color:#e8effb}[data-testid="stSidebar"] [data-baseweb="select"] *{color:#1d2b43}[data-testid="stSidebar"] input{color:#1d2b43}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:#b8c7df}
.sidebar-brand{font-size:21px;font-weight:800;letter-spacing:-.045em;margin:7px 0 3px;color:#fff}.sidebar-sub{font-size:11px;color:#9fb2d0!important;margin-bottom:20px}
[data-testid="stSidebar"] h4{color:#9dbcf0!important;font-size:10px!important;letter-spacing:.13em;text-transform:uppercase;margin-top:18px}
[data-testid="stSidebar"] [data-testid="stFileUploader"]{background:rgba(255,255,255,.055);border:1px dashed rgba(198,216,246,.3);border-radius:13px;padding:9px}
[data-baseweb="select"]>div,[data-baseweb="input"]>div,[data-baseweb="textarea"]>div{border-radius:10px!important;border-color:#dce4ef!important;background:#fff!important}
[data-testid="stMultiSelect"] [data-baseweb="tag"]{background:#eaf1ff;border:1px solid #d5e2ff;border-radius:7px}
.stButton>button,.stDownloadButton>button{border-radius:10px!important;font-weight:700!important;min-height:42px;transition:all .16s ease}
.stButton>button[kind="primary"],.stDownloadButton>button[kind="primary"]{background:linear-gradient(100deg,#2859c7,#3975df)!important;border:0!important;color:#fff!important;box-shadow:0 5px 13px rgba(42,91,196,.18)}
.stButton>button[kind="primary"]:hover,.stDownloadButton>button[kind="primary"]:hover{filter:brightness(.96);transform:translateY(-1px)}
[data-testid="stDataFrame"],[data-testid="stTable"]{border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#fff}
[data-testid="stExpander"]{background:rgba(255,255,255,.82);border:1px solid var(--line);border-radius:12px}
[data-testid="stExpander"] summary{font-weight:650;color:#2b3e5b}[data-testid="stAlert"]{border-radius:12px}
[data-testid="stPlotlyChart"]{background:#fff;border:1px solid var(--line);border-radius:11px;padding:4px 4px 0;box-shadow:none}
[data-testid="stProgress"]>div>div{background:#3569d4}hr{border-color:var(--line);margin:24px 0}
.pill{display:inline-block;padding:5px 10px;border-radius:999px;background:#e7f1ff;color:#2056a9;font-size:12px;font-weight:700;margin-right:6px}
.panel{background:#fff;border:1px solid var(--line);border-radius:15px;padding:18px 20px;margin:8px 0 16px;box-shadow:0 5px 16px rgba(25,45,78,.03)}
@media(max-width:800px){.block-container{padding-left:1rem;padding-right:1rem}.hero{padding:23px 21px;border-radius:17px}.hero h1{font-size:1.7rem!important}.section-title{font-size:17px}}
</style>
""", unsafe_allow_html=True)

def section(title, description=None):
    match = re.match(r"^\s*(\d{1,2})\s*[·./-]\s*(.*)$", str(title))
    marker = match.group(1) if match else "◆"
    display_title = match.group(2) if match else str(title)
    safe_title = html.escape(display_title)
    safe_description = html.escape(str(description)) if description else ""
    description_html = f'<div class="section-desc">{safe_description}</div>' if safe_description else ""
    st.markdown(
        f'<div class="section-header"><div class="section-marker">{marker}</div>'
        f'<div><div class="section-title">{safe_title}</div>{description_html}</div></div>',
        unsafe_allow_html=True
    )

SEGMENT_COLORS = ["#168A72", "#79A84A", "#E0A33A", "#D65B52", "#7B6FA8", "#64748B",
                   "#2D7FB8", "#B06A9B", "#8A9A5B", "#A66B3D", "#5B8C9A", "#8C8C8C"]

def segment_color_map(segment_names):
    ordered = sorted([str(x) for x in segment_names if str(x) != "Missing"],
                     key=lambda x: (0, int(x[1:])) if x.startswith("S") and x[1:].isdigit() else (1, x))
    colors = {name: SEGMENT_COLORS[i % len(SEGMENT_COLORS)] for i, name in enumerate(ordered)}
    colors["Missing"] = "#9AA3B2"
    return colors

def styled_plot(fig, height=420):
    # Apply a stable segment palette to every chart that uses segment as a trace.
    trace_names = [str(getattr(trace, "name", "")) for trace in fig.data]
    color_map = segment_color_map(trace_names)
    for trace in fig.data:
        trace_name = str(getattr(trace, "name", ""))
        if trace_name in color_map:
            color = color_map[trace_name]
            if getattr(trace, "type", "") == "bar":
                trace.marker.color = color
            elif getattr(trace, "type", "") == "box":
                trace.marker.color = color
                trace.line.color = color
            else:
                trace.line.color = color
                trace.marker.color = color
    fig.update_layout(
        template="plotly_white", height=height,
        font=dict(family="DM Sans, Arial", color="#253858"),
        margin=dict(l=28,r=28,t=68,b=42),
        title=dict(font=dict(size=16, color="#20385f"), x=0.02, xanchor="left"),
        legend=dict(orientation="h", yanchor="bottom",y=1.03,xanchor="right",x=1,
                    bgcolor="rgba(255,255,255,.72)",font=dict(size=11)),
        hovermode="x unified",
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
        xaxis=dict(showgrid=False, linecolor="#e4eaf2", tickfont=dict(size=11)),
        yaxis=dict(gridcolor="#edf1f7", zeroline=False, tickfont=dict(size=11))
    )
    st.plotly_chart(fig, use_container_width=True)

st.markdown("""
<div class="hero">
  <div class="eyebrow">Credit risk analytics</div>
  <h1>Portfolio Segmentation Studio</h1>
  <p>Segment portfolios, measure risk differentiation and monitor performance across snapshots.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div class="sidebar-brand">◈ Segmentation Studio</div><div class="sidebar-sub">Configuration workspace</div>', unsafe_allow_html=True)
    st.markdown("#### 01 / Portfolio data")
    uploaded = st.file_uploader(
        "Upload portfolio dataset",
        type=SUPPORTED_FORMATS,
        help="CSV, Excel, SAS7BDAT, SAS XPORT, Parquet, Feather, Stata, SPSS, JSON, Pickle or RDS."
    )
    st.markdown("#### 02 / Segmentation rules")
    n_segments = st.number_input("Maximum non-missing segments", min_value=2, max_value=12, value=4)
    min_leaf = st.number_input("Minimum accounts per leaf", min_value=10, max_value=1000000, value=100, step=10)
    st.caption("Missing observations form an additional segment.")
    st.markdown("#### 03 / Display")
    show_heatmap = st.toggle("Show ODR heatmap", value=True)
    show_population = True

if uploaded is None:
    st.markdown('<div class="panel"><b>Start by uploading your portfolio data</b><p style="color:#64748b;margin-bottom:0">Supported formats include CSV, Excel, SAS7BDAT, SAS XPORT, Parquet, Feather, Stata, SPSS, JSON, Pickle and RDS. The dataset must contain a binary default indicator, a snapshot field and candidate variables.</p></div>', unsafe_allow_html=True)
    st.stop()

file_ext = uploaded.name.lower().rsplit(".", 1)[-1] if "." in uploaded.name else ""
excel_sheet = 0
text_delimiter = "Auto-detect"
text_encoding = "Auto-detect"

if file_ext in {"xlsx", "xls"}:
    try:
        uploaded.seek(0)
        excel_book = pd.ExcelFile(uploaded)
        sheet_names = excel_book.sheet_names
        excel_sheet = st.selectbox("Select worksheet", sheet_names, index=0)
    except Exception as exc:
        st.error(f"Unable to inspect Excel worksheets: {exc}")
        st.stop()
elif file_ext in {"csv", "tsv", "txt"}:
    with st.expander("Text file import options", expanded=False):
        text_delimiter = st.selectbox("Delimiter", ["Auto-detect", "Comma", "Tab", "Semicolon", "Pipe"])
        text_encoding = st.selectbox("Character encoding", ["Auto-detect", "utf-8", "utf-8-sig", "cp1252", "latin1"])

try:
    data = load_portfolio_file(
        uploaded,
        excel_sheet=excel_sheet,
        text_delimiter=text_delimiter,
        text_encoding=text_encoding
    )
except ImportError as exc:
    st.error(str(exc))
    st.info("Add the required optional package to requirements.txt / your environment, then restart Streamlit.")
    st.stop()
except Exception as exc:
    st.error(f"Unable to read {uploaded.name}: {exc}")
    st.info("Check that the file is not password-protected or corrupted and that the required reader engine is installed.")
    st.stop()
if data.empty or len(data.columns)<3:
    st.error("Upload a non-empty dataset with at least three columns.")
    st.stop()

section("01  ·  Dataset overview", "Review your data before selecting the segmentation target and snapshot.")
m1,m2,m3,m4=st.columns(4)
m1.metric("Observations",f"{len(data):,}")
m2.metric("Variables",f"{len(data.columns):,}")
m3.metric("Duplicate records",f"{data.duplicated().sum():,}")
m4.metric("Missing cells",f"{data.isna().sum().sum():,}")
with st.expander("Preview uploaded records", expanded=False):
    st.dataframe(data.head(30), use_container_width=True, hide_index=True)

section("02  ·  Portfolio configuration", "Choose the target, time dimension and how candidate variables should be treated.")
a,b=st.columns(2)
with a:
    target_col=st.selectbox("Default indicator", options=list(data.columns), help="A binary field such as 0/1.")
with b:
    snapshot_col=st.selectbox("Snapshot indicator", options=[c for c in data.columns if c!=target_col])
values=list(pd.Series(data[target_col].dropna().unique()).tolist())
if len(values)!=2:
    st.error("The selected default indicator must have exactly two non-null values.")
    st.stop()
common=[v for v in values if str(v).strip().lower() in {"1","1.0","bad","default","yes","y","true","t"}]
suggested=common[0] if common else values[-1]
a,b=st.columns(2)
with a:
    default_value=st.selectbox("Value representing default", values, index=values.index(suggested))
with b:
    st.metric("Portfolio ODR",f"{(data[target_col]==default_value).mean():.2%}")
if not pd.api.types.is_datetime64_any_dtype(data[snapshot_col]):
    # Avoid interpreting numeric snapshot IDs as nanosecond timestamps.
    if not pd.api.types.is_numeric_dtype(data[snapshot_col]):
        parsed=pd.to_datetime(data[snapshot_col],errors="coerce")
        if parsed.notna().mean()>.95:
            data[snapshot_col]=parsed.dt.strftime("%Y-%m-%d")

# Portfolio ODR trend across snapshots (uses the selected target/default value).
odr_source = data[[snapshot_col, target_col]].dropna(subset=[snapshot_col, target_col]).copy()
if not odr_source.empty:
    snapshot_odr = (
        odr_source.assign(__default=(odr_source[target_col] == default_value).astype(int))
        .groupby(snapshot_col, dropna=True)
        .agg(total_observations=("__default", "size"),
             total_defaults=("__default", "sum"))
        .reset_index()
    )
    snapshot_odr["odr"] = snapshot_odr["total_defaults"] / snapshot_odr["total_observations"]
    snapshot_odr = snapshot_odr.sort_values(snapshot_col, key=lambda col: col.astype(str))
    snapshot_odr["snapshot_label"] = snapshot_odr[snapshot_col].astype(str)
    st.markdown("**Portfolio ODR across snapshots**")
    odr_snapshot_fig = px.line(
        snapshot_odr,
        x="snapshot_label",
        y="odr",
        markers=True,
        custom_data=["total_observations", "total_defaults"],
        labels={"snapshot_label": "Snapshot", "odr": "Portfolio ODR"},
        title="Portfolio observed default rate by snapshot"
    )
    odr_snapshot_fig.update_yaxes(tickformat=".2%")
    odr_snapshot_fig.update_traces(
        hovertemplate="Snapshot: %{x}<br>ODR: %{y:.2%}<br>Observations: %{customdata[0]:,}<br>Defaults: %{customdata[1]:,}<extra></extra>"
    )
    styled_plot(odr_snapshot_fig, 360)
else:
    st.info("No valid target and snapshot observations are available to plot portfolio ODR.")

auto=classify_columns(data,target_col,snapshot_col)
candidate_cols=list(auto)
type_options=["continuous","categorical","date","identifier","constant","exclude"]
with st.expander("Variable classification and overrides",expanded=True):
    st.caption("Review automatic types. Identifiers, dates and excluded variables will not be segmented.")
    overrides={}
    if not candidate_cols:
        st.warning("No candidate variables found.")
    for start in range(0,len(candidate_cols),3):
        cols=st.columns(3)
        for j,name in enumerate(candidate_cols[start:start+3]):
            with cols[j]:
                overrides[name]=st.selectbox(name,type_options,index=type_options.index(auto[name]),key=f"kind_{name}")

eligible = [c for c,t in overrides.items() if t in {"continuous","categorical"}]
with st.container(border=True):
    st.markdown("**Choose analysis scope**")
    selected_variables = st.multiselect(
        "Variables to segment",
        options=eligible,
        default=eligible,
        help="Select only the variables you want to include in this run."
    )
    snapshot_values = sorted(data[snapshot_col].dropna().unique(), key=str)
    selected_snapshots = st.multiselect(
        "Snapshots to include",
        options=snapshot_values,
        default=snapshot_values,
        format_func=str,
        help="Useful for focusing on a particular time window."
    )

st.markdown(" ")
run=st.button("Run segmentation analysis",type="primary",use_container_width=True)
config_key=(uploaded.name,uploaded.size,target_col,snapshot_col,str(default_value),int(n_segments),int(min_leaf),tuple(sorted(overrides.items())),tuple(map(str,selected_variables)),tuple(map(str,selected_snapshots)))
if run:
    usable=list(selected_variables)
    if not usable:
        st.warning("Select at least one continuous or categorical variable.")
        st.stop()
    if not selected_snapshots:
        st.warning("Select at least one snapshot.")
        st.stop()
        st.stop()
    summaries,details,mappings,errors=[],[],[],[]
    with st.spinner("Optimising segments across portfolio snapshots..."):
        bar=st.progress(0,text="Preparing segmentation...")
        for i,var in enumerate(usable):
            try:
                scoped_data=data[data[snapshot_col].isin(selected_snapshots)].copy()
                s,d,m=process_variable(scoped_data,var,overrides[var],target_col,snapshot_col,int(n_segments),int(min_leaf),default_value)
                summaries.extend(s);details.extend(d);mappings.extend(m)
            except Exception as exc:
                errors.append(f"{var}: {exc}")
            bar.progress((i+1)/len(usable),text=f"Processed {i+1}/{len(usable)} variables")
        bar.empty()
    if errors:
        with st.expander(f"{len(errors)} variable(s) could not be processed"):
            for error in errors: st.warning(error)
    summary=pd.DataFrame(summaries)
    if summary.empty:
        st.error("No eligible segments were created. Try reducing the minimum accounts per leaf.")
        st.stop()
    detail=pd.DataFrame(details)
    mapping=pd.DataFrame(mappings)

    ranking=summary.groupby(["variable","type"],as_index=False).agg(
        mean_iv=("iv","mean"),min_iv=("iv","min"),max_iv=("iv","max"),
        snapshots_processed=("snapshot","nunique"),average_segments=("segments","mean")
    ).sort_values("mean_iv",ascending=False).reset_index(drop=True)
    ranking.insert(0,"rank",range(1,len(ranking)+1))
    st.session_state["results"]={"summary":summary,"detail":detail,"mapping":mapping,"ranking":ranking,"config":config_key}

if "results" not in st.session_state:
    st.markdown('<div class="panel"><b>Ready to analyse</b><p style="color:#64748b;margin-bottom:0">Select your settings and run segmentation to unlock variable ranking, cut-offs, monitoring and export.</p></div>',unsafe_allow_html=True)
    st.stop()
if st.session_state["results"]["config"]!=config_key:
    st.info("Configuration has changed. Run segmentation again to refresh the results.")
    st.stop()

res=st.session_state["results"]
summary,detail,mapping,ranking=res["summary"],res["detail"],res["mapping"],res["ranking"]
st.divider()
section("03  ·  Segmentation intelligence", "Compare predictive strength and inspect snapshot-level segment performance.")
with st.container(border=True):
    st.markdown("**Explore results**")
    result_variables = st.multiselect("Filter variables in results", options=ranking["variable"].tolist(),
                                      default=ranking["variable"].tolist(), key="result_variable_filter")
    result_snapshots = st.multiselect("Filter snapshots in results",
                                      options=sorted(summary["snapshot"].unique(), key=str),
                                      default=sorted(summary["snapshot"].unique(), key=str),
                                      format_func=str, key="result_snapshot_filter")
filtered_summary = summary[summary["variable"].isin(result_variables) & summary["snapshot"].isin(result_snapshots)]
filtered_detail = detail[detail["variable"].isin(result_variables) & detail["snapshot"].isin(result_snapshots)]
filtered_ranking = ranking[ranking["variable"].isin(result_variables)]
if filtered_summary.empty:
    st.warning("The current result filters contain no observations. Select at least one variable and snapshot.")
    st.stop()

a,b,c,d=st.columns(4)
a.metric("Variables in view",len(filtered_ranking))
b.metric("Snapshots in view",filtered_summary["snapshot"].nunique())
c.metric("Highest average IV",f"{filtered_ranking['mean_iv'].max():.3f}" if not filtered_ranking.empty else "—")
d.metric("Leading variable",str(filtered_ranking.sort_values("mean_iv",ascending=False).iloc[0]["variable"]) if not filtered_ranking.empty else "—")

section("IV leaderboard and selected-variable analysis", "Review IV ranking, snapshot IV, segment totals, risk ranking and segment performance.")
section("Variable leaderboard","Ranked by mean IV across successfully processed snapshots.")
rank_metric=st.radio("Rank variables by",["Average IV","Minimum IV","Maximum IV"],horizontal=True)
rank_col={"Average IV":"mean_iv","Minimum IV":"min_iv","Maximum IV":"max_iv"}[rank_metric]
rank_view=filtered_ranking.sort_values(rank_col,ascending=True)
fig=px.bar(rank_view,x=rank_col,y="variable",color="type",orientation="h",
           color_discrete_map={"continuous":"#2b65d9","categorical":"#17a5a0"},
           labels={rank_col:rank_metric,"variable":""},title=f"{rank_metric} by variable")
styled_plot(fig,max(350,60*len(rank_view)+100))
st.dataframe(filtered_ranking.sort_values(rank_col,ascending=False),hide_index=True,use_container_width=True)

analysis_variable = st.selectbox(
    "Choose variable for analysis",
    options=filtered_ranking["variable"].tolist(),
    index=0,
    key="analysis_variable",
    help="This single selection controls snapshot IV and all selected-variable segment and statistical analyses below."
)
iv_view=filtered_summary[filtered_summary["variable"]==analysis_variable].copy()
iv_view=iv_view.assign(snapshot_label=iv_view["snapshot"].astype(str))
fig2=px.line(iv_view,x="snapshot_label",y="iv",markers=True,
             labels={"snapshot_label":"Snapshot","iv":"Information value"},
             title=f"Information value across snapshots · {analysis_variable}")
fig2.update_traces(name=analysis_variable,showlegend=False)
styled_plot(fig2)
st.dataframe(
    iv_view[["snapshot","iv","population","segments"]].sort_values("snapshot"),
    hide_index=True,use_container_width=True
)

st.divider()
section("Selected-variable segment performance", "Summarise segment volumes and defaults across the snapshots in view, assess observed risk ordering, and follow each segment's ODR over time.")
segment_variable = analysis_variable
st.markdown(f"**Selected variable: `{segment_variable}`**")
segment_data = filtered_detail[filtered_detail["variable"] == segment_variable].copy()
if segment_data.empty:
    st.info("No segment-level results are available for this variable in the selected snapshots.")
else:
    # Totals are account-snapshot observations, not distinct customer counts.
    totals = (segment_data.groupby("segment", dropna=False)
              .agg(total_count=("count", "sum"), total_defaults=("defaults", "sum"))
              .reset_index())
    totals["overall_odr"] = np.where(totals["total_count"] > 0,
                                     totals["total_defaults"] / totals["total_count"], np.nan)
    denom = totals["total_count"].sum()
    totals["share_of_observations"] = totals["total_count"] / denom if denom else np.nan
    totals = totals.sort_values("overall_odr", ascending=False)
    totals.insert(0, "overall_risk_rank", range(1, len(totals) + 1))
    st.markdown("**1. Segment totals across selected snapshots**")
    st.caption("Counts are summed across monthly snapshots. The same account can appear once in each snapshot; these are account-snapshot observations, not distinct accounts.")
    st.dataframe(
        totals[["overall_risk_rank","segment","total_count","total_defaults","overall_odr","share_of_observations"]]
        .style.format({"overall_odr":"{:.2%}","share_of_observations":"{:.2%}"}),
        hide_index=True,use_container_width=True
    )

    st.markdown("**2. Risk ranking assessment**")
    ranked = segment_data.copy()
    ranked["risk_rank"] = ranked.groupby("snapshot")["odr"].rank(method="min", ascending=False)
    ranked["snapshot_label"] = ranked["snapshot"].astype(str)
    rank_pivot = ranked.pivot_table(index="segment", columns="snapshot_label", values="risk_rank", aggfunc="first")
    st.caption("Rank 1 is the highest-ODR (riskiest) segment within that snapshot.")
    st.dataframe(rank_pivot, use_container_width=True)
    if rank_pivot.shape[1] >= 2:
        rank_corrs = []
        cols = list(rank_pivot.columns)
        for prev, curr in zip(cols[:-1], cols[1:]):
            pair = rank_pivot[[prev,curr]].dropna()
            if len(pair) >= 2 and pair[prev].nunique() > 1 and pair[curr].nunique() > 1:
                corr = pair[prev].corr(pair[curr], method="spearman")
                rank_corrs.append({"from_snapshot":prev,"to_snapshot":curr,
                                   "spearman_rank_correlation":corr,"segments_compared":len(pair)})
        if rank_corrs:
            rc = pd.DataFrame(rank_corrs)
            avg_corr = rc["spearman_rank_correlation"].mean()
            st.metric("Average adjacent-snapshot rank correlation", f"{avg_corr:.3f}")
            st.dataframe(rc, hide_index=True, use_container_width=True)
        else:
            st.info("Not enough common segments with differing ranks to calculate adjacent-snapshot rank correlation.")
    else:
        st.info("At least two snapshots are needed to assess ranking consistency.")
    st.caption("This is a descriptive ranking check. Because segments are re-estimated independently by snapshot, segment labels may not represent fixed cohorts or stable cut-offs.")

    st.markdown("**3. Snapshot-wise ODR for each segment**")
    odr_plot = segment_data.copy()
    odr_plot["snapshot_label"] = odr_plot["snapshot"].astype(str)
    odr_plot["odr_pct"] = odr_plot["odr"] * 100
    odr_fig = px.line(
        odr_plot, x="snapshot_label", y="odr_pct", color="segment", markers=True,
        labels={"snapshot_label":"Snapshot","odr_pct":"ODR (%)","segment":"Segment"},
        title=f"ODR by snapshot and segment · {segment_variable}"
    )
    styled_plot(odr_fig, 460)
    st.dataframe(
        odr_plot[["snapshot","segment","count","defaults","odr"]]
        .sort_values(["segment","snapshot"]).style.format({"odr":"{:.2%}"}),
        hide_index=True,use_container_width=True
    )

st.divider()
section("Selected-variable CART split tree", "View the recursive binary split hierarchy used to create the automatic segments. Each snapshot has its own independently fitted tree.")
tree_kind = overrides.get(segment_variable, "continuous")
tree_snapshots = sorted(
    data.loc[data[snapshot_col].isin(selected_snapshots), snapshot_col].dropna().unique(),
    key=lambda z: str(z)
)
for tree_snap in tree_snapshots:
    with st.expander(f"Snapshot: {tree_snap}", expanded=(len(tree_snapshots) == 1)):
        tree_part = data[data[snapshot_col] == tree_snap]
        dot, tree_error = tree_dot_for_snapshot(
            tree_part, segment_variable, tree_kind, target_col, default_value, max(int(min_leaf), 2)
        )
        if dot:
            st.graphviz_chart(dot, use_container_width=True)
            if tree_kind != "continuous":
                st.caption("Categorical splits use categories ordered by observed default rate within this snapshot. The category lists shown in split nodes define the Yes branch.")
        else:
            st.info(tree_error or "No valid split tree could be generated for this snapshot.")

section("Segment explorer and manual adjustments", "Overall portfolio results across all selected snapshots for the chosen variable. Snapshot-specific controls are retained only for manual adjustments.")
variable=analysis_variable
sub=summary[summary["variable"]==variable].copy()
variable_detail=detail[detail["variable"]==variable].copy()
snapshots=sorted(sub["snapshot"].unique(),key=str)

# Aggregate the selected variable over all snapshots in scope.
total_observations=int(sub["population"].sum())
total_defaults=int(sub["defaults"].sum()) if "defaults" in sub.columns else int(variable_detail["defaults"].sum())
overall_odr=total_defaults/total_observations if total_observations else np.nan
mean_snapshot_iv=float(np.average(sub["iv"],weights=sub["population"])) if total_observations else np.nan
c1,c2,c3,c4=st.columns(4)
c1.metric("Population-weighted mean snapshot IV",f"{mean_snapshot_iv:.4f}" if pd.notna(mean_snapshot_iv) else "—")
c2.metric("Total portfolio observations",f"{total_observations:,}")
c3.metric("Total defaults",f"{total_defaults:,}")
c4.metric("Overall portfolio ODR",f"{overall_odr:.2%}" if pd.notna(overall_odr) else "—")

st.caption("Portfolio totals are account-snapshot observations summed over all selected snapshots. The same account may appear in multiple snapshots.")
st.warning("Segments are independently refitted in each snapshot. Aggregating S1, S2, etc. across time is descriptive only; the same segment label may have different cut-offs in different snapshots.")

# Aggregate segment counts/defaults over the selected snapshots.
overall_seg=(variable_detail.groupby("segment",dropna=False)
             .agg(count=("count","sum"),defaults=("defaults","sum"))
             .reset_index())
overall_seg["odr"]=np.where(overall_seg["count"]>0,overall_seg["defaults"]/overall_seg["count"],np.nan)
overall_seg["population_share"]=overall_seg["count"]/overall_seg["count"].sum() if overall_seg["count"].sum() else 0
overall_seg["odr_pct"]=overall_seg["odr"]*100

metric_choice=st.radio("Segment chart metric",["ODR","Account count","Population share"],horizontal=True,key="explorer_metric")
metric_map={"ODR":("odr_pct","ODR (%)"),"Account count":("count","Account-snapshot observations"),"Population share":("population_share","Population share")}
y_col,y_label=metric_map[metric_choice]
fig=px.bar(overall_seg,x="segment",y=y_col,text_auto=".2f" if metric_choice!="Account count" else True,color="segment",
           title=f"Overall {metric_choice} by segment across selected snapshots",
           labels={y_col:y_label,"segment":"Segment"})
fig.update_layout(showlegend=False)
if metric_choice=="Population share":
    fig.update_yaxes(tickformat=".0%")
styled_plot(fig,360)
display_cols=["segment","count","defaults","odr","population_share"]
if not show_population:
    display_cols.remove("population_share")
st.dataframe(overall_seg[display_cols].style.format({"odr":"{:.2%}","population_share":"{:.2%}"}),
             hide_index=True,use_container_width=True)

st.markdown("**Decision boundaries / category mapping across snapshots**")
if not mapping.empty:
    mp=mapping[mapping["variable"]==variable].copy()
    if not mp.empty:
        st.dataframe(mp.sort_values("snapshot",key=lambda col:col.astype(str)),hide_index=True,use_container_width=True)
    else:
        st.info("No split mapping was generated for this variable.")
else:
    st.info("No cut-off mapping was generated.")

if overrides.get(variable, "continuous") == "continuous":
    st.markdown("**Segment-level numeric intervals by snapshot**")
    interval_rows=[]
    for snap in snapshots:
        raw_values=pd.to_numeric(data.loc[data[snapshot_col]==snap,variable],errors="coerce").dropna()
        cut_rows=mapping[(mapping["variable"]==variable)&(mapping["snapshot"]==snap)] if not mapping.empty and "cutoff" in mapping.columns else pd.DataFrame()
        cut_values=sorted(pd.to_numeric(cut_rows["cutoff"],errors="coerce").dropna().tolist()) if not cut_rows.empty else []
        if raw_values.empty:
            continue
        edges=[-np.inf]+cut_values+[np.inf]
        labels=[f"S{i}" for i in range(1,len(edges))]
        assigned=pd.cut(raw_values,bins=edges,labels=labels,include_lowest=True)
        for i,label in enumerate(labels):
            vals_in_bin=raw_values[assigned.astype(str)==label]
            if len(vals_in_bin):
                interval_rows.append({
                    "snapshot":snap,"segment":label,
                    "lower_cut":"-∞" if i==0 else cut_values[i-1],
                    "upper_cut":"∞" if i==len(labels)-1 else cut_values[i],
                    "observed_min":float(vals_in_bin.min()),
                    "observed_max":float(vals_in_bin.max()),
                    "count":int(len(vals_in_bin))
                })
    if interval_rows:
        st.dataframe(pd.DataFrame(interval_rows),hide_index=True,use_container_width=True)
    else:
        st.info("No non-missing numeric values are available in the selected snapshots.")

st.divider()

section("Manual segment adjustments", "Define one segmentation rule for the selected variable. The same rule will be applied to every selected snapshot and used by the downstream monitoring and validation.")
st.info("There is no snapshot selector here. Once applied, these segment definitions replace the automatic segments for this variable across all snapshots currently included in the results.")
variable_snapshots=sorted(variable_detail["snapshot"].dropna().unique(),key=str)
missing_segments=sorted(variable_detail["segment"].astype(str).unique().tolist())
missing_choices=["Keep separate"]+[x for x in missing_segments if x!="Missing"]
missing_target=st.selectbox(
    "Missing-value treatment",
    options=missing_choices,
    index=0,
    help="Keep missing values in a separate segment or merge them into an existing segment.",
    key=f"missing_merge_global_{variable}"
)

numeric_cutoffs=None
category_editor=None
if overrides.get(variable,"continuous")=="continuous":
    st.markdown("**Manually adjust numeric segment cut-offs**")
    # Start with the cut-offs from the first selected snapshot; the entered values
    # will be applied consistently to every selected snapshot.
    current_cuts=[]
    if not mapping.empty and "cutoff" in mapping.columns and variable_snapshots:
        cut_rows=mapping[(mapping["variable"]==variable)&(mapping["snapshot"]==variable_snapshots[0])&mapping["cutoff"].notna()]
        current_cuts=sorted(pd.to_numeric(cut_rows["cutoff"],errors="coerce").dropna().tolist())
    cuts_text=st.text_input(
        "Cut-offs (comma-separated, ascending)",
        value=", ".join(f"{x:.8g}" for x in current_cuts),
        help="These same cut-offs will define S1, S2, etc. in every selected snapshot.",
        key=f"manual_cuts_global_{variable}"
    )
    try:
        numeric_cutoffs=[] if not cuts_text.strip() else [float(x.strip()) for x in cuts_text.split(",")]
        if numeric_cutoffs!=sorted(numeric_cutoffs) or len(numeric_cutoffs)!=len(set(numeric_cutoffs)):
            st.error("Cut-offs must be unique and in ascending order.")
            numeric_cutoffs=None
    except ValueError:
        st.error("Enter numeric cut-offs separated by commas.")
        numeric_cutoffs=None
else:
    st.markdown("**Manually assign categories to segments**")
    # Show all categories occurring in any selected snapshot, not just one month.
    category_values=sorted(
        data.loc[data[snapshot_col].isin(variable_snapshots),variable].dropna().astype(str).unique().tolist()
    )
    existing_category_map={}
    if not mapping.empty and "category" in mapping.columns:
        prior=mapping[(mapping["variable"]==variable)&mapping["category"].notna()&(mapping["category"]!="<Missing values>")]
        for _,row in prior.iterrows():
            existing_category_map.setdefault(str(row["category"]),str(row["segment"]))
    category_rows=pd.DataFrame({
        "category":category_values,
        "segment":[existing_category_map.get(cat,"S1") for cat in category_values]
    })
    if not category_rows.empty:
        category_editor=st.data_editor(
            category_rows,
            hide_index=True,use_container_width=True,
            column_config={
                "category":st.column_config.TextColumn("Category",disabled=True),
                "segment":st.column_config.TextColumn("Assigned segment")
            },
            key=f"category_adjust_global_{variable}"
        )
    else:
        st.info("No non-missing categories are available in the selected snapshots.")

if st.button("Apply segment definition to all selected snapshots",type="primary",key=f"apply_manual_global_{variable}"):
    try:
        if not variable_snapshots:
            raise ValueError("No selected snapshots are available.")
        if overrides.get(variable,"continuous")=="continuous" and numeric_cutoffs is None:
            raise ValueError("Please correct the cut-off values before applying.")
        new_summaries=[]
        new_details=[]
        new_mappings=[]
        for snap in variable_snapshots:
            summary_row,detail_rows,mapping_rows=apply_manual_snapshot_segmentation(
                data,variable,overrides[variable],target_col,snapshot_col,snap,
                default_value,missing_target,
                numeric_cutoffs=numeric_cutoffs,category_mapping=category_editor
            )
            new_summaries.append(summary_row)
            new_details.extend(detail_rows)
            new_mappings.extend(mapping_rows)
        updated_summary=summary[summary["variable"]!=variable].copy()
        updated_detail=detail[detail["variable"]!=variable].copy()
        updated_mapping=mapping[mapping["variable"]!=variable].copy() if not mapping.empty else mapping.copy()
        updated_summary=pd.concat([updated_summary,pd.DataFrame(new_summaries)],ignore_index=True)
        updated_detail=pd.concat([updated_detail,pd.DataFrame(new_details)],ignore_index=True)
        if new_mappings:
            updated_mapping=pd.concat([updated_mapping,pd.DataFrame(new_mappings)],ignore_index=True)
        # Keep manual outputs separate. Do not overwrite the original results used
        # by any section above Manual Segment Adjustments.
        manual_results=st.session_state.get("manual_results_by_variable",{})
        manual_results[variable]={
            "summary":pd.concat([
                summary[summary["variable"]!=variable],
                pd.DataFrame(new_summaries)
            ],ignore_index=True),
            "detail":pd.concat([
                detail[detail["variable"]!=variable],
                pd.DataFrame(new_details)
            ],ignore_index=True),
            "mapping":pd.concat([
                mapping[mapping["variable"]!=variable] if not mapping.empty else mapping,
                pd.DataFrame(new_mappings)
            ],ignore_index=True)
        }
        st.session_state["manual_results_by_variable"]=manual_results
        st.success(f"Manual segment definition applied to {len(variable_snapshots)} selected snapshots. Earlier sections and charts remain unchanged.")
        st.rerun()
    except Exception as exc:
        st.error(f"Could not apply manual adjustments: {exc}")

# From this point downward only, use manual segment results when the user has
# applied a manual definition. All preceding charts/tables retain original results.
active_manual=st.session_state.get("manual_results_by_variable",{}).get(variable)
if active_manual:
    downstream_summary=active_manual["summary"]
    downstream_detail=active_manual["detail"]
    downstream_mapping=active_manual["mapping"]
else:
    downstream_summary=summary
    downstream_detail=detail
    downstream_mapping=mapping

section("Manual segmentation monitoring", "After applying the manual rule, review IV, segment ODR and account share across snapshots.")
manual_summary=downstream_summary[downstream_summary["variable"]==variable].copy()
manual_detail=downstream_detail[downstream_detail["variable"]==variable].copy()
manual_summary=manual_summary.sort_values("snapshot",key=lambda col:col.astype(str))
manual_detail=manual_detail.copy()
manual_detail["snapshot_label"]=manual_detail["snapshot"].astype(str)
manual_summary["snapshot_label"]=manual_summary["snapshot"].astype(str)

st.markdown("**1. Information Value trend across snapshots**")
iv_trend=px.line(
    manual_summary,x="snapshot_label",y="iv",markers=True,
    labels={"snapshot_label":"Snapshot","iv":"Information Value"},
    title=f"Information Value trend · {variable}"
)
styled_plot(iv_trend,350)

st.markdown("**2. ODR by snapshot and segment**")
manual_detail["odr_pct"]=manual_detail["odr"]*100
odr_trend=px.line(
    manual_detail,x="snapshot_label",y="odr_pct",color="segment",markers=True,
    labels={"snapshot_label":"Snapshot","odr_pct":"ODR (%)","segment":"Segment"},
    title=f"Segment ODR across snapshots · {variable}"
)
styled_plot(odr_trend,420)

st.markdown("**3. Account share by segment across snapshots**")
share_data=manual_detail.copy()
share_totals=share_data.groupby("snapshot",as_index=False)["count"].sum().rename(columns={"count":"snapshot_total"})
share_data=share_data.merge(share_totals,on="snapshot",how="left")
share_data["account_share"]=np.where(share_data["snapshot_total"]>0,share_data["count"]/share_data["snapshot_total"],0)
share_data["account_share_pct"]=share_data["account_share"]*100
share_data["snapshot_label"]=share_data["snapshot"].astype(str)
share_fig=px.area(
    share_data,x="snapshot_label",y="account_share",color="segment",
    groupnorm="fraction",
    labels={"snapshot_label":"Snapshot","account_share":"Account share","segment":"Segment"},
    title=f"Segment account share over time · {variable}"
)
share_fig.update_yaxes(range=[0,1],tickformat=".0%")
styled_plot(share_fig,420)
st.caption("Each snapshot sums to 100%. Segment shares are calculated from the account count in each segment divided by the total account count in that snapshot.")

section("ODR monitoring", "Monitor segment-level default rates across snapshots.")
variable=analysis_variable
d=downstream_detail[downstream_detail["variable"]==variable].copy()
d["snapshot_label"]=d["snapshot"].astype(str)
d["odr_pct"]=d["odr"]*100
cross=detect_crossovers(downstream_detail,variable)
# The segment ODR line chart is already shown immediately above in Manual
# Segmentation Monitoring. Avoid rendering the same chart twice here.
pivot=d.pivot_table(index="segment",columns="snapshot_label",values="odr",aggfunc="mean")
st.markdown("**Snapshot-by-segment ODR table**")
st.dataframe(
    pivot.style.format("{:.2%}").background_gradient(cmap="RdYlGn_r",axis=None),
    use_container_width=True
)
if show_heatmap:
    st.markdown("**ODR heatmap**")
    heat=d.pivot_table(index="segment",columns="snapshot_label",values="odr",aggfunc="mean")
    hfig=px.imshow(heat,aspect="auto",color_continuous_scale="RdYlGn_r",
                   labels={"x":"Snapshot","y":"Segment","color":"ODR"},
                   title=f"Segment risk profile · {variable}")
    hfig.update_traces(hovertemplate="Segment: %{y}<br>Snapshot: %{x}<br>ODR: %{z:.2%}<extra></extra>")
    styled_plot(hfig,360)
if len(cross):
    st.warning(f"{len(cross)} pairwise ODR ranking reversal(s) detected. Dashed markers indicate affected snapshots.")
else:
    st.success("No pairwise ODR ordering reversals detected.")
with st.expander("View snapshot-level monitoring data"):
    st.dataframe(d.drop(columns=["snapshot_label","odr_pct"]),hide_index=True,use_container_width=True)
section("Statistical validation", "Review overall and snapshot-wise homogeneity tests and segment ODR distributions.")
section("Statistical validation", "For the variable selected above: test default-rate homogeneity overall and snapshot-wise, then compare each segment's ODR distribution across snapshots using one combined box plot.")
test_variable=analysis_variable
st.markdown(f"**Selected variable: `{test_variable}`**")
test_detail=downstream_detail[downstream_detail["variable"]==test_variable].copy()

st.markdown("### 1. Homogeneity test · Pearson chi-square")
st.caption("Null hypothesis: the default proportion is equal across all segments. Alternative: at least one segment has a different default proportion.")
overall=homogeneity_chi_square(test_detail)
if overall is None:
    st.warning("The overall chi-square test cannot be calculated: at least two populated segments and both default outcomes are required.")
else:
    pval=overall["p_value"]
    a,b,c,dcol=st.columns(4)
    a.metric("Chi-square statistic",f"{overall['chi_square']:.3f}")
    b.metric("Degrees of freedom",overall["degrees_freedom"])
    c.metric("P-value",f"{pval:.4g}")
    dcol.metric("Observations",f"{overall['observations']:,}")
    if pval < 0.05:
        st.success("Reject homogeneity at the 5% significance level: evidence that default rates differ across segments.")
    else:
        st.info("Do not reject homogeneity at the 5% significance level: insufficient evidence of different default rates across segments.")
    if overall["minimum_expected_count"] < 5:
        st.warning(f"Chi-square approximation may be unreliable: minimum expected cell count is {overall['minimum_expected_count']:.2f}; {overall['expected_below_5_cells']} of {overall['total_cells']} cells have expected counts below 5.")
    with st.expander("Overall contingency table (Good / Default)"):
        st.dataframe(overall["contingency"],hide_index=True,use_container_width=True)

st.markdown("### Snapshot-wise homogeneity tests")
snapshot_results=[]
for snap in sorted(test_detail["snapshot"].dropna().unique(),key=str):
    result=homogeneity_chi_square(test_detail,snapshot_value=snap)
    if result is not None:
        snapshot_results.append({
            "snapshot":snap,"chi_square":result["chi_square"],
            "degrees_freedom":result["degrees_freedom"],"p_value":result["p_value"],
            "segments_tested":result["segments_tested"],"observations":result["observations"],
            "minimum_expected_count":result["minimum_expected_count"],
            "expected_below_5_cells":result["expected_below_5_cells"]
        })
snap_tests=pd.DataFrame(snapshot_results)
if snap_tests.empty:
    st.info("No snapshot has sufficient data to calculate a chi-square test.")
else:
    snap_tests["result_at_5pct"]=np.where(snap_tests["p_value"]<0.05,"Different default rates","No significant difference")
    st.dataframe(
        snap_tests.style.format({"chi_square":"{:.3f}","p_value":"{:.4g}","minimum_expected_count":"{:.2f}"}),
        hide_index=True,use_container_width=True
    )
    st.caption("A p-value below 0.05 indicates evidence against equal default rates across segments for that snapshot. Review expected counts before relying on the asymptotic p-value.")

    st.markdown("### Chi-square statistic trend across snapshots")
    st.caption("The line shows the snapshot-wise Pearson chi-square statistic. The dashed line is the 5% critical value for that snapshot's degrees of freedom; points above it indicate rejection of equal default rates at the 5% level.")
    snap_tests["snapshot_label"]=snap_tests["snapshot"].astype(str)
    snap_tests=snap_tests.sort_values("snapshot_label")
    snap_tests["critical_value_5pct"]=snap_tests["degrees_freedom"].apply(
        lambda df_value: float(chi2.ppf(0.95,df_value))
    )
    snap_tests["significance"]=np.where(
        snap_tests["chi_square"]>snap_tests["critical_value_5pct"],
        "Significant at 5%","Not significant at 5%"
    )
    chi_fig=go.Figure()
    chi_fig.add_trace(go.Scatter(
        x=snap_tests["snapshot_label"],y=snap_tests["chi_square"],
        mode="lines+markers",name="Chi-square statistic",
        customdata=np.column_stack([
            snap_tests["p_value"],snap_tests["degrees_freedom"],
            snap_tests["observations"],snap_tests["significance"]
        ]),
        hovertemplate="Snapshot: %{x}<br>Chi-square: %{y:.3f}<br>p-value: %{customdata[0]:.4g}<br>df: %{customdata[1]}<br>Observations: %{customdata[2]:,.0f}<br>%{customdata[3]}<extra></extra>"
    ))
    chi_fig.add_trace(go.Scatter(
        x=snap_tests["snapshot_label"],y=snap_tests["critical_value_5pct"],
        mode="lines",name="5% critical value",
        line={"dash":"dash"},
        hovertemplate="Snapshot: %{x}<br>5% critical value: %{y:.3f}<extra></extra>"
    ))
    chi_fig.update_layout(
        title="Snapshot-wise chi-square statistic vs 5% critical value",
        xaxis_title="Snapshot",yaxis_title="Pearson chi-square statistic",
        legend_title="Measure",hovermode="x unified"
    )
    styled_plot(chi_fig,420)

    st.markdown("**P-value trend across snapshots**")
    pval_plot=snap_tests.copy()
    pval_plot["minus_log10_p"]= -np.log10(np.maximum(pval_plot["p_value"].astype(float),1e-300))
    pval_fig=px.line(
        pval_plot,x="snapshot_label",y="minus_log10_p",markers=True,
        labels={"snapshot_label":"Snapshot","minus_log10_p":"-log10(p-value)"},
        title="Snapshot-wise significance trend"
    )
    pval_fig.add_hline(y=-np.log10(0.05),line_dash="dash",annotation_text="5% significance threshold")
    styled_plot(pval_fig,340)

st.markdown("### 2. Segment heterogeneity · ODR distribution across snapshots")
st.caption("Each box represents the distribution of snapshot-level ODRs for one segment. All segments are shown together; individual snapshot observations are overlaid.")
box_data=test_detail.copy()
box_data["snapshot_label"]=box_data["snapshot"].astype(str)
box_data["odr_pct"]=box_data["odr"]*100
if box_data.empty:
    st.info("No segment ODR data is available for this variable.")
else:
    # Build one explicit Plotly box trace per segment so the chart always has
    # exactly K boxes for K segments (rather than relying on automatic grouping).
    box_fig=go.Figure()
    segment_order=sorted(box_data["segment"].dropna().unique(),key=str)
    for segment_name in segment_order:
        segment_data=box_data[box_data["segment"]==segment_name].sort_values("snapshot")
        custom=np.column_stack([
            segment_data["snapshot_label"].astype(str).to_numpy(),
            segment_data["count"].to_numpy(),
            segment_data["defaults"].to_numpy()
        ])
        box_fig.add_trace(go.Box(
            name=str(segment_name),
            y=segment_data["odr_pct"].astype(float).to_numpy(),
            x=[str(segment_name)]*len(segment_data),
            boxpoints="all",
            jitter=0.28,
            pointpos=0,
            customdata=custom,
            hovertemplate=(
                "Segment: %{x}<br>ODR: %{y:.2f}%<br>"
                "Snapshot: %{customdata[0]}<br>"
                "Accounts: %{customdata[1]}<br>"
                "Defaults: %{customdata[2]}<extra></extra>"
            ),
            quartilemethod="inclusive"
        ))
    box_fig.update_layout(
        title=f"Snapshot ODR distribution by segment · {test_variable}",
        xaxis_title="Segment",
        yaxis_title="Snapshot ODR (%)",
        boxmode="group",
        showlegend=False
    )
    styled_plot(box_fig,480)
    if box_data["snapshot"].nunique() < 2:
        st.warning("Only one snapshot is available for this variable. A box plot needs multiple snapshot ODR observations per segment to show a meaningful distribution; with one snapshot, each segment appears as a single point.")
    else:
        st.caption(f"Displayed {len(segment_order)} box plot(s), one per segment, using {box_data['snapshot'].nunique()} snapshot ODR observations where available.")
    st.caption("Each box summarises the distribution of snapshot-level ODRs for that segment. Individual snapshot observations are overlaid. This is a descriptive heterogeneity diagnostic, not a formal hypothesis test.")
    with st.expander("View the snapshot observations behind the box plot"):
        st.dataframe(box_data[["snapshot","segment","count","defaults","odr"]].sort_values(["segment","snapshot"]),hide_index=True,use_container_width=True)

st.markdown("### Interpretation and limitations")
st.warning("Because the current workflow re-estimates cut-offs independently in every snapshot, S1/S2/etc. are ordinal labels rather than guaranteed identical account groups over time. The pooled chi-square result and box plot are therefore descriptive across snapshot-specific segment definitions. For a strict longitudinal comparison, fit cut-offs on a reference snapshot and apply those fixed cut-offs to all snapshots.")

section("Crossover alerts", "Review changes in relative segment risk ordering between consecutive snapshots.")
variable=analysis_variable
cross=detect_crossovers(detail,variable)
c1,c2=st.columns(2)
c1.metric("Pairwise reversals",len(cross))
c2.metric("Snapshots with alerts",cross["to_snapshot"].nunique() if not cross.empty else 0)
if cross.empty:
    st.success("No crossovers detected between consecutive snapshots.")
else:
    st.dataframe(cross,hide_index=True,use_container_width=True)
st.caption("A crossover is flagged when the sign of the ODR difference between two segments reverses between consecutive snapshots.")
section("Export", "Download the complete analysis workbook.")

# Dedicated selected-variable workbook: includes the active automatic/manual
# segmentation results and the data behind every selected-variable diagnostic.
section("Selected variable export", "Download every analysis for the variable selected above as one Excel workbook with separate worksheets.")
selected_variable=analysis_variable
selected_summary=downstream_summary[downstream_summary["variable"]==selected_variable].copy()
selected_detail=downstream_detail[downstream_detail["variable"]==selected_variable].copy()
selected_mapping=downstream_mapping[downstream_mapping["variable"]==selected_variable].copy() if not downstream_mapping.empty else pd.DataFrame()
selected_cross=detect_crossovers(downstream_detail,selected_variable)

selected_segment_summary=(
    selected_detail.groupby("segment",dropna=False)
    .agg(account_snapshot_count=("count","sum"),defaults=("defaults","sum"))
    .reset_index()
)
if not selected_segment_summary.empty:
    selected_segment_summary["odr"]=np.where(
        selected_segment_summary["account_snapshot_count"]>0,
        selected_segment_summary["defaults"]/selected_segment_summary["account_snapshot_count"],np.nan
    )
    selected_segment_summary["account_share"]=(
        selected_segment_summary["account_snapshot_count"]/
        selected_segment_summary["account_snapshot_count"].sum()
        if selected_segment_summary["account_snapshot_count"].sum() else 0
    )

selected_odr_pivot=selected_detail.pivot_table(
    index="segment",columns="snapshot",values="odr",aggfunc="mean"
) if not selected_detail.empty else pd.DataFrame()
selected_share_export=share_data[[
    "snapshot","segment","count","snapshot_total","account_share","account_share_pct"
]].copy() if not share_data.empty else pd.DataFrame()

selected_overall_rows=[]
selected_contingency=pd.DataFrame()
if overall is not None:
    selected_overall_rows.append({
        "variable":selected_variable,"chi_square":overall["chi_square"],
        "p_value":overall["p_value"],"degrees_freedom":overall["degrees_freedom"],
        "segments_tested":overall["segments_tested"],"observations":overall["observations"],
        "minimum_expected_count":overall["minimum_expected_count"],
        "expected_below_5_cells":overall["expected_below_5_cells"],
        "total_cells":overall["total_cells"],
        "result_at_5pct":"Different default rates" if overall["p_value"]<0.05 else "No significant difference"
    })
    selected_contingency=overall["contingency"].copy()

selected_snapshot_tests=snap_tests.copy() if isinstance(snap_tests,pd.DataFrame) else pd.DataFrame()
if not selected_snapshot_tests.empty and "critical_value_5pct" not in selected_snapshot_tests.columns:
    selected_snapshot_tests["critical_value_5pct"]=selected_snapshot_tests["degrees_freedom"].apply(
        lambda df_value: float(chi2.ppf(0.95,df_value))
    )
if not selected_snapshot_tests.empty:
    selected_snapshot_tests["result_at_5pct"]=np.where(
        selected_snapshot_tests["p_value"]<0.05,"Different default rates","No significant difference"
    )

# Portfolio-level ODR trend is included as supporting context for the selected
# variable's segmentation analysis.
selected_portfolio_source=data[data[snapshot_col].isin(selected_snapshots)][[snapshot_col,target_col]].dropna().copy()
selected_portfolio_odr=pd.DataFrame()
if not selected_portfolio_source.empty:
    selected_portfolio_source["__is_default"]=(selected_portfolio_source[target_col]==default_value).astype(int)
    selected_portfolio_odr=(
        selected_portfolio_source.groupby(snapshot_col)
        .agg(observations=("__is_default","size"),defaults=("__is_default","sum"))
        .reset_index()
        .rename(columns={snapshot_col:"snapshot"})
    )
    selected_portfolio_odr["portfolio_odr"]=(
        selected_portfolio_odr["defaults"]/selected_portfolio_odr["observations"]
    )

selected_overview=pd.DataFrame([{
    "selected_variable":selected_variable,
    "variable_type":overrides.get(selected_variable,""),
    "default_indicator":target_col,
    "default_value":str(default_value),
    "snapshot_indicator":snapshot_col,
    "snapshots_included":len(selected_snapshots),
    "manual_segmentation_applied":bool(active_manual),
    "account_snapshot_observations":int(selected_detail["count"].sum()) if not selected_detail.empty else 0,
    "defaults_across_segment_snapshots":int(selected_detail["defaults"].sum()) if not selected_detail.empty else 0
}])

selected_output=io.BytesIO()
with pd.ExcelWriter(selected_output,engine="openpyxl") as writer:
    selected_overview.to_excel(writer,sheet_name="Analysis_Overview",index=False)
    selected_summary.to_excel(writer,sheet_name="IV_Trend",index=False)
    selected_segment_summary.to_excel(writer,sheet_name="Overall_Segments",index=False)
    selected_detail.to_excel(writer,sheet_name="Segment_by_Snapshot",index=False)
    selected_mapping.to_excel(writer,sheet_name="Cutoffs_Category_Map",index=False)
    selected_odr_pivot.to_excel(writer,sheet_name="ODR_by_Snapshot",index=True)
    selected_share_export.to_excel(writer,sheet_name="Account_Share",index=False)
    selected_portfolio_odr.to_excel(writer,sheet_name="Portfolio_ODR",index=False)
    pd.DataFrame(selected_overall_rows).to_excel(writer,sheet_name="ChiSquare_Overall",index=False)
    selected_contingency.to_excel(writer,sheet_name="Overall_Contingency",index=False)
    selected_snapshot_tests.to_excel(writer,sheet_name="ChiSquare_Snapshot",index=False)
    box_data[["snapshot","segment","count","defaults","odr"]].to_excel(
        writer,sheet_name="Heterogeneity_BoxData",index=False
    ) if not box_data.empty else pd.DataFrame().to_excel(writer,sheet_name="Heterogeneity_BoxData",index=False)
    selected_cross.to_excel(writer,sheet_name="Crossover_Alerts",index=False)

st.download_button(
    "Download selected variable analysis (Excel)",
    data=selected_output.getvalue(),
    file_name=f"{selected_variable}_complete_analysis.xlsx".replace("/","_").replace("\\","_"),
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    type="primary",
    use_container_width=True
)
st.caption("Workbook includes the selected variable's IV trend, segment totals, snapshot-level segment metrics, cut-offs/category mapping, ODR table, account-share trend data, portfolio ODR context, overall and snapshot-wise chi-square tests, heterogeneity box-plot data and crossover alerts.")

section("Export analysis package","Download all calculated results as a multi-sheet Excel workbook.")
output=io.BytesIO()
with pd.ExcelWriter(output,engine="openpyxl") as writer:
    ranking.to_excel(writer,sheet_name="IV_Ranking",index=False)
    downstream_summary.to_excel(writer,sheet_name="Snapshot_IV",index=False)
    downstream_detail.to_excel(writer,sheet_name="Segment_Detail",index=False)
    downstream_mapping.to_excel(writer,sheet_name="Cutoffs_Category_Map",index=False)
    cross_all=[]
    for v in ranking["variable"]:
        x=detect_crossovers(downstream_detail,v)
        if not x.empty:
            x.insert(0,"variable",v)
            cross_all.append(x)
    if cross_all:
        pd.concat(cross_all,ignore_index=True).to_excel(writer,sheet_name="Crossovers",index=False)
    homogeneity_rows=[]
    for v in ranking["variable"]:
        vd=downstream_detail[downstream_detail["variable"]==v]
        overall_test=homogeneity_chi_square(vd)
        if overall_test is not None:
            homogeneity_rows.append({"variable":v,"scope":"Overall pooled","snapshot":"All",**{k:overall_test[k] for k in ["chi_square","p_value","degrees_freedom","segments_tested","observations","minimum_expected_count","expected_below_5_cells"]}})
        for snap in sorted(vd["snapshot"].dropna().unique(),key=str):
            snap_test=homogeneity_chi_square(vd,snapshot_value=snap)
            if snap_test is not None:
                homogeneity_rows.append({"variable":v,"scope":"Snapshot-wise","snapshot":snap,**{k:snap_test[k] for k in ["chi_square","p_value","degrees_freedom","segments_tested","observations","minimum_expected_count","expected_below_5_cells"]}})
    if homogeneity_rows:
        pd.DataFrame(homogeneity_rows).to_excel(writer,sheet_name="ChiSquare_Tests",index=False)
st.download_button("Download Excel report",data=output.getvalue(),file_name="portfolio_segmentation_results.xlsx",
                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",type="primary")
st.caption("Includes IV ranking, snapshot IV, segment metrics, cut-off mappings and any crossover events.")

st.markdown("---")
st.caption("Portfolio Segmentation Studio · Credit risk analytics")
