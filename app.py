import io
import html
import json
import math
import re
import tempfile
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.tree import DecisionTreeClassifier
from scipy.stats import chi2_contingency, chi2

st.set_page_config(
    page_title="Portfolio Segmentation Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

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


def apply_optional_input_filters(df):
    """
    Optional pre-analysis filtering widget rendered immediately after file upload.
    Allows multi-column value/range selection plus an optional pandas query string,
    and returns (filtered_df, filter_signature_tuple).
    """
    raw_count = len(df)
    with st.expander("Optional input data filtering (slice population before analysis)", expanded=False):
        enable_filter = st.toggle(
            "Enable input data filter",
            value=False,
            key="enable_input_data_filter",
            help="Filter observations by column values, numeric ranges, or a custom query expression before running segmentation."
        )
        if not enable_filter:
            return df, ("no_filter",)

        st.caption("Select one or more columns to restrict the input population, or enter a custom pandas query expression below.")
        filter_cols = st.multiselect(
            "Columns to filter on",
            options=list(df.columns),
            default=[],
            key="input_filter_columns"
        )

        filtered = df.copy()
        filter_specs = []
        MISSING_TOKEN = "<Missing / NaN>"

        if filter_cols:
            for idx in range(0, len(filter_cols), 2):
                row_cols = st.columns(2)
                for j, col in enumerate(filter_cols[idx:idx + 2]):
                    with row_cols[j]:
                        s = filtered[col]
                        if pd.api.types.is_numeric_dtype(s) and s.nunique(dropna=True) > 15:
                            non_na = pd.to_numeric(s, errors="coerce").dropna()
                            if non_na.empty:
                                st.info(f"`{col}` contains only missing values.")
                                continue
                            c_min, c_max = float(non_na.min()), float(non_na.max())
                            if c_min < c_max:
                                sel_range = st.slider(
                                    f"{col} range",
                                    min_value=c_min,
                                    max_value=c_max,
                                    value=(c_min, c_max),
                                    key=f"in_flt_num_{col}"
                                )
                                keep_na = True
                                if s.isna().any():
                                    keep_na = st.checkbox(
                                        f"Include missing values in `{col}`",
                                        value=True,
                                        key=f"in_flt_na_{col}"
                                    )
                                num_s = pd.to_numeric(filtered[col], errors="coerce")
                                mask = num_s.between(sel_range[0], sel_range[1], inclusive="both")
                                if keep_na:
                                    mask = mask | num_s.isna()
                                filtered = filtered[mask]
                                filter_specs.append((col, "range", sel_range[0], sel_range[1], keep_na))
                            else:
                                st.caption(f"`{col}` has a single value ({c_min}).")
                        else:
                            has_na = bool(s.isna().any())
                            unique_vals = sorted(s.dropna().astype(str).unique().tolist())
                            options = ([MISSING_TOKEN] if has_na else []) + unique_vals
                            if len(options) > 500:
                                st.warning(f"`{col}` has {len(options):,} unique values. Use the custom query box below to filter high-cardinality fields.")
                                continue
                            chosen = st.multiselect(
                                f"{col} values",
                                options=options,
                                default=options,
                                key=f"in_flt_cat_{col}"
                            )
                            include_missing = MISSING_TOKEN in chosen
                            allowed_str = {v for v in chosen if v != MISSING_TOKEN}
                            mask = filtered[col].dropna().astype(str).isin(allowed_str)
                            full_mask = pd.Series(False, index=filtered.index)
                            full_mask.loc[mask.index] = mask
                            if include_missing:
                                full_mask = full_mask | filtered[col].isna()
                            filtered = filtered[full_mask]
                            filter_specs.append((col, "in", tuple(sorted(chosen))))

        custom_query = st.text_input(
            "Custom query expression (optional, pandas syntax)",
            value="",
            placeholder="e.g. age >= 21 and dpd <= 90 and region != 'North'",
            key="input_filter_custom_query",
            help="Uses DataFrame.query(). Backtick column names with spaces, e.g. `Annual Income` > 50000."
        )
        if custom_query.strip():
            try:
                filtered = filtered.query(custom_query.strip())
                filter_specs.append(("__query__", custom_query.strip()))
            except Exception as exc:
                st.error(f"Invalid query expression: {exc}")
                st.stop()

        retained_count = len(filtered)
        removed_count = raw_count - retained_count
        retained_pct = (retained_count / raw_count * 100.0) if raw_count else 0.0

        fc1, fc2, fc3 = st.columns(3)
        fc1.metric("Filtered Observations", f"{retained_count:,}")
        fc2.metric("Excluded Observations", f"{removed_count:,}")
        fc3.metric("Population Retained", f"{retained_pct:.1f}%")

        if filtered.empty:
            st.error("The active input data filters excluded all observations. Relax your filter criteria to proceed.")
            st.stop()

        return filtered.reset_index(drop=True), ("filtered", tuple(filter_specs))


def safe_binary_target(series, default_value=None):
    """Return 0/1 target where 1 means default. Also return chosen default label."""
    vals = list(pd.Series(series.dropna().unique()).tolist())
    if len(vals) != 2:
        raise ValueError(f"Default indicator must have exactly 2 non-null classes; found {len(vals)}: {vals[:10]}")
    if default_value is None:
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


def auc_gini_from_counts(counts, defaults):
    """
    Exact binned ROC-AUC and Gini (2*AUC - 1) when each segment is scored by its ODR.
    Ties in segment ODR are pooled so tied segments receive midpoint trapezoidal credit.
    """
    cnt = np.asarray(counts, dtype=float)
    bad = np.asarray(defaults, dtype=float)
    valid = cnt > 0
    cnt = cnt[valid]
    bad = bad[valid]
    good = cnt - bad

    total_good = float(good.sum())
    total_bad = float(bad.sum())
    if len(cnt) < 2 or total_good <= 0 or total_bad <= 0:
        return np.nan, np.nan

    odr = bad / cnt
    df_bins = pd.DataFrame({"odr": np.round(odr, 12), "good": good, "bad": bad})
    df_bins = df_bins.groupby("odr", as_index=False)[["good", "bad"]].sum().sort_values("odr", ascending=True)

    g_arr = df_bins["good"].to_numpy()
    b_arr = df_bins["bad"].to_numpy()

    cum_bad_below = np.cumsum(b_arr)
    bad_above = total_bad - cum_bad_below

    auc = float(np.sum(g_arr * (0.5 * b_arr + bad_above)) / (total_good * total_bad))
    gini = 2.0 * auc - 1.0
    return auc, gini


def iv_strength_badge(iv_val):
    """Standard credit risk IV predictive power classification."""
    if pd.isna(iv_val):
        return "N/A", "badge-neutral"
    if iv_val < 0.02:
        return "Unpredictive (<0.02)", "badge-neutral"
    if iv_val < 0.10:
        return "Weak (0.02–0.10)", "badge-amber"
    if iv_val < 0.30:
        return "Medium (0.10–0.30)", "badge-blue"
    if iv_val <= 0.50:
        return "Strong (0.30–0.50)", "badge-teal"
    return "Suspicious / Very Strong (>0.50)", "badge-red"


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
    """
    Fit ONE CART decision tree across ALL selected snapshots at once to obtain a single
    set of cut-offs / category groups, producing ONE global IV, AUC, and Gini for the
    leaderboard, and then evaluate those unified cuts across each snapshot for monitoring.
    """
    pooled = df[df[snapshot_col].notna() & df[target_col].notna()].copy()
    if pooled.empty:
        return None, [], [], []

    pooled["__bad"] = (pooled[target_col] == default_value).astype(int)
    nonmissing_all = pooled[pooled[variable].notna()].copy()
    if nonmissing_all.empty:
        return None, [], [], []

    min_n = max(int(min_leaf), 2)
    cuts = []
    cat_map = {}

    if kind == "continuous":
        vals_all = pd.to_numeric(nonmissing_all[variable], errors="coerce")
        valid_mask = vals_all.notna()
        nonmissing_all = nonmissing_all.loc[valid_mask].copy()
        vals_all = vals_all.loc[valid_mask].astype(float)
        if len(nonmissing_all) < 2 * min_n or vals_all.nunique() < 2:
            return None, [], [], []

        labels_all, cuts, _ = recursive_numeric_bins(
            vals_all.to_numpy(), nonmissing_all["__bad"].to_numpy(), n_segments, min_n
        )
        nonmissing_all["__segment"] = labels_all
    else:
        nonmissing_all[variable] = nonmissing_all[variable].astype(str)
        if nonmissing_all[variable].nunique() < 2 or len(nonmissing_all) < 2 * min_n:
            return None, [], [], []

        labels_all, cat_map, _ = recursive_category_bins(
            nonmissing_all[variable].to_numpy(), nonmissing_all["__bad"].to_numpy(), n_segments, min_n
        )
        nonmissing_all["__segment"] = labels_all

    # Compute ONE pooled global IV, AUC, and Gini across all snapshots combined
    missing_all = pooled[pooled[variable].isna()].copy()
    if len(missing_all):
        missing_all["__segment"] = "Missing"
        combined_all = pd.concat([nonmissing_all, missing_all], ignore_index=True)
    else:
        combined_all = nonmissing_all

    global_iv, _ = iv_from_bins(combined_all, "__segment")
    g_counts, g_bads = [], []
    for _, g in combined_all.groupby("__segment", dropna=False):
        g_counts.append(len(g))
        g_bads.append(int(g["__bad"].sum()))
    global_auc, global_gini = auc_gini_from_counts(g_counts, g_bads)

    snapshots = sorted(pooled[snapshot_col].dropna().unique(), key=lambda z: str(z))
    global_row = {
        "variable": variable,
        "type": kind,
        "iv": global_iv,
        "auc": global_auc,
        "gini": global_gini,
        "segments": int(combined_all["__segment"].nunique()),
        "snapshots_processed": len(snapshots),
        "population": int(len(combined_all)),
        "defaults": int(combined_all["__bad"].sum())
    }

    rows, detail_rows, mapping_rows = [], [], []
    edges = [-np.inf] + list(cuts) + [np.inf]
    bin_labels = [f"S{i}" for i in range(1, len(edges))]

    for snap in snapshots:
        part = pooled[pooled[snapshot_col] == snap].copy()
        nonmissing = part[part[variable].notna()].copy()

        if kind == "continuous":
            vals = pd.to_numeric(nonmissing[variable], errors="coerce")
            valid = vals.notna()
            nonmissing = nonmissing.loc[valid].copy()
            vals = vals.loc[valid].astype(float)
            if not nonmissing.empty:
                nonmissing["__segment"] = pd.cut(
                    vals, bins=edges, labels=bin_labels, include_lowest=True
                ).astype(str)
            for i, cut in enumerate(cuts, start=1):
                mapping_rows.append({
                    "variable": variable, "snapshot": snap,
                    "segment": f"S{i}|S{i+1}", "cutoff": cut
                })
        else:
            if not nonmissing.empty:
                nonmissing[variable] = nonmissing[variable].astype(str)
                nonmissing["__segment"] = nonmissing[variable].map(cat_map).fillna("S1")
            for cat, seg in cat_map.items():
                mapping_rows.append({
                    "variable": variable, "snapshot": snap,
                    "category": cat, "segment": seg
                })

        missing = part[part[variable].isna()].copy()
        if len(missing):
            missing["__segment"] = "Missing"
            combined = pd.concat([nonmissing, missing], ignore_index=True) if not nonmissing.empty else missing
        else:
            combined = nonmissing

        if combined.empty:
            continue

        iv, iv_table = iv_from_bins(combined, "__segment")
        total_n = len(combined)
        total_bad = int(combined["__bad"].sum())

        seg_counts, seg_bads = [], []
        for seg, g in combined.groupby("__segment", dropna=False):
            n = len(g)
            bad = int(g["__bad"].sum())
            seg_counts.append(n)
            seg_bads.append(bad)
            detail_rows.append({
                "variable": variable, "snapshot": snap, "segment": str(seg),
                "count": n, "defaults": bad, "odr": bad / n if n else np.nan,
                "population_share": n / total_n if total_n else np.nan,
                "iv_contribution": float(iv_table.loc[iv_table["__segment"] == seg, "iv"].iloc[0])
                    if not iv_table.empty and (iv_table["__segment"] == seg).any() else 0.0
            })

        snap_auc, snap_gini = auc_gini_from_counts(seg_counts, seg_bads)
        rows.append({
            "variable": variable, "type": kind, "snapshot": snap,
            "iv": iv, "auc": snap_auc, "gini": snap_gini,
            "segments": int(combined["__segment"].nunique()),
            "population": total_n, "defaults": total_bad
        })

    return global_row, rows, detail_rows, mapping_rows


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
        edges = [-np.inf] + cuts + [np.inf]
        labels = [f"S{i}" for i in range(1, len(edges))]
        nonmissing["__segment"] = pd.cut(vals, bins=edges, labels=labels, include_lowest=True).astype(str)
        counts = nonmissing.groupby("__segment", observed=False).size()
        empty_bins = [lab for lab in labels if counts.get(lab, 0) == 0]
        if empty_bins:
            raise ValueError(f"These manual intervals contain no observations: {', '.join(empty_bins)}. Adjust the cut-offs.")
        for i, cut in enumerate(cuts, start=1):
            mapping_rows.append({"variable": variable, "snapshot": snapshot_value,
                                 "segment": f"S{i} upper boundary", "cutoff": cut})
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
            mapping_rows.append({"variable": variable, "snapshot": snapshot_value,
                                 "category": cat, "segment": seg})

    missing = part[part[variable].isna()].copy()
    if len(missing):
        missing["__segment"] = "Missing" if missing_target == "Keep separate" else missing_target
    combined = pd.concat([nonmissing, missing], ignore_index=True)
    if combined.empty:
        raise ValueError("No usable observations were found.")
    iv, iv_table = iv_from_bins(combined, "__segment")
    total_n = len(combined)
    total_bad = int(combined["__bad"].sum())

    detail_rows = []
    seg_counts, seg_bads = [], []
    for seg, group in combined.groupby("__segment", dropna=False):
        n_obs = len(group)
        bad = int(group["__bad"].sum())
        seg_counts.append(n_obs)
        seg_bads.append(bad)
        contrib = iv_table.loc[iv_table["__segment"] == seg, "iv"]
        detail_rows.append({"variable": variable, "snapshot": snapshot_value, "segment": str(seg),
                            "count": n_obs, "defaults": bad, "odr": bad / n_obs if n_obs else np.nan,
                            "population_share": n_obs / total_n if total_n else np.nan,
                            "iv_contribution": float(contrib.iloc[0]) if len(contrib) else 0.0})

    snap_auc, snap_gini = auc_gini_from_counts(seg_counts, seg_bads)
    summary_row = {"variable": variable, "type": kind, "snapshot": snapshot_value,
                   "iv": iv, "auc": snap_auc, "gini": snap_gini,
                   "segments": int(combined["__segment"].nunique()),
                   "population": total_n, "defaults": total_bad}

    if len(missing):
        mapping_rows.append({"variable": variable, "snapshot": snapshot_value,
                             "category": "<Missing values>",
                             "segment": "Missing" if missing_target == "Keep separate" else missing_target})
    return summary_row, detail_rows, mapping_rows


def fit_single_snapshot_rules(df, variable, kind, target_col, snapshot_col, ref_snapshot,
                              n_segments, min_leaf, default_value, all_categories=None):
    """Fit a CART tree exclusively on one baseline snapshot and extract its cut-offs / category groups."""
    part = df[(df[snapshot_col] == ref_snapshot) & df[target_col].notna()].copy()
    if part.empty:
        raise ValueError(f"No records found for reference snapshot '{ref_snapshot}'.")
    part["__bad"] = (part[target_col] == default_value).astype(int)
    nonmissing = part[part[variable].notna()].copy()
    min_n = max(int(min_leaf), 2)

    if kind == "continuous":
        vals = pd.to_numeric(nonmissing[variable], errors="coerce")
        valid = vals.notna()
        nonmissing = nonmissing.loc[valid].copy()
        vals = vals.loc[valid].astype(float)
        if len(nonmissing) < 2 * min_n or vals.nunique() < 2:
            raise ValueError(f"Insufficient numeric observations in '{ref_snapshot}' to fit CART splits.")
        _, cuts, _ = recursive_numeric_bins(vals.to_numpy(), nonmissing["__bad"].to_numpy(), n_segments, min_n)
        return cuts, None, []
    else:
        nonmissing[variable] = nonmissing[variable].astype(str)
        if nonmissing[variable].nunique() < 2 or len(nonmissing) < 2 * min_n:
            raise ValueError(f"Insufficient categorical observations in '{ref_snapshot}' to fit CART splits.")
        _, cat_map, _ = recursive_category_bins(
            nonmissing[variable].to_numpy(), nonmissing["__bad"].to_numpy(), n_segments, min_n
        )
        all_cats = sorted(set(str(c) for c in (all_categories or [])).union(cat_map.keys()))
        unseen_cats = [c for c in all_cats if c not in cat_map]
        default_seg = sorted(cat_map.values())[0] if cat_map else "S1"
        rows = [{"category": cat, "segment": cat_map.get(cat, default_seg)} for cat in all_cats]
        return None, pd.DataFrame(rows), unseen_cats


def build_segment_band_lookup(mapping_df, variable, kind):
    """
    Build human-readable cutoff interval or category band definitions per (snapshot, segment)
    and a representative band string per segment.
    """
    by_snap_seg = {}
    overall_by_seg = {}
    if mapping_df is None or mapping_df.empty:
        return by_snap_seg, overall_by_seg

    sub = mapping_df[mapping_df["variable"] == variable].copy()
    if sub.empty:
        return by_snap_seg, overall_by_seg

    if kind == "continuous" and "cutoff" in sub.columns:
        for snap, grp in sub.groupby("snapshot", dropna=False):
            cuts = sorted(pd.to_numeric(grp["cutoff"], errors="coerce").dropna().unique().tolist())
            n_bins = len(cuts) + 1
            for i in range(1, n_bins + 1):
                seg_name = f"S{i}"
                low_str = "-∞" if i == 1 else f"{cuts[i - 2]:.6g}"
                high_str = "+∞" if i == n_bins else f"{cuts[i - 1]:.6g}"
                band_str = f"({low_str}, {high_str}]" if i < n_bins else f"({low_str}, +∞)"
                by_snap_seg[(snap, seg_name)] = band_str
                overall_by_seg.setdefault(seg_name, band_str)
    elif "category" in sub.columns:
        valid = sub[sub["category"].notna() & (sub["category"] != "<Missing values>")]
        for (snap, seg), grp in valid.groupby(["snapshot", "segment"], dropna=False):
            cats = sorted(grp["category"].astype(str).unique().tolist())
            band_str = "[" + ", ".join(cats) + "]"
            by_snap_seg[(snap, str(seg))] = band_str
            overall_by_seg.setdefault(str(seg), band_str)

    return by_snap_seg, overall_by_seg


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
    """Pearson chi-square test of default-rate heterogeneity across segments."""
    d = detail_for_variable.copy()
    if snapshot_value is not None:
        d = d[d["snapshot"] == snapshot_value]
    if d.empty:
        return None
    grouped = d.groupby("segment", as_index=True)[["count", "defaults"]].sum()
    grouped["goods"] = grouped["count"] - grouped["defaults"]
    grouped = grouped[(grouped["defaults"] >= 0) & (grouped["goods"] >= 0)]
    grouped = grouped[(grouped["defaults"] + grouped["goods"]) > 0]
    if len(grouped) < 2 or grouped["defaults"].sum() == 0 or grouped["goods"].sum() == 0:
        return None
    table = grouped[["goods", "defaults"]].to_numpy(dtype=float)
    chi2_stat, p_value, dof, expected = chi2_contingency(table, correction=False)
    return {
        "chi_square": float(chi2_stat),
        "p_value": float(p_value),
        "degrees_freedom": int(dof),
        "segments_tested": int(len(grouped)),
        "observations": int(table.sum()),
        "minimum_expected_count": float(expected.min()),
        "expected_below_5_cells": int((expected < 5).sum()),
        "total_cells": int(expected.size),
        "contingency": grouped.reset_index()
    }


def compute_consecutive_segment_ratios(detail_for_variable, mapping_df=None, variable=None, kind="continuous"):
    """
    Calculate snapshot-by-snapshot relative ODR ratios between consecutive ordered
    non-missing segments oriented as Higher-ODR / Lower-ODR (e.g. if S1 > S2, computes S1 / S2;
    if S2 > S1, computes S2 / S1), enriched with segment cutoff/category band information.
    """
    if detail_for_variable.empty:
        return pd.DataFrame(), pd.DataFrame()

    by_snap_seg, overall_by_seg = build_segment_band_lookup(mapping_df, variable, kind)

    d = detail_for_variable.copy()
    d["segment_str"] = d["segment"].astype(str)
    non_missing = [s for s in d["segment_str"].unique() if s != "Missing"]
    ordered_segs = sorted(
        non_missing,
        key=lambda x: (0, int(x[1:])) if x.startswith("S") and x[1:].isdigit() else (1, x)
    )
    if len(ordered_segs) < 2:
        return pd.DataFrame(), pd.DataFrame()

    piv = d.pivot_table(index="snapshot", columns="segment_str", values="odr", aggfunc="mean")
    piv = piv.sort_index(key=lambda idx: idx.astype(str))

    ratio_records = []
    pair_meta = []
    for seg_a, seg_b in zip(ordered_segs[:-1], ordered_segs[1:]):
        if seg_a not in piv.columns or seg_b not in piv.columns:
            continue
        mean_a = float(piv[seg_a].dropna().mean()) if not piv[seg_a].dropna().empty else 0.0
        mean_b = float(piv[seg_b].dropna().mean()) if not piv[seg_b].dropna().empty else 0.0

        if mean_a >= mean_b:
            num_seg, den_seg = seg_a, seg_b
        else:
            num_seg, den_seg = seg_b, seg_a

        pair_label = f"{num_seg} / {den_seg}"
        num_band_overall = overall_by_seg.get(num_seg, "—")
        den_band_overall = overall_by_seg.get(den_seg, "—")
        pair_meta.append((pair_label, num_seg, den_seg, num_band_overall, den_band_overall))

        for snap, row in piv.iterrows():
            odr_num = row[num_seg]
            odr_den = row[den_seg]
            if pd.notna(odr_num) and pd.notna(odr_den):
                ratio_val = (float(odr_num) / float(odr_den)) if float(odr_den) > 0 else np.nan
                diff_pp = (float(odr_num) - float(odr_den)) * 100.0
                ratio_records.append({
                    "snapshot": snap,
                    "snapshot_label": str(snap),
                    "segment_ratio_pair": pair_label,
                    "numerator_segment": num_seg,
                    "denominator_segment": den_seg,
                    "numerator_band": by_snap_seg.get((snap, num_seg), num_band_overall),
                    "denominator_band": by_snap_seg.get((snap, den_seg), den_band_overall),
                    "numerator_odr_pct": float(odr_num) * 100.0,
                    "denominator_odr_pct": float(odr_den) * 100.0,
                    "odr_ratio": ratio_val,
                    "odr_diff_pp": diff_pp
                })

    ratio_df = pd.DataFrame(ratio_records)
    if ratio_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    summary_rows = []
    for pair_label, num_seg, den_seg, num_band_overall, den_band_overall in pair_meta:
        sub_p = ratio_df[ratio_df["segment_ratio_pair"] == pair_label]["odr_ratio"].dropna()
        if sub_p.empty:
            continue
        mean_val = float(sub_p.mean())
        min_val = float(sub_p.min())
        max_val = float(sub_p.max())
        std_val = float(sub_p.std(ddof=1)) if len(sub_p) > 1 else 0.0
        cv_val = (std_val / abs(mean_val)) if abs(mean_val) > 1e-9 else np.nan
        above_parity = int((sub_p > 1.0).sum())
        summary_rows.append({
            "segment_ratio_pair": pair_label,
            "numerator_segment": num_seg,
            "numerator_band": num_band_overall,
            "denominator_segment": den_seg,
            "denominator_band": den_band_overall,
            "snapshots": int(len(sub_p)),
            "mean_ratio": mean_val,
            "min_ratio": min_val,
            "max_ratio": max_val,
            "std_dev": std_val,
            "cv": cv_val,
            "snapshots_above_1x": f"{above_parity}/{len(sub_p)}"
        })

    return ratio_df, pd.DataFrame(summary_rows)


def compute_hhi_over_snapshots(detail_for_variable):
    """
    Calculate Herfindahl-Hirschman Index (HHI) and Normalized HHI on segment
    population shares for each snapshot and for the pooled portfolio.
    Returns (snapshot_hhi_df, overall_hhi_dict).
    """
    if detail_for_variable is None or detail_for_variable.empty:
        return pd.DataFrame(), None

    d = detail_for_variable.copy()
    records = []
    for snap, grp in d.groupby("snapshot", dropna=True):
        seg_counts = grp.groupby("segment", dropna=False)["count"].sum()
        seg_counts = seg_counts[seg_counts > 0]
        total_n = float(seg_counts.sum())
        k = int(len(seg_counts))
        if total_n <= 0 or k == 0:
            continue
        shares = seg_counts.to_numpy(dtype=float) / total_n
        hhi = float(np.sum(shares ** 2))
        hhi_10000 = hhi * 10000.0
        norm_hhi = float((hhi - (1.0 / k)) / (1.0 - (1.0 / k))) if k > 1 else np.nan
        records.append({
            "snapshot": snap,
            "snapshot_label": str(snap),
            "segments": k,
            "population": int(total_n),
            "hhi": hhi,
            "hhi_10000": hhi_10000,
            "normalized_hhi": norm_hhi
        })

    hhi_df = pd.DataFrame(records)
    if not hhi_df.empty:
        hhi_df = hhi_df.sort_values("snapshot", key=lambda col: col.astype(str)).reset_index(drop=True)

    pooled_counts = d.groupby("segment", dropna=False)["count"].sum()
    pooled_counts = pooled_counts[pooled_counts > 0]
    pooled_n = float(pooled_counts.sum())
    pooled_k = int(len(pooled_counts))
    overall_hhi = None
    if pooled_n > 0 and pooled_k > 0:
        p_shares = pooled_counts.to_numpy(dtype=float) / pooled_n
        p_hhi = float(np.sum(p_shares ** 2))
        overall_hhi = {
            "segments": pooled_k,
            "population": int(pooled_n),
            "hhi": p_hhi,
            "hhi_10000": p_hhi * 10000.0,
            "normalized_hhi": float((p_hhi - (1.0 / pooled_k)) / (1.0 - (1.0 / pooled_k))) if pooled_k > 1 else np.nan
        }

    return hhi_df, overall_hhi


def compute_psi_over_snapshots(detail_for_variable, base_snapshot=None, eps=1e-4):
    """
    Calculate Population Stability Index (PSI) for every snapshot against a chosen
    baseline snapshot (defaults to the last snapshot in sorted order).
    Returns (psi_summary_df, psi_segment_detail_df, resolved_base_snapshot).
    """
    if detail_for_variable is None or detail_for_variable.empty:
        return pd.DataFrame(), pd.DataFrame(), None

    d = detail_for_variable.copy()
    snaps = sorted(d["snapshot"].dropna().unique(), key=str)
    if len(snaps) < 2:
        return pd.DataFrame(), pd.DataFrame(), snaps[0] if snaps else None

    if base_snapshot is None or base_snapshot not in snaps:
        base_snapshot = snaps[-1]  # Default to last snapshot

    piv = d.pivot_table(index="snapshot", columns="segment", values="count", aggfunc="sum", fill_value=0.0)
    piv = piv.reindex(snaps)
    row_totals = piv.sum(axis=1)
    shares = piv.div(row_totals.replace(0, np.nan), axis=0).fillna(0.0)

    base_shares = shares.loc[base_snapshot]
    summary_rows = []
    detail_rows = []

    for snap in snaps:
        curr_shares = shares.loc[snap]
        snap_psi = 0.0
        for seg in shares.columns:
            p_base = float(base_shares[seg])
            p_curr = float(curr_shares[seg])
            p_b_adj = max(p_base, eps)
            p_c_adj = max(p_curr, eps)
            contrib = 0.0 if snap == base_snapshot else (p_c_adj - p_b_adj) * math.log(p_c_adj / p_b_adj)
            snap_psi += contrib
            detail_rows.append({
                "snapshot": snap,
                "base_snapshot": base_snapshot,
                "segment": str(seg),
                "base_share": p_base,
                "snapshot_share": p_curr,
                "share_diff_pp": (p_curr - p_base) * 100.0,
                "psi_contribution": contrib
            })

        if snap == base_snapshot:
            status = "Baseline"
        elif snap_psi < 0.10:
            status = "Stable (<0.10)"
        elif snap_psi < 0.25:
            status = "Moderate Shift (0.10–0.25)"
        else:
            status = "Significant Shift (≥0.25)"

        summary_rows.append({
            "snapshot": snap,
            "snapshot_label": str(snap),
            "base_snapshot": base_snapshot,
            "population": int(row_totals.loc[snap]),
            "psi": float(snap_psi),
            "status": status
        })

    return pd.DataFrame(summary_rows), pd.DataFrame(detail_rows), base_snapshot


# --------------------------- Institutional UI Theme & Helpers ---------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

:root {
  --navy-950: #0B1324;
  --navy-900: #0F172A;
  --navy-800: #1E293B;
  --cobalt-600: #1D4ED8;
  --cobalt-500: #2563EB;
  --cobalt-50: #EFF6FF;
  --teal-600: #0D9488;
  --teal-50: #F0FDFA;
  --amber-600: #D97706;
  --amber-50: #FFFBEB;
  --red-600: #DC2626;
  --red-50: #FEF2F2;
  --ink: #1E293B;
  --muted: #64748B;
  --border: #E2E8F0;
  --surface: #FFFFFF;
  --canvas: #F8FAFC;
}

html, body, [class*="css"], [data-testid="stApp"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  color: var(--ink);
  -webkit-font-smoothing: antialiased;
}

[data-testid="stAppViewContainer"] {
  background: var(--canvas);
}

[data-testid="stHeader"] {
  background: rgba(248, 250, 252, 0.85);
  backdrop-filter: blur(8px);
}

.block-container {
  padding-top: 1.5rem;
  padding-bottom: 4rem;
  max-width: 1520px;
}

h1, h2, h3, h4 {
  font-family: 'Plus Jakarta Sans', sans-serif;
  letter-spacing: -0.025em;
  color: var(--navy-900);
}

/* Executive Hero Banner */
.hero {
  position: relative;
  overflow: hidden;
  background: linear-gradient(120deg, #0B1324 0%, #162544 55%, #1E3A8A 100%);
  padding: 28px 34px;
  border: 1px solid rgba(255, 255, 255, 0.1);
  border-radius: 16px;
  color: #FFFFFF;
  margin: 4px 0 24px;
  box-shadow: 0 12px 30px -8px rgba(15, 23, 42, 0.22);
}
.hero::before {
  content: "";
  position: absolute;
  inset: 0;
  background-image: radial-gradient(rgba(255, 255, 255, 0.08) 1px, transparent 1px);
  background-size: 20px 20px;
  opacity: 0.45;
  pointer-events: none;
}
.hero::after {
  content: "";
  position: absolute;
  width: 360px;
  height: 360px;
  right: -110px;
  top: -180px;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(59, 130, 246, 0.28) 0%, transparent 70%);
  pointer-events: none;
}
.hero-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 10px;
  position: relative;
  z-index: 1;
}
.eyebrow {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  font-weight: 600;
  color: #93C5FD;
  display: inline-flex;
  align-items: center;
  gap: 8px;
}
.eyebrow-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #34D399;
  box-shadow: 0 0 0 3px rgba(52, 211, 153, 0.25);
}
.hero-chip {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  color: #CBD5E1;
  background: rgba(255, 255, 255, 0.08);
  border: 1px solid rgba(255, 255, 255, 0.14);
  padding: 4px 10px;
  border-radius: 999px;
}
.hero h1 {
  color: #FFFFFF !important;
  font-size: 2.05rem !important;
  font-weight: 800 !important;
  margin: 0 0 6px !important;
  position: relative;
  z-index: 1;
}
.hero p {
  color: #CBD5E1;
  margin: 0;
  font-size: 14.5px;
  max-width: 780px;
  line-height: 1.55;
  position: relative;
  z-index: 1;
}

/* Section Headers */
.section-header {
  display: flex;
  align-items: flex-start;
  gap: 12px;
  margin: 26px 0 14px;
  padding-bottom: 10px;
  border-bottom: 1px solid var(--border);
}
.section-marker {
  flex: 0 0 30px;
  height: 30px;
  display: flex;
  align-items: center;
  justify-content: center;
  border-radius: 8px;
  background: var(--cobalt-50);
  border: 1px solid #BFDBFE;
  color: var(--cobalt-600);
  font-family: 'JetBrains Mono', monospace;
  font-size: 12px;
  font-weight: 700;
}
.section-title {
  color: var(--navy-900);
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 18.5px;
  line-height: 1.25;
  font-weight: 700;
  letter-spacing: -0.02em;
}
.section-desc {
  color: var(--muted);
  margin-top: 3px;
  font-size: 13px;
  line-height: 1.45;
}

/* Metric Cards with Tabular Numbers */
[data-testid="stMetric"] {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px 16px;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
  transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
[data-testid="stMetric"]:hover {
  border-color: #CBD5E1;
  box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
}
[data-testid="stMetricLabel"] {
  color: var(--muted);
  font-size: 11.5px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
[data-testid="stMetricValue"] {
  font-family: 'JetBrains Mono', monospace;
  color: var(--navy-900);
  font-size: 1.45rem !important;
  font-weight: 700;
  letter-spacing: -0.03em;
  font-variant-numeric: tabular-nums;
}

/* Status Badges */
.risk-badge {
  display: inline-flex;
  align-items: center;
  padding: 3px 10px;
  border-radius: 999px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 11.5px;
  font-weight: 600;
}
.badge-teal { background: var(--teal-50); color: var(--teal-600); border: 1px solid #99F6E4; }
.badge-blue { background: var(--cobalt-50); color: var(--cobalt-600); border: 1px solid #BFDBFE; }
.badge-amber { background: var(--amber-50); color: var(--amber-600); border: 1px solid #FDE68A; }
.badge-red { background: var(--red-50); color: var(--red-600); border: 1px solid #FECACA; }
.badge-neutral { background: #F1F5F9; color: #475569; border: 1px solid #CBD5E1; }

/* Active Variable Context Bar */
.context-ribbon {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  background: #FFFFFF;
  border: 1px solid #CBD5E1;
  border-left: 4px solid var(--cobalt-600);
  border-radius: 10px;
  padding: 11px 16px;
  margin: 8px 0 18px;
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
}
.context-ribbon-title {
  font-size: 13px;
  color: var(--muted);
}
.context-ribbon-title strong {
  font-family: 'JetBrains Mono', monospace;
  color: var(--navy-900);
  font-size: 14px;
}

/* Band Definition Pill Banner inside Per-Pair Cards */
.band-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  background: #F8FAFC;
  border: 1px solid #E2E8F0;
  border-radius: 8px;
  padding: 9px 13px;
  margin: 6px 0 12px;
  font-size: 12.5px;
}
.band-item {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}
.band-tag {
  font-family: 'JetBrains Mono', monospace;
  font-weight: 700;
  font-size: 11px;
  padding: 2px 7px;
  border-radius: 5px;
}
.band-num { background: #FEF2F2; color: #DC2626; border: 1px solid #FECACA; }
.band-den { background: #F0FDFA; color: #0D9488; border: 1px solid #99F6E4; }
.band-val {
  font-family: 'JetBrains Mono', monospace;
  color: #1E293B;
  font-size: 12px;
}

/* Reference Freeze Callout Box */
.freeze-banner {
  background: linear-gradient(135deg, #EFF6FF 0%, #F8FAFC 100%);
  border: 1px solid #BFDBFE;
  border-radius: 11px;
  padding: 14px 18px;
  margin-bottom: 14px;
}
.freeze-banner-title {
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-weight: 700;
  font-size: 14.5px;
  color: #1E3A8A;
  margin-bottom: 4px;
}
.freeze-banner-desc {
  font-size: 12.5px;
  color: #475569;
  margin: 0;
}

/* Sidebar & Left-Hand Analytical View Navigation */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0B1324 0%, #111C35 100%);
  border-right: 1px solid rgba(255, 255, 255, 0.08);
}
[data-testid="stSidebar"] * {
  color: #E2E8F0;
}
[data-testid="stSidebar"] [data-baseweb="select"] *,
[data-testid="stSidebar"] input {
  color: #0F172A !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
  color: #94A3B8;
}
.sidebar-brand {
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 19px;
  font-weight: 800;
  letter-spacing: -0.03em;
  margin: 6px 0 2px;
  color: #FFFFFF !important;
}
.sidebar-sub {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  color: #64748B !important;
  margin-bottom: 18px;
  padding-bottom: 14px;
  border-bottom: 1px solid rgba(255, 255, 255, 0.08);
}
[data-testid="stSidebar"] h4 {
  font-family: 'JetBrains Mono', monospace !important;
  color: #93C5FD !important;
  font-size: 10.5px !important;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  margin-top: 18px;
}
[data-testid="stSidebar"] [data-testid="stFileUploader"] {
  background: rgba(255, 255, 255, 0.04);
  border: 1px dashed rgba(148, 163, 184, 0.35);
  border-radius: 12px;
  padding: 10px;
}

/* Style Sidebar Radio as Analytical Navigation Menu */
[data-testid="stSidebar"] [data-testid="stRadio"] > div[role="radiogroup"] {
  gap: 6px;
}
[data-testid="stSidebar"] [data-testid="stRadio"] > div[role="radiogroup"] > label {
  background: rgba(255, 255, 255, 0.04);
  border: 1px solid rgba(255, 255, 255, 0.08);
  border-radius: 9px;
  padding: 9px 12px;
  margin: 0;
  width: 100%;
  transition: all 0.15s ease;
  cursor: pointer;
}
[data-testid="stSidebar"] [data-testid="stRadio"] > div[role="radiogroup"] > label:hover {
  background: rgba(37, 99, 235, 0.18);
  border-color: rgba(96, 165, 250, 0.45);
}
[data-testid="stSidebar"] [data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
  background: linear-gradient(135deg, #1D4ED8 0%, #2563EB 100%);
  border-color: #60A5FA;
  box-shadow: 0 4px 12px rgba(29, 78, 216, 0.35);
}
[data-testid="stSidebar"] [data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) p {
  color: #FFFFFF !important;
  font-weight: 700 !important;
}

/* Inputs, Buttons, Tables & Charts */
[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
[data-baseweb="textarea"] > div {
  border-radius: 9px !important;
  border-color: #CBD5E1 !important;
  background: #FFFFFF !important;
}
[data-testid="stMultiSelect"] [data-baseweb="tag"] {
  background: var(--cobalt-50);
  border: 1px solid #BFDBFE;
  border-radius: 6px;
  color: var(--cobalt-600);
}
.stButton > button, .stDownloadButton > button {
  border-radius: 9px !important;
  font-weight: 600 !important;
  min-height: 42px;
  transition: all 0.15s ease;
}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
  background: linear-gradient(135deg, #1D4ED8 0%, #2563EB 100%) !important;
  border: 0 !important;
  color: #FFFFFF !important;
  box-shadow: 0 4px 12px rgba(29, 78, 216, 0.22);
}
.stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {
  transform: translateY(-1px);
  box-shadow: 0 6px 16px rgba(29, 78, 216, 0.28);
}
[data-testid="stDataFrame"], [data-testid="stTable"] {
  border: 1px solid var(--border);
  border-radius: 11px;
  overflow: hidden;
  background: #FFFFFF;
}
[data-testid="stExpander"] {
  background: #FFFFFF;
  border: 1px solid var(--border);
  border-radius: 11px;
}
[data-testid="stPlotlyChart"] {
  background: #FFFFFF;
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 6px 6px 2px;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.02);
}

/* Empty State Onboarding Panel */
.onboarding-card {
  background: #FFFFFF;
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 26px 28px;
  margin-top: 8px;
  box-shadow: 0 4px 16px rgba(15, 23, 42, 0.03);
}
.onboarding-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 14px;
  margin-top: 18px;
}
.onboarding-step {
  background: var(--canvas);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 16px;
}
.onboarding-step-num {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  font-weight: 700;
  color: var(--cobalt-600);
  margin-bottom: 4px;
}
.onboarding-step-title {
  font-weight: 700;
  font-size: 13.5px;
  color: var(--navy-900);
  margin-bottom: 3px;
}
.onboarding-step-desc {
  font-size: 12.5px;
  color: var(--muted);
  line-height: 1.45;
}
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


SEGMENT_COLORS = [
    "#0D9488", "#2563EB", "#D97706", "#DC2626", "#7C3AED", "#475569",
    "#0284C7", "#DB2777", "#65A30D", "#B45309", "#0891B2", "#6B7280"
]


def segment_color_map(segment_names):
    ordered = sorted([str(x) for x in segment_names if str(x) != "Missing"],
                     key=lambda x: (0, int(x[1:])) if x.startswith("S") and x[1:].isdigit() else (1, x))
    colors = {name: SEGMENT_COLORS[i % len(SEGMENT_COLORS)] for i, name in enumerate(ordered)}
    colors["Missing"] = "#94A3B8"
    return colors


def styled_plot(fig, height=410):
    trace_names = [str(getattr(trace, "name", "")) for trace in fig.data]
    color_map = segment_color_map(trace_names)
    for trace in fig.data:
        trace_type = getattr(trace, "type", "")
        if trace_type == "heatmap":
            continue
        trace_name = str(getattr(trace, "name", ""))
        if trace_name in color_map:
            color = color_map[trace_name]
            if trace_type == "bar":
                trace.marker.color = color
            elif trace_type == "box":
                trace.marker.color = color
                trace.line.color = color
            else:
                if hasattr(trace, "line"):
                    trace.line.color = color
                if hasattr(trace, "marker"):
                    trace.marker.color = color
    is_heatmap = any(getattr(t, "type", "") == "heatmap" for t in fig.data)
    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(family="Inter, Arial, sans-serif", color="#1E293B", size=12),
        margin=dict(l=24, r=24, t=64, b=40),
        title=dict(font=dict(family="Plus Jakarta Sans, sans-serif", size=15.5, color="#0F172A"), x=0.015, xanchor="left"),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
            bgcolor="rgba(255,255,255,0.85)", font=dict(size=11.5)
        ),
        hovermode="closest" if is_heatmap else "x unified",
        hoverlabel=dict(bgcolor="#0F172A", font_size=12, font_family="JetBrains Mono, monospace", font_color="#F8FAFC"),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        xaxis=dict(showgrid=False, linecolor="#CBD5E1", tickfont=dict(size=11, color="#475569")),
        yaxis=dict(gridcolor="#F1F5F9", zeroline=False, tickfont=dict(size=11, color="#475569"))
    )
    st.plotly_chart(fig, use_container_width=True)


def build_auc_gini_figure(df_series, title_text, height=370):
    """Build dual-axis time-series chart of Segment ROC-AUC and Gini across snapshots."""
    plot_df = df_series.sort_values("snapshot", key=lambda col: col.astype(str)).copy()
    plot_df["snapshot_label"] = plot_df["snapshot"].astype(str)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=plot_df["snapshot_label"],
            y=plot_df["auc"],
            mode="lines+markers",
            name="ROC-AUC",
            line=dict(color="#1D4ED8", width=2.6),
            marker=dict(size=7, color="#1D4ED8"),
            hovertemplate="Snapshot: %{x}<br>AUC: %{y:.4f}<extra></extra>"
        ),
        secondary_y=False
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["snapshot_label"],
            y=plot_df["gini"],
            mode="lines+markers",
            name="Gini (2·AUC − 1)",
            line=dict(color="#0D9488", width=2.6, dash="dot"),
            marker=dict(size=7, symbol="diamond", color="#0D9488"),
            hovertemplate="Snapshot: %{x}<br>Gini: %{y:.4f}<extra></extra>"
        ),
        secondary_y=True
    )
    fig.add_hline(y=0.5, line_dash="dash", line_color="#CBD5E1", secondary_y=False)
    fig.update_layout(title=title_text)
    fig.update_xaxes(title_text="Snapshot")
    fig.update_yaxes(title_text="ROC-AUC", range=[0.45, 1.02], secondary_y=False, gridcolor="#F1F5F9")
    fig.update_yaxes(title_text="Gini Coefficient", range=[-0.10, 1.04], secondary_y=True, showgrid=False)
    styled_plot(fig, height)


def build_iv_gini_figure(df_series, title_text, height=380):
    """Build dual-axis time-series chart of Information Value (IV) and Gini across snapshots."""
    plot_df = df_series.sort_values("snapshot", key=lambda col: col.astype(str)).copy()
    plot_df["snapshot_label"] = plot_df["snapshot"].astype(str)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=plot_df["snapshot_label"],
            y=plot_df["iv"],
            mode="lines+markers",
            name="Information Value (IV)",
            line=dict(color="#1D4ED8", width=2.6),
            marker=dict(size=7, color="#1D4ED8"),
            hovertemplate="Snapshot: %{x}<br>IV: %{y:.4f}<extra></extra>"
        ),
        secondary_y=False
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["snapshot_label"],
            y=plot_df["gini"],
            mode="lines+markers",
            name="Gini Coefficient",
            line=dict(color="#0D9488", width=2.6, dash="dash"),
            marker=dict(size=7, symbol="diamond", color="#0D9488"),
            hovertemplate="Snapshot: %{x}<br>Gini: %{y:.4f}<extra></extra>"
        ),
        secondary_y=True
    )
    fig.update_layout(title=title_text)
    fig.update_xaxes(title_text="Snapshot")
    fig.update_yaxes(title_text="Information Value (IV)", rangemode="tozero", secondary_y=False, gridcolor="#F1F5F9")
    fig.update_yaxes(title_text="Gini Coefficient", range=[-0.05, 1.05], secondary_y=True, showgrid=False)
    styled_plot(fig, height)


def build_hhi_figure(hhi_df, title_text, height=380):
    """Build time-series chart of HHI and Normalized HHI across snapshots."""
    plot_df = hhi_df.sort_values("snapshot", key=lambda col: col.astype(str)).copy()
    plot_df["snapshot_label"] = plot_df["snapshot"].astype(str)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=plot_df["snapshot_label"],
            y=plot_df["hhi"],
            mode="lines+markers",
            name="HHI (0–1)",
            line=dict(color="#1D4ED8", width=2.6),
            marker=dict(size=7, color="#1D4ED8"),
            customdata=np.column_stack([plot_df["hhi_10000"], plot_df["segments"]]),
            hovertemplate=(
                "Snapshot: %{x}<br>HHI: %{y:.4f}<br>"
                "HHI (0–10,000): %{customdata[0]:,.1f}<br>"
                "Segments (K): %{customdata[1]}<extra></extra>"
            )
        )
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["snapshot_label"],
            y=plot_df["normalized_hhi"],
            mode="lines+markers",
            name="Normalized HHI (H*)",
            line=dict(color="#D97706", width=2.6, dash="dash"),
            marker=dict(size=7, symbol="diamond", color="#D97706"),
            hovertemplate="Snapshot: %{x}<br>Normalized HHI: %{y:.4f}<extra></extra>"
        )
    )
    fig.update_layout(
        title=title_text,
        xaxis_title="Snapshot",
        yaxis_title="Concentration Index (0–1)"
    )
    fig.update_yaxes(range=[0, 1.05])
    styled_plot(fig, height)


def build_psi_figure(psi_df, base_snapshot, title_text, height=380):
    """Build PSI time-series plot with standard 0.10 and 0.25 stability thresholds."""
    plot_df = psi_df.sort_values("snapshot", key=lambda col: col.astype(str)).copy()
    plot_df["snapshot_label"] = plot_df["snapshot"].astype(str)

    marker_colors = [
        "#64748B" if s == base_snapshot else (
            "#DC2626" if val >= 0.25 else ("#D97706" if val >= 0.10 else "#0D9488")
        )
        for s, val in zip(plot_df["snapshot"], plot_df["psi"])
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=plot_df["snapshot_label"],
            y=plot_df["psi"],
            mode="lines+markers",
            name="PSI vs. Baseline",
            line=dict(color="#1D4ED8", width=2.6),
            marker=dict(size=9, color=marker_colors, line=dict(width=1.5, color="#FFFFFF")),
            customdata=np.column_stack([plot_df["status"], plot_df["population"]]),
            hovertemplate=(
                "Snapshot: %{x}<br>"
                "PSI: %{y:.4f}<br>"
                "Status: %{customdata[0]}<br>"
                "Population: %{customdata[1]:,}<extra></extra>"
            )
        )
    )
    fig.add_hline(
        y=0.10, line_dash="dash", line_color="#D97706",
        annotation_text="0.10 (Moderate shift)", annotation_position="top left"
    )
    fig.add_hline(
        y=0.25, line_dash="dash", line_color="#DC2626",
        annotation_text="0.25 (Significant shift)", annotation_position="top left"
    )
    fig.update_layout(
        title=title_text,
        xaxis_title=f"Snapshot (Baseline: {base_snapshot})",
        yaxis_title="Population Stability Index (PSI)"
    )
    y_max = max(float(plot_df["psi"].max()) * 1.18, 0.30) if not plot_df.empty else 0.30
    fig.update_yaxes(range=[0, y_max])
    styled_plot(fig, height)


# --------------------------- Visual Report, Image, Deck & Findings Export ---------------------------

def apply_export_plot_theme(fig, height=410):
    """Apply the studio Plotly theme without rendering to Streamlit."""
    trace_names = [str(getattr(trace, "name", "")) for trace in fig.data]
    color_map = segment_color_map(trace_names)
    for trace in fig.data:
        trace_type = getattr(trace, "type", "")
        if trace_type == "heatmap":
            continue
        trace_name = str(getattr(trace, "name", ""))
        if trace_name in color_map:
            color = color_map[trace_name]
            if trace_type == "bar":
                trace.marker.color = color
            elif trace_type == "box":
                trace.marker.color = color
                trace.line.color = color
            else:
                if hasattr(trace, "line"):
                    trace.line.color = color
                if hasattr(trace, "marker"):
                    trace.marker.color = color
    is_heatmap = any(getattr(t, "type", "") == "heatmap" for t in fig.data)
    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(family="Inter, Arial, sans-serif", color="#1E293B", size=12),
        margin=dict(l=36, r=28, t=64, b=44),
        title=dict(font=dict(family="Plus Jakarta Sans, Arial, sans-serif", size=15.5, color="#0F172A"), x=0.015, xanchor="left"),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
            bgcolor="rgba(255,255,255,0.85)", font=dict(size=11.5)
        ),
        hovermode="closest" if is_heatmap else "x unified",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        xaxis=dict(showgrid=False, linecolor="#CBD5E1", tickfont=dict(size=11, color="#475569")),
        yaxis=dict(gridcolor="#F1F5F9", zeroline=False, tickfont=dict(size=11, color="#475569"))
    )
    return fig


def generate_executive_findings(
    variable, var_type, rule_mode, active_iv, active_auc, active_gini,
    manual_summary, segment_summary, share_data, overall_chi2,
    snap_tests, cross_df, ratio_summary_df, hhi_df=None, overall_hhi=None,
    psi_df=None, psi_base_snapshot=None
):
    """Generate structured, data-driven credit risk governance findings."""
    findings = []
    iv_band, _ = iv_strength_badge(active_iv)

    # 1. Discriminatory Power
    auc_txt = f"{active_auc:.4f}" if pd.notna(active_auc) else "N/A"
    gini_txt = f"{active_gini:.4f}" if pd.notna(active_gini) else "N/A"
    iv_series = manual_summary["iv"].dropna() if not manual_summary.empty and "iv" in manual_summary.columns else pd.Series(dtype=float)
    gini_series = manual_summary["gini"].dropna() if not manual_summary.empty and "gini" in manual_summary.columns else pd.Series(dtype=float)
    iv_range_txt = f" Snapshot IV ranged from {iv_series.min():.3f} to {iv_series.max():.3f}." if not iv_series.empty else ""
    gini_std_txt = f" Snapshot Gini std dev is {gini_series.std(ddof=1):.4f}." if len(gini_series) > 1 else ""
    findings.append({
        "category": "Discriminatory Power",
        "status": "Strong" if active_iv >= 0.30 else ("Moderate" if active_iv >= 0.10 else "Weak"),
        "headline": f"Pooled IV of {active_iv:.4f} ({iv_band}) with ROC-AUC {auc_txt} and Gini {gini_txt}",
        "detail": (
            f"`{variable}` ({var_type}) evaluated under {rule_mode} delivers a pooled IV of {active_iv:.4f}, "
            f"ROC-AUC of {auc_txt}, and Gini of {gini_txt}.{iv_range_txt}{gini_std_txt}"
        )
    })

    # 2. Risk Heterogeneity (Chi-Square)
    if overall_chi2 is not None:
        sig_snaps = int((snap_tests["p_value"] < 0.05).sum()) if not snap_tests.empty else 0
        tot_snaps = int(len(snap_tests)) if not snap_tests.empty else 0
        is_sig = overall_chi2["p_value"] < 0.05
        sparse_note = (
            f" Note: {overall_chi2['expected_below_5_cells']} of {overall_chi2['total_cells']} contingency cells have expected count below 5."
            if overall_chi2["minimum_expected_count"] < 5 else ""
        )
        findings.append({
            "category": "Statistical Heterogeneity",
            "status": "Pass" if is_sig else "Review",
            "headline": (
                f"Statistically significant risk separation (χ² = {overall_chi2['chi_square']:.2f}, p = {overall_chi2['p_value']:.3g})"
                if is_sig else
                f"No statistically significant risk separation at α = 0.05 (p = {overall_chi2['p_value']:.3g})"
            ),
            "detail": (
                f"Across {overall_chi2['segments_tested']} segments and {overall_chi2['observations']:,} observations, "
                f"{sig_snaps}/{tot_snaps} individual snapshots reject homogeneity at α = 0.05.{sparse_note}"
            )
        })

    # 3. Rank-Order Consistency & Crossovers
    n_cross = len(cross_df) if cross_df is not None else 0
    if n_cross == 0:
        findings.append({
            "category": "Rank-Order Stability",
            "status": "Pass",
            "headline": "Zero ODR rank-order crossovers across consecutive snapshots",
            "detail": "Segment risk ordering remained strictly consistent between all adjacent observation snapshots."
        })
    else:
        cross_snaps = cross_df["to_snapshot"].nunique()
        findings.append({
            "category": "Rank-Order Stability",
            "status": "Watch" if n_cross <= 3 else "Review",
            "headline": f"{n_cross} pairwise ODR rank reversal(s) across {cross_snaps} snapshot transition(s)",
            "detail": (
                "Observed default rates crossed between consecutive snapshots. Review whether segment boundaries "
                "should be merged or recalibrated to enforce monotonic risk ordering."
            )
        })

    # 4. Consecutive Segment Separation (ODR Ratios)
    if ratio_summary_df is not None and not ratio_summary_df.empty:
        weakest = ratio_summary_df.sort_values("mean_ratio", ascending=True).iloc[0]
        strongest = ratio_summary_df.sort_values("mean_ratio", ascending=False).iloc[0]
        findings.append({
            "category": "Adjacent Segment Separation",
            "status": "Pass" if weakest["mean_ratio"] >= 1.25 else "Watch",
            "headline": (
                f"Mean adjacent ODR ratios span {weakest['mean_ratio']:.2f}x ({weakest['segment_ratio_pair']}) "
                f"to {strongest['mean_ratio']:.2f}x ({strongest['segment_ratio_pair']})"
            ),
            "detail": (
                f"The narrowest adjacent separation is {weakest['segment_ratio_pair']} "
                f"(mean {weakest['mean_ratio']:.2f}x, above 1.00x in {weakest['snapshots_above_1x']} snapshots). "
                f"The widest separation is {strongest['segment_ratio_pair']} (mean {strongest['mean_ratio']:.2f}x)."
            )
        })

    # 5. Population Concentration (HHI & Normalized HHI)
    if overall_hhi is not None:
        p_hhi = overall_hhi["hhi"]
        p_nhhi = overall_hhi["normalized_hhi"]
        nhhi_txt = f"{p_nhhi:.4f}" if pd.notna(p_nhhi) else "N/A"
        if pd.notna(p_nhhi) and p_nhhi >= 0.40:
            hhi_status = "Review"
        elif pd.notna(p_nhhi) and p_nhhi >= 0.25:
            hhi_status = "Watch"
        else:
            hhi_status = "Pass"
        snap_hhi_txt = ""
        if hhi_df is not None and not hhi_df.empty and hhi_df["normalized_hhi"].notna().any():
            snap_hhi_txt = (
                f" Snapshot Normalized HHI ranged from {hhi_df['normalized_hhi'].min():.4f} "
                f"to {hhi_df['normalized_hhi'].max():.4f} (mean HHI {hhi_df['hhi'].mean():.4f})."
            )
        findings.append({
            "category": "Population Concentration (HHI)",
            "status": hhi_status,
            "headline": f"Pooled HHI of {p_hhi:.4f} ({overall_hhi['hhi_10000']:,.0f}/10,000) and Normalized HHI of {nhhi_txt}",
            "detail": (
                f"Evaluated across {overall_hhi['segments']} populated segments.{snap_hhi_txt} "
                "Lower Normalized HHI indicates balanced population distribution across risk segments."
            )
        })

    # 6. Population Stability Index (PSI)
    if psi_df is not None and not psi_df.empty and psi_base_snapshot is not None:
        non_base = psi_df[psi_df["snapshot"] != psi_base_snapshot]
        if not non_base.empty:
            max_psi = float(non_base["psi"].max())
            mean_psi = float(non_base["psi"].mean())
            sig_cnt = int((non_base["psi"] >= 0.25).sum())
            psi_status = "Review" if max_psi >= 0.25 else ("Watch" if max_psi >= 0.10 else "Pass")
            findings.append({
                "category": "Population Stability (PSI)",
                "status": psi_status,
                "headline": f"Max PSI of {max_psi:.4f} and mean PSI of {mean_psi:.4f} vs. baseline '{psi_base_snapshot}'",
                "detail": (
                    f"{sig_cnt}/{len(non_base)} comparison snapshots exceeded the 0.25 significant-shift threshold "
                    f"relative to baseline snapshot '{psi_base_snapshot}'."
                )
            })

    return findings


def build_export_figures(
    variable, filtered_ranking, portfolio_odr, segment_summary,
    manual_summary, manual_detail, share_data, odr_pivot,
    snap_tests, box_data, ratio_df, ratio_summary_df,
    hhi_df=None, psi_df=None, psi_base_snapshot=None
):
    """Build all styled Plotly figures for the active variable export."""
    figures = []

    # 1. Variable Leaderboard (Pooled IV)
    if filtered_ranking is not None and not filtered_ranking.empty:
        rv = filtered_ranking.sort_values("iv", ascending=True)
        fig = px.bar(
            rv, x="iv", y="variable", color="type", orientation="h",
            color_discrete_map={"continuous": "#1D4ED8", "categorical": "#0D9488"},
            labels={"iv": "Information Value (IV)", "variable": ""},
            title="01 · Variable Predictive Power Leaderboard (Pooled IV)"
        )
        figures.append(("01_variable_leaderboard_iv", "Variable Predictive Power Leaderboard (Pooled IV)", apply_export_plot_theme(fig, max(360, 44 * len(rv) + 100))))

    # 2. Portfolio Baseline ODR
    if portfolio_odr is not None and not portfolio_odr.empty:
        po = portfolio_odr.sort_values("snapshot", key=lambda c: c.astype(str)).copy()
        po["snapshot_label"] = po["snapshot"].astype(str)
        fig = px.line(
            po, x="snapshot_label", y="portfolio_odr", markers=True,
            labels={"snapshot_label": "Snapshot", "portfolio_odr": "Portfolio ODR"},
            title="02 · Baseline Portfolio Observed Default Rate (ODR)"
        )
        fig.update_yaxes(tickformat=".2%")
        fig.update_traces(line=dict(color="#1D4ED8", width=2.5), marker=dict(size=7, color="#1D4ED8"))
        figures.append(("02_portfolio_baseline_odr", "Baseline Portfolio ODR Across Snapshots", apply_export_plot_theme(fig, 360)))

    # 3. Pooled Segment ODR Profile
    if segment_summary is not None and not segment_summary.empty:
        ss = segment_summary.copy()
        ss["odr_pct"] = ss["odr"] * 100
        fig = px.bar(
            ss, x="segment", y="odr_pct", color="segment", text_auto=".2f",
            labels={"segment": "Segment", "odr_pct": "ODR (%)"},
            title=f"03 · Pooled Segment ODR Profile · {variable}"
        )
        fig.update_layout(showlegend=False)
        figures.append(("03_pooled_segment_odr", f"Pooled Segment ODR Profile · {variable}", apply_export_plot_theme(fig, 360)))

    # 4. IV Trend
    if manual_summary is not None and not manual_summary.empty:
        ms = manual_summary.sort_values("snapshot", key=lambda c: c.astype(str)).copy()
        ms["snapshot_label"] = ms["snapshot"].astype(str)
        fig = px.line(
            ms, x="snapshot_label", y="iv", markers=True,
            labels={"snapshot_label": "Snapshot", "iv": "Information Value"},
            title=f"04 · Information Value (IV) Trend · {variable}"
        )
        fig.update_traces(line=dict(color="#1D4ED8", width=2.5), marker=dict(size=7, color="#1D4ED8"))
        figures.append(("04_iv_trend", f"Information Value Trend · {variable}", apply_export_plot_theme(fig, 360)))

        # 5. ROC-AUC & Gini Trend
        if "auc" in ms.columns and "gini" in ms.columns:
            fig_ag = make_subplots(specs=[[{"secondary_y": True}]])
            fig_ag.add_trace(go.Scatter(x=ms["snapshot_label"], y=ms["auc"], mode="lines+markers", name="ROC-AUC", line=dict(color="#1D4ED8", width=2.5)), secondary_y=False)
            fig_ag.add_trace(go.Scatter(x=ms["snapshot_label"], y=ms["gini"], mode="lines+markers", name="Gini (2·AUC − 1)", line=dict(color="#0D9488", width=2.5, dash="dot")), secondary_y=True)
            fig_ag.add_hline(y=0.5, line_dash="dash", line_color="#CBD5E1", secondary_y=False)
            fig_ag.update_layout(title=f"05 · Segment ROC-AUC & Gini Over Time · {variable}")
            fig_ag.update_xaxes(title_text="Snapshot")
            fig_ag.update_yaxes(title_text="ROC-AUC", range=[0.45, 1.02], secondary_y=False)
            fig_ag.update_yaxes(title_text="Gini", range=[-0.10, 1.04], secondary_y=True, showgrid=False)
            figures.append(("05_auc_gini_trend", f"Segment ROC-AUC & Gini Over Time · {variable}", apply_export_plot_theme(fig_ag, 370)))

            # 6. IV & Gini Combined
            fig_ig = make_subplots(specs=[[{"secondary_y": True}]])
            fig_ig.add_trace(go.Scatter(x=ms["snapshot_label"], y=ms["iv"], mode="lines+markers", name="IV", line=dict(color="#1D4ED8", width=2.5)), secondary_y=False)
            fig_ig.add_trace(go.Scatter(x=ms["snapshot_label"], y=ms["gini"], mode="lines+markers", name="Gini", line=dict(color="#0D9488", width=2.5, dash="dash")), secondary_y=True)
            fig_ig.update_layout(title=f"06 · Information Value & Gini Validation · {variable}")
            fig_ig.update_xaxes(title_text="Snapshot")
            fig_ig.update_yaxes(title_text="Information Value (IV)", rangemode="tozero", secondary_y=False)
            fig_ig.update_yaxes(title_text="Gini Coefficient", range=[-0.05, 1.05], secondary_y=True, showgrid=False)
            figures.append(("06_iv_gini_validation", f"IV & Gini Validation · {variable}", apply_export_plot_theme(fig_ig, 370)))

    # 7. Segment ODR Trajectory
    if manual_detail is not None and not manual_detail.empty:
        md = manual_detail.sort_values("snapshot", key=lambda c: c.astype(str)).copy()
        md["snapshot_label"] = md["snapshot"].astype(str)
        md["odr_pct"] = md["odr"] * 100
        fig = px.line(
            md, x="snapshot_label", y="odr_pct", color="segment", markers=True,
            labels={"snapshot_label": "Snapshot", "odr_pct": "ODR (%)", "segment": "Segment"},
            title=f"07 · Segment ODR Trajectory Across Snapshots · {variable}"
        )
        figures.append(("07_segment_odr_trajectory", f"Segment ODR Trajectory · {variable}", apply_export_plot_theme(fig, 410)))

    # 8. Account Share Stability
    if share_data is not None and not share_data.empty:
        sd = share_data.sort_values("snapshot", key=lambda c: c.astype(str)).copy()
        sd["snapshot_label"] = sd["snapshot"].astype(str)
        fig = px.area(
            sd, x="snapshot_label", y="account_share", color="segment", groupnorm="fraction",
            labels={"snapshot_label": "Snapshot", "account_share": "Account Share", "segment": "Segment"},
            title=f"08 · Population Stability (Account Share) · {variable}"
        )
        fig.update_yaxes(range=[0, 1], tickformat=".0%")
        figures.append(("08_population_account_share", f"Population Stability (Account Share) · {variable}", apply_export_plot_theme(fig, 400)))

    # 9. ODR Risk Heatmap
    if odr_pivot is not None and not odr_pivot.empty:
        piv_str = odr_pivot.copy()
        piv_str.columns = [str(c) for c in piv_str.columns]
        fig = px.imshow(
            piv_str, aspect="auto", color_continuous_scale="RdYlGn_r",
            labels={"x": "Snapshot", "y": "Segment", "color": "ODR"},
            title=f"09 · Segment Risk Profile Heatmap · {variable}"
        )
        figures.append(("09_odr_risk_heatmap", f"Segment Risk Profile Heatmap · {variable}", apply_export_plot_theme(fig, 360)))

    # 10 & 11. Chi-Square Heterogeneity & -log10(p)
    if snap_tests is not None and not snap_tests.empty:
        st_df = snap_tests.copy()
        st_df["snapshot_label"] = st_df["snapshot"].astype(str)
        st_df = st_df.sort_values("snapshot_label")
        if "critical_value_5pct" not in st_df.columns:
            st_df["critical_value_5pct"] = st_df["degrees_freedom"].apply(lambda d: float(chi2.ppf(0.95, d)))

        fig_chi = go.Figure()
        fig_chi.add_trace(go.Scatter(x=st_df["snapshot_label"], y=st_df["chi_square"], mode="lines+markers", name="Chi-square statistic", line=dict(color="#1D4ED8", width=2.5)))
        fig_chi.add_trace(go.Scatter(x=st_df["snapshot_label"], y=st_df["critical_value_5pct"], mode="lines", name="5% critical value", line=dict(dash="dash", color="#DC2626")))
        fig_chi.update_layout(title=f"10 · Chi-Square Heterogeneity vs. 5% Critical Value · {variable}", xaxis_title="Snapshot", yaxis_title="Pearson χ²")
        figures.append(("10_chi_square_trend", f"Chi-Square Heterogeneity Trend · {variable}", apply_export_plot_theme(fig_chi, 370)))

        st_df["minus_log10_p"] = -np.log10(np.maximum(st_df["p_value"].astype(float), 1e-300))
        fig_p = px.line(
            st_df, x="snapshot_label", y="minus_log10_p", markers=True,
            labels={"snapshot_label": "Snapshot", "minus_log10_p": "-log10(p-value)"},
            title=f"11 · Snapshot Heterogeneity Significance (-log10 p) · {variable}"
        )
        fig_p.update_traces(line=dict(color="#0D9488", width=2.5))
        fig_p.add_hline(y=-np.log10(0.05), line_dash="dash", line_color="#DC2626", annotation_text="α = 0.05")
        figures.append(("11_chi_square_pvalue", f"Heterogeneity Significance (-log10 p) · {variable}", apply_export_plot_theme(fig_p, 370)))

    # 12. ODR Dispersion Box Plot
    if box_data is not None and not box_data.empty:
        fig_box = go.Figure()
        for seg_name in sorted(box_data["segment"].dropna().unique(), key=str):
            seg_df = box_data[box_data["segment"] == seg_name].sort_values("snapshot")
            fig_box.add_trace(go.Box(
                name=str(seg_name),
                y=seg_df["odr_pct"].astype(float).to_numpy(),
                x=[str(seg_name)] * len(seg_df),
                boxpoints="all", jitter=0.28, pointpos=0, quartilemethod="inclusive"
            ))
        fig_box.update_layout(title=f"12 · Snapshot ODR Dispersion by Segment · {variable}", xaxis_title="Segment", yaxis_title="Snapshot ODR (%)", showlegend=False)
        figures.append(("12_odr_dispersion_boxplot", f"Snapshot ODR Dispersion by Segment · {variable}", apply_export_plot_theme(fig_box, 420)))

    # 13. Consecutive-Segment ODR Ratio
    if ratio_df is not None and not ratio_df.empty and ratio_summary_df is not None and not ratio_summary_df.empty:
        fig_rat = go.Figure()
        pair_palette = ["#1D4ED8", "#0D9488", "#D97706", "#7C3AED", "#DC2626", "#0284C7", "#65A30D", "#DB2777"]
        for idx, sum_row in ratio_summary_df.iterrows():
            pair_name = sum_row["segment_ratio_pair"]
            sub_pair = ratio_df[ratio_df["segment_ratio_pair"] == pair_name].sort_values("snapshot_label")
            color = pair_palette[idx % len(pair_palette)]
            fig_rat.add_trace(go.Scatter(
                x=sub_pair["snapshot_label"], y=sub_pair["odr_ratio"],
                mode="lines+markers", name=pair_name,
                line=dict(color=color, width=2.5), marker=dict(size=7, color=color)
            ))
        fig_rat.add_hline(y=1.0, line_dash="dash", line_color="#94A3B8", annotation_text="1.00x (Crossover boundary)")
        fig_rat.update_layout(title=f"13 · Consecutive-Segment ODR Ratio Over Time · {variable}", xaxis_title="Snapshot", yaxis_title="Relative ODR Ratio (x)")
        figures.append(("13_consecutive_odr_ratios", f"Consecutive-Segment ODR Ratio Over Time · {variable}", apply_export_plot_theme(fig_rat, 410)))

    # 14. Population Concentration (HHI & Normalized HHI)
    if hhi_df is not None and not hhi_df.empty:
        hdf = hhi_df.sort_values("snapshot", key=lambda c: c.astype(str)).copy()
        hdf["snapshot_label"] = hdf["snapshot"].astype(str)
        fig_hhi = go.Figure()
        fig_hhi.add_trace(go.Scatter(x=hdf["snapshot_label"], y=hdf["hhi"], mode="lines+markers", name="HHI (0–1)", line=dict(color="#1D4ED8", width=2.5)))
        fig_hhi.add_trace(go.Scatter(x=hdf["snapshot_label"], y=hdf["normalized_hhi"], mode="lines+markers", name="Normalized HHI (H*)", line=dict(color="#D97706", width=2.5, dash="dash")))
        fig_hhi.update_layout(title=f"14 · Population Concentration (HHI & Normalized HHI) · {variable}", xaxis_title="Snapshot", yaxis_title="Concentration Index (0–1)")
        fig_hhi.update_yaxes(range=[0, 1.05])
        figures.append(("14_population_hhi_trend", f"Population Concentration (HHI & Normalized HHI) · {variable}", apply_export_plot_theme(fig_hhi, 370)))

    # 15. Population Stability Index (PSI)
    if psi_df is not None and not psi_df.empty:
        pdf = psi_df.sort_values("snapshot", key=lambda c: c.astype(str)).copy()
        pdf["snapshot_label"] = pdf["snapshot"].astype(str)
        fig_psi = go.Figure()
        fig_psi.add_trace(go.Scatter(
            x=pdf["snapshot_label"], y=pdf["psi"], mode="lines+markers",
            name="PSI vs. Baseline", line=dict(color="#1D4ED8", width=2.5), marker=dict(size=7)
        ))
        fig_psi.add_hline(y=0.10, line_dash="dash", line_color="#D97706", annotation_text="0.10 (Moderate)")
        fig_psi.add_hline(y=0.25, line_dash="dash", line_color="#DC2626", annotation_text="0.25 (Significant)")
        fig_psi.update_layout(
            title=f"15 · Population Stability Index (PSI vs. {psi_base_snapshot}) · {variable}",
            xaxis_title=f"Snapshot (Baseline: {psi_base_snapshot})",
            yaxis_title="PSI"
        )
        fig_psi.update_yaxes(range=[0, max(float(pdf["psi"].max()) * 1.18, 0.30)])
        figures.append(("15_population_psi_trend", f"Population Stability Index (PSI) · {variable}", apply_export_plot_theme(fig_psi, 370)))

    return figures


def build_findings_markdown(variable, overview_dict, findings):
    """Format executive findings into a clean Markdown document."""
    lines = [
        f"# Portfolio Segmentation Executive Findings — {variable}",
        f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}*",
        "",
        "## Overview",
        f"- **Variable:** `{variable}` ({overview_dict.get('variable_type', '')})",
        f"- **Segmentation Rule:** {overview_dict.get('segmentation_rule_mode', '')}",
        f"- **Snapshots Included:** {overview_dict.get('snapshots_included', 0)}",
        f"- **Pooled IV:** {overview_dict.get('pooled_iv', np.nan):.4f}",
        f"- **Pooled ROC-AUC:** {overview_dict.get('pooled_auc', np.nan):.4f}" if pd.notna(overview_dict.get("pooled_auc")) else "- **Pooled ROC-AUC:** N/A",
        f"- **Pooled Gini:** {overview_dict.get('pooled_gini', np.nan):.4f}" if pd.notna(overview_dict.get("pooled_gini")) else "- **Pooled Gini:** N/A",
        f"- **Total Observations:** {overview_dict.get('account_snapshot_observations', 0):,}",
        f"- **Total Defaults:** {overview_dict.get('defaults_across_segment_snapshots', 0):,}",
        "",
        "## Key Analytical Findings",
        ""
    ]
    for f in findings:
        lines.append(f"### [{f['status']}] {f['category']} — {f['headline']}")
        lines.append(f["detail"])
        lines.append("")
    return "\n".join(lines)


def build_html_report(variable, overview_dict, findings, figures, tables_dict):
    """Build a self-contained, print-ready interactive HTML report with findings, tables, and all plots."""
    badge_colors = {
        "Strong": ("#F0FDFA", "#0D9488", "#99F6E4"),
        "Pass": ("#F0FDFA", "#0D9488", "#99F6E4"),
        "Moderate": ("#EFF6FF", "#1D4ED8", "#BFDBFE"),
        "Watch": ("#FFFBEB", "#D97706", "#FDE68A"),
        "Weak": ("#FEF2F2", "#DC2626", "#FECACA"),
        "Review": ("#FEF2F2", "#DC2626", "#FECACA"),
    }

    findings_html = []
    for f in findings:
        bg, fg, bd = badge_colors.get(f["status"], ("#F1F5F9", "#475569", "#CBD5E1"))
        findings_html.append(f"""
        <div class="finding-card">
          <div class="finding-head">
            <span class="finding-cat">{html.escape(f['category'])}</span>
            <span class="badge" style="background:{bg};color:{fg};border:1px solid {bd};">{html.escape(f['status'])}</span>
          </div>
          <div class="finding-title">{html.escape(f['headline'])}</div>
          <p class="finding-detail">{html.escape(f['detail'])}</p>
        </div>
        """)

    charts_html = []
    for i, (_slug, _title, fig) in enumerate(figures):
        chart_fragment = fig.to_html(
            full_html=False,
            include_plotlyjs="cdn" if i == 0 else False,
            config={"responsive": True, "displaylogo": False}
        )
        charts_html.append(f'<div class="chart-card">{chart_fragment}</div>')

    tables_html = []
    for tbl_title, df_tbl in tables_dict.items():
        if df_tbl is not None and not df_tbl.empty:
            tables_html.append(
                f'<div class="table-card"><h3>{html.escape(tbl_title)}</h3>'
                f'{df_tbl.to_html(index=False, border=0, classes="report-table", float_format=lambda x: f"{x:.4f}")}</div>'
            )

    auc_val = f"{overview_dict['pooled_auc']:.4f}" if pd.notna(overview_dict.get("pooled_auc")) else "—"
    gini_val = f"{overview_dict['pooled_gini']:.4f}" if pd.notna(overview_dict.get("pooled_gini")) else "—"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Portfolio Segmentation Report — {html.escape(str(variable))}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif; background: #F8FAFC; color: #1E293B; margin: 0; padding: 28px; }}
  .container {{ max-width: 1280px; margin: 0 auto; }}
  .hero {{ background: linear-gradient(120deg, #0B1324 0%, #162544 55%, #1E3A8A 100%); color: #fff; padding: 28px 34px; border-radius: 14px; margin-bottom: 24px; }}
  .hero h1 {{ margin: 0 0 6px; font-size: 28px; }}
  .hero p {{ margin: 0; color: #CBD5E1; font-size: 14px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 14px; margin-bottom: 24px; }}
  .kpi {{ background: #fff; border: 1px solid #E2E8F0; border-radius: 11px; padding: 14px 16px; }}
  .kpi-label {{ font-size: 11px; text-transform: uppercase; color: #64748B; font-weight: 600; letter-spacing: 0.04em; }}
  .kpi-val {{ font-size: 22px; font-weight: 700; color: #0F172A; margin-top: 4px; font-family: ui-monospace, SFMono-Regular, monospace; }}
  h2 {{ font-size: 19px; color: #0F172A; border-bottom: 2px solid #E2E8F0; padding-bottom: 8px; margin: 28px 0 14px; }}
  .finding-card {{ background: #fff; border: 1px solid #E2E8F0; border-left: 4px solid #1D4ED8; border-radius: 10px; padding: 14px 18px; margin-bottom: 12px; page-break-inside: avoid; }}
  .finding-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }}
  .finding-cat {{ font-size: 11px; font-weight: 700; text-transform: uppercase; color: #64748B; letter-spacing: 0.06em; }}
  .badge {{ font-size: 11px; font-weight: 700; padding: 2px 10px; border-radius: 999px; }}
  .finding-title {{ font-size: 15px; font-weight: 700; color: #0F172A; margin-bottom: 4px; }}
  .finding-detail {{ margin: 0; font-size: 13.5px; color: #475569; line-height: 1.5; }}
  .chart-card {{ background: #fff; border: 1px solid #E2E8F0; border-radius: 12px; padding: 12px; margin-bottom: 18px; page-break-inside: avoid; }}
  .table-card {{ background: #fff; border: 1px solid #E2E8F0; border-radius: 12px; padding: 16px; margin-bottom: 18px; overflow-x: auto; page-break-inside: avoid; }}
  .table-card h3 {{ margin: 0 0 10px; font-size: 15px; color: #0F172A; }}
  .report-table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  .report-table th {{ background: #F1F5F9; color: #0F172A; text-align: left; padding: 8px 10px; border-bottom: 1px solid #CBD5E1; }}
  .report-table td {{ padding: 7px 10px; border-bottom: 1px solid #E2E8F0; }}
  @media print {{ body {{ background: #fff; padding: 0; }} .hero {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }} }}
</style>
</head>
<body>
<div class="container">
  <div class="hero">
    <h1>Portfolio Segmentation Report · {html.escape(str(variable))}</h1>
    <p>Rule Mode: {html.escape(str(overview_dict.get('segmentation_rule_mode', '')))} &nbsp;|&nbsp;
       Variable Type: {html.escape(str(overview_dict.get('variable_type', '')))} &nbsp;|&nbsp;
       Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
  </div>

  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-label">Pooled IV</div><div class="kpi-val">{overview_dict.get('pooled_iv', 0.0):.4f}</div></div>
    <div class="kpi"><div class="kpi-label">Pooled ROC-AUC</div><div class="kpi-val">{auc_val}</div></div>
    <div class="kpi"><div class="kpi-label">Pooled Gini</div><div class="kpi-val">{gini_val}</div></div>
    <div class="kpi"><div class="kpi-label">Observations</div><div class="kpi-val">{overview_dict.get('account_snapshot_observations', 0):,}</div></div>
    <div class="kpi"><div class="kpi-label">Defaults</div><div class="kpi-val">{overview_dict.get('defaults_across_segment_snapshots', 0):,}</div></div>
  </div>

  <h2>1. Automated Governance Findings</h2>
  {"".join(findings_html)}

  <h2>2. Diagnostic Plots &amp; Visualizations</h2>
  {"".join(charts_html)}

  <h2>3. Supporting Summary Tables</h2>
  {"".join(tables_html)}
</div>
</body>
</html>"""


def build_visual_export_bundle(variable, html_report, findings_md, figures, excel_bytes, pptx_bytes=None):
    """
    Package HTML report, Markdown findings, Excel workbook, PowerPoint deck, and all plots
    (as PNGs if kaleido is installed, otherwise standalone HTML plots) into a single ZIP archive.
    """
    buf = io.BytesIO()
    png_count = 0
    png_error = None
    safe_var = re.sub(r"[^A-Za-z0-9._-]+", "_", str(variable))

    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{safe_var}_Executive_Report.html", html_report.encode("utf-8"))
        zf.writestr(f"{safe_var}_Executive_Findings.md", findings_md.encode("utf-8"))
        if excel_bytes:
            zf.writestr(f"{safe_var}_complete_analysis.xlsx", excel_bytes)
        if pptx_bytes:
            zf.writestr(f"{safe_var}_Executive_Deck.pptx", pptx_bytes)

        for slug, _title, fig in figures:
            try:
                img_bytes = fig.to_image(format="png", width=1150, height=560, scale=2)
                zf.writestr(f"plots_png/{slug}.png", img_bytes)
                png_count += 1
            except Exception as exc:
                if png_error is None:
                    png_error = str(exc)
                zf.writestr(
                    f"plots_html/{slug}.html",
                    fig.to_html(full_html=True, include_plotlyjs="cdn").encode("utf-8")
                )

    return buf.getvalue(), png_count, png_error


def build_pptx_report(
    variable,
    overview_dict,
    findings,
    figures,
    segment_summary=None,
    mapping_df=None,
    ratio_summary_df=None,
    hhi_df=None,
    psi_df=None,
    psi_base_snapshot=None
):
    """
    Build a 16:9 executive PowerPoint (.pptx) deck with a title slide,
    KPI & automated governance findings slide, pooled segment table slide,
    cut-off/category mapping slide, consecutive ODR ratio summary slide,
    HHI concentration slide, PSI stability slide, and one full-bleed chart
    slide per Plotly figure (rendered as PNG via kaleido).
    """
    try:
        from pptx import Presentation
        from pptx.util import Inches, Pt
        from pptx.dml.color import RGBColor
        from pptx.enum.text import PP_ALIGN
        from pptx.enum.shapes import MSO_SHAPE
    except ImportError as exc:
        raise ImportError(
            "PowerPoint export requires python-pptx. Install it with: pip install python-pptx"
        ) from exc

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    NAVY = RGBColor(11, 19, 36)
    COBALT = RGBColor(29, 78, 216)
    INK = RGBColor(30, 41, 59)
    MUTED = RGBColor(100, 116, 139)
    BORDER = RGBColor(226, 232, 240)
    LIGHT_BG = RGBColor(248, 250, 252)
    WHITE = RGBColor(255, 255, 255)

    STATUS_COLORS = {
        "Strong": RGBColor(13, 148, 136),
        "Pass": RGBColor(13, 148, 136),
        "Moderate": RGBColor(29, 78, 216),
        "Watch": RGBColor(217, 119, 6),
        "Weak": RGBColor(220, 38, 38),
        "Review": RGBColor(220, 38, 38),
    }

    def add_header_footer(slide, title_text, subtitle_text=""):
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.12))
        bar.fill.solid()
        bar.fill.fore_color.rgb = COBALT
        bar.line.fill.background()

        tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.28), Inches(12.2), Inches(0.55))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title_text
        p.font.size = Pt(22)
        p.font.bold = True
        p.font.color.rgb = NAVY

        if subtitle_text:
            sb = slide.shapes.add_textbox(Inches(0.55), Inches(0.78), Inches(12.2), Inches(0.32))
            sp = sb.text_frame.paragraphs[0]
            sp.text = subtitle_text
            sp.font.size = Pt(11.5)
            sp.font.color.rgb = MUTED

        fb = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(12.2), Inches(0.28))
        fp = fb.text_frame.paragraphs[0]
        fp.text = f"Portfolio Segmentation Studio  |  Variable: {variable}  |  Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        fp.font.size = Pt(9)
        fp.font.color.rgb = MUTED

    def add_styled_table_slide(title_text, subtitle_text, headers, rows_data, font_size=10.0, max_rows=14):
        """Render a formatted table slide; truncates cleanly with a note if rows exceed max_rows."""
        slide = prs.slides.add_slide(blank_layout)
        add_header_footer(slide, title_text, subtitle_text)

        display_rows = rows_data[:max_rows]
        n_rows = len(display_rows) + 1
        n_cols = len(headers)
        row_height = min(0.46, 5.2 / max(n_rows, 1))
        table_shape = slide.shapes.add_table(
            n_rows, n_cols, Inches(0.55), Inches(1.3), Inches(12.2), Inches(row_height * n_rows)
        )
        tbl = table_shape.table

        for c_idx, h_text in enumerate(headers):
            cell = tbl.cell(0, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY
            p = cell.text_frame.paragraphs[0]
            p.text = str(h_text)
            p.font.size = Pt(font_size + 0.5)
            p.font.bold = True
            p.font.color.rgb = WHITE

        for r_idx, row_vals in enumerate(display_rows, start=1):
            for c_idx, val_text in enumerate(row_vals):
                cell = tbl.cell(r_idx, c_idx)
                cell.fill.solid()
                cell.fill.fore_color.rgb = LIGHT_BG if r_idx % 2 == 0 else WHITE
                p = cell.text_frame.paragraphs[0]
                p.text = str(val_text)
                p.font.size = Pt(font_size)
                p.font.color.rgb = INK

        if len(rows_data) > max_rows:
            note = slide.shapes.add_textbox(Inches(0.55), Inches(6.65), Inches(12.2), Inches(0.35))
            np_p = note.text_frame.paragraphs[0]
            np_p.text = f"Showing first {max_rows} of {len(rows_data)} rows. Refer to the accompanying Excel workbook for the complete table."
            np_p.font.size = Pt(9.5)
            np_p.font.italic = True
            np_p.font.color.rgb = MUTED

    # ---------------- Slide 1: Title Slide ----------------
    slide1 = prs.slides.add_slide(blank_layout)
    bg = slide1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    accent = slide1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.55), Inches(1.1), Inches(0.08))
    accent.fill.solid()
    accent.fill.fore_color.rgb = RGBColor(52, 211, 153)
    accent.line.fill.background()

    eyebrow = slide1.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.5), Inches(0.4))
    ep = eyebrow.text_frame.paragraphs[0]
    ep.text = "CREDIT RISK MODEL GOVERNANCE & ANALYTICS"
    ep.font.size = Pt(12)
    ep.font.bold = True
    ep.font.color.rgb = RGBColor(147, 197, 253)

    title_box = slide1.shapes.add_textbox(Inches(0.8), Inches(2.25), Inches(11.5), Inches(1.4))
    ttf = title_box.text_frame
    ttf.word_wrap = True
    tp = ttf.paragraphs[0]
    tp.text = f"Portfolio Segmentation Review\n{variable}"
    tp.font.size = Pt(40)
    tp.font.bold = True
    tp.font.color.rgb = WHITE

    meta_box = slide1.shapes.add_textbox(Inches(0.8), Inches(4.25), Inches(11.5), Inches(1.4))
    mtf = meta_box.text_frame
    mtf.word_wrap = True
    mp = mtf.paragraphs[0]
    mp.text = (
        f"Rule Mode: {overview_dict.get('segmentation_rule_mode', '')}\n"
        f"Variable Type: {overview_dict.get('variable_type', '')}   |   "
        f"Snapshots Included: {overview_dict.get('snapshots_included', 0)}\n"
        f"Generated: {datetime.now().strftime('%B %d, %Y at %H:%M')}"
    )
    mp.font.size = Pt(15)
    mp.font.color.rgb = RGBColor(203, 213, 225)

    # ---------------- Slide 2: KPI Summary & Automated Findings ----------------
    slide2 = prs.slides.add_slide(blank_layout)
    add_header_footer(
        slide2,
        f"Executive Summary & Governance Findings · {variable}",
        f"Rule Mode: {overview_dict.get('segmentation_rule_mode', '')}"
    )

    auc_str = f"{overview_dict['pooled_auc']:.4f}" if pd.notna(overview_dict.get("pooled_auc")) else "—"
    gini_str = f"{overview_dict['pooled_gini']:.4f}" if pd.notna(overview_dict.get("pooled_gini")) else "—"
    kpis = [
        ("POOLED IV", f"{overview_dict.get('pooled_iv', 0.0):.4f}"),
        ("POOLED ROC-AUC", auc_str),
        ("POOLED GINI", gini_str),
        ("OBSERVATIONS", f"{overview_dict.get('account_snapshot_observations', 0):,}"),
        ("DEFAULTS", f"{overview_dict.get('defaults_across_segment_snapshots', 0):,}"),
    ]

    card_w = Inches(2.28)
    gap = Inches(0.2)
    start_x = Inches(0.55)
    for idx, (label, val) in enumerate(kpis):
        left = start_x + idx * (card_w + gap)
        card = slide2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, Inches(1.2), card_w, Inches(1.05))
        card.fill.solid()
        card.fill.fore_color.rgb = LIGHT_BG
        card.line.color.rgb = BORDER

        tb = slide2.shapes.add_textbox(left + Inches(0.14), Inches(1.3), card_w - Inches(0.28), Inches(0.85))
        tf = tb.text_frame
        tf.word_wrap = True
        p1 = tf.paragraphs[0]
        p1.text = label
        p1.font.size = Pt(9.5)
        p1.font.bold = True
        p1.font.color.rgb = MUTED

        p2 = tf.add_paragraph()
        p2.text = val
        p2.font.size = Pt(20)
        p2.font.bold = True
        p2.font.color.rgb = NAVY

    y_pos = Inches(2.40)
    row_h = Inches(0.71)
    for item in findings[:6]:
        fcard = slide2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), y_pos, Inches(12.2), row_h)
        fcard.fill.solid()
        fcard.fill.fore_color.rgb = WHITE
        fcard.line.color.rgb = BORDER

        status_color = STATUS_COLORS.get(item["status"], MUTED)
        pill = slide2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.72), y_pos + Inches(0.12), Inches(1.1), Inches(0.26))
        pill.fill.solid()
        pill.fill.fore_color.rgb = status_color
        pill.line.fill.background()
        pp = pill.text_frame.paragraphs[0]
        pp.text = item["status"].upper()
        pp.alignment = PP_ALIGN.CENTER
        pp.font.size = Pt(8.5)
        pp.font.bold = True
        pp.font.color.rgb = WHITE

        ftb = slide2.shapes.add_textbox(Inches(1.98), y_pos + Inches(0.06), Inches(10.6), row_h - Inches(0.10))
        ftf = ftb.text_frame
        ftf.word_wrap = True
        fp1 = ftf.paragraphs[0]
        fp1.text = f"{item['category']}: {item['headline']}"
        fp1.font.size = Pt(11.0)
        fp1.font.bold = True
        fp1.font.color.rgb = NAVY

        fp2 = ftf.add_paragraph()
        fp2.text = item["detail"]
        fp2.font.size = Pt(9.0)
        fp2.font.color.rgb = INK

        y_pos += row_h + Inches(0.07)

    # ---------------- Slide 3: Pooled Segment Summary Table ----------------
    if segment_summary is not None and not segment_summary.empty:
        seg_rows = [
            [
                str(r.segment),
                f"{int(r.account_snapshot_count):,}",
                f"{int(r.defaults):,}",
                f"{r.odr:.2%}" if pd.notna(r.odr) else "—",
                f"{r.account_share:.2%}" if pd.notna(r.account_share) else "—"
            ]
            for r in segment_summary[["segment", "account_snapshot_count", "defaults", "odr", "account_share"]].itertuples(index=False)
        ]
        add_styled_table_slide(
            title_text=f"Pooled Segment Risk Profile · {variable}",
            subtitle_text="Aggregated observations, defaults, ODR, and population share across selected snapshots",
            headers=["Segment", "Observations", "Defaults", "Observed Default Rate (ODR)", "Population Share"],
            rows_data=seg_rows,
            font_size=10.5
        )

    # ---------------- Slide 4: Decision Boundaries / Category Mapping ----------------
    if mapping_df is not None and not mapping_df.empty:
        mp_cols = [c for c in ["segment", "cutoff", "category"] if c in mapping_df.columns]
        mp_clean = mapping_df[mp_cols].drop_duplicates().copy()
        if not mp_clean.empty:
            headers_map = {
                "segment": "Segment / Boundary",
                "cutoff": "Numeric Cut-off Threshold",
                "category": "Category Value"
            }
            mp_headers = [headers_map.get(c, c.title()) for c in mp_cols]
            mp_rows = []
            for row in mp_clean.itertuples(index=False):
                formatted = []
                for col_name, val in zip(mp_cols, row):
                    if col_name == "cutoff" and pd.notna(val):
                        formatted.append(f"{float(val):.6g}")
                    else:
                        formatted.append("—" if pd.isna(val) else str(val))
                mp_rows.append(formatted)

            add_styled_table_slide(
                title_text=f"Decision Boundaries & Category Mapping · {variable}",
                subtitle_text=f"Unified segmentation rules applied across snapshots ({overview_dict.get('segmentation_rule_mode', '')})",
                headers=mp_headers,
                rows_data=mp_rows,
                font_size=10.0,
                max_rows=14
            )

    # ---------------- Slide 5: Consecutive-Segment ODR Ratio Summary ----------------
    if ratio_summary_df is not None and not ratio_summary_df.empty:
        req_cols = [
            "segment_ratio_pair", "numerator_band", "denominator_band",
            "mean_ratio", "min_ratio", "max_ratio", "std_dev", "snapshots_above_1x"
        ]
        if all(c in ratio_summary_df.columns for c in req_cols):
            rat_rows = [
                [
                    str(r.segment_ratio_pair),
                    str(r.numerator_band),
                    str(r.denominator_band),
                    f"{r.mean_ratio:.2f}x" if pd.notna(r.mean_ratio) else "—",
                    f"{r.min_ratio:.2f}x" if pd.notna(r.min_ratio) else "—",
                    f"{r.max_ratio:.2f}x" if pd.notna(r.max_ratio) else "—",
                    f"{r.std_dev:.2f}x" if pd.notna(r.std_dev) else "—",
                    str(r.snapshots_above_1x)
                ]
                for r in ratio_summary_df[req_cols].itertuples(index=False)
            ]
            add_styled_table_slide(
                title_text=f"Consecutive-Segment ODR Separation Summary · {variable}",
                subtitle_text="Relative ODR ratios between adjacent segments (Higher-ODR / Lower-ODR) with cutoff/category bands",
                headers=[
                    "Ratio Pair", "Numerator Band", "Denominator Band",
                    "Mean", "Min", "Max", "Std Dev", "Snaps > 1x"
                ],
                rows_data=rat_rows,
                font_size=9.5,
                max_rows=12
            )

    # ---------------- Slide 6: Population Concentration (HHI & Normalized HHI) ----------------
    if hhi_df is not None and not hhi_df.empty:
        hhi_rows = [
            [
                str(r.snapshot),
                f"{int(r.segments)}",
                f"{int(r.population):,}",
                f"{r.hhi:.4f}",
                f"{r.hhi_10000:,.1f}",
                f"{r.normalized_hhi:.4f}" if pd.notna(r.normalized_hhi) else "—"
            ]
            for r in hhi_df[["snapshot", "segments", "population", "hhi", "hhi_10000", "normalized_hhi"]].itertuples(index=False)
        ]
        add_styled_table_slide(
            title_text=f"Population Concentration (HHI & Normalized HHI) · {variable}",
            subtitle_text="Snapshot-level Herfindahl-Hirschman Index (0–1 and 0–10,000 scales) and Normalized HHI (H*)",
            headers=["Snapshot", "Segments (K)", "Population", "HHI (0–1)", "HHI (0–10,000)", "Normalized HHI (H*)"],
            rows_data=hhi_rows,
            font_size=10.0,
            max_rows=14
        )

    # ---------------- Slide 7: Population Stability Index (PSI) ----------------
    if psi_df is not None and not psi_df.empty:
        psi_rows = [
            [
                str(r.snapshot),
                str(r.base_snapshot),
                f"{int(r.population):,}",
                f"{r.psi:.4f}",
                str(r.status)
            ]
            for r in psi_df[["snapshot", "base_snapshot", "population", "psi", "status"]].itertuples(index=False)
        ]
        add_styled_table_slide(
            title_text=f"Population Stability Index (PSI) · {variable}",
            subtitle_text=f"Segment population drift vs. baseline snapshot '{psi_base_snapshot}' (<0.10 Stable, 0.10–0.25 Watch, ≥0.25 Review)",
            headers=["Snapshot", "Baseline Snapshot", "Population", "PSI", "Stability Status"],
            rows_data=psi_rows,
            font_size=10.0,
            max_rows=14
        )

    # ---------------- Slide 8+: Diagnostic Chart Slides ----------------
    embedded_charts = 0
    for _slug, chart_title, fig in figures:
        slide = prs.slides.add_slide(blank_layout)
        add_header_footer(slide, chart_title)
        try:
            img_bytes = fig.to_image(format="png", width=1200, height=560, scale=2)
            slide.shapes.add_picture(io.BytesIO(img_bytes), Inches(0.55), Inches(1.22), width=Inches(12.2))
            embedded_charts += 1
        except Exception:
            note = slide.shapes.add_textbox(Inches(1.0), Inches(3.2), Inches(11.3), Inches(1.0))
            np_p = note.text_frame.paragraphs[0]
            np_p.text = "Static PNG chart unavailable. Install kaleido (pip install kaleido==0.2.1) to embed chart images."
            np_p.alignment = PP_ALIGN.CENTER
            np_p.font.size = Pt(14)
            np_p.font.color.rgb = MUTED

    out = io.BytesIO()
    prs.save(out)
    return out.getvalue(), embedded_charts


# --------------------------- Header & Sidebar ---------------------------

st.markdown("""
<div class="hero">
  <div class="hero-top">
    <div class="eyebrow"><span class="eyebrow-dot"></span>Credit Risk Model Governance &amp; Analytics</div>
    <div class="hero-chip">Pooled CART · WoE / IV · AUC &amp; Gini · χ² · HHI · PSI</div>
  </div>
  <h1>Portfolio Segmentation Studio</h1>
  <p>Fit pooled decision-tree splits across all selected snapshots to obtain unified IV, AUC &amp; Gini rankings, apply expert overrides or single-snapshot refits, and validate cohort heterogeneity, concentration, and population stability over time.</p>
</div>
""", unsafe_allow_html=True)

ANALYTICAL_VIEWS = [
    "📊 Leaderboard & Rank Consistency",
    "🎛️ Segment Explorer & Overrides",
    "📈 Monitoring & Crossovers",
    "🧪 Statistical Validation"
]

with st.sidebar:
    st.markdown('<div class="sidebar-brand">◈ Segmentation Studio</div><div class="sidebar-sub">RISK ANALYTICS WORKBENCH</div>', unsafe_allow_html=True)
    st.markdown("#### 01 / Portfolio Dataset")
    uploaded = st.file_uploader(
        "Upload portfolio file",
        type=SUPPORTED_FORMATS,
        help="CSV, Excel, SAS7BDAT, SAS XPORT, Parquet, Feather, Stata, SPSS, JSON, Pickle or RDS."
    )
    st.markdown("#### 02 / Pooled Tree Constraints")
    n_segments = st.number_input("Maximum non-missing segments", min_value=2, max_value=12, value=4)
    min_leaf = st.number_input("Minimum pooled accounts per leaf", min_value=10, max_value=1000000, value=100, step=10)
    st.caption("CART fits once across all selected snapshots combined; nulls form an additional 'Missing' segment.")
    st.markdown("#### 03 / Display Preferences")
    show_heatmap = st.toggle("Show ODR risk heatmap", value=True)
    show_population = True

    if "results" in st.session_state:
        st.markdown("#### 04 / Analytical Views")
        active_view = st.radio(
            "Select analytical view",
            options=ANALYTICAL_VIEWS,
            index=0,
            label_visibility="collapsed",
            key="sidebar_analytical_view"
        )
    else:
        active_view = ANALYTICAL_VIEWS[0]

if uploaded is None:
    st.markdown("""
    <div class="onboarding-card">
      <h3 style="margin-top:0;margin-bottom:6px;">Ready for Portfolio Ingestion</h3>
      <p style="color:#64748B;font-size:14px;margin-bottom:0;">
        Upload a loan-level or account-snapshot dataset from the left panel. Supported formats include
        <strong>SAS7BDAT, XPT, Parquet, Feather, CSV, Excel, Stata, SPSS, JSON, Pickle, and RDS</strong>.
      </p>
      <div class="onboarding-grid">
        <div class="onboarding-step">
          <div class="onboarding-step-num">STEP 01</div>
          <div class="onboarding-step-title">Schema &amp; Target Mapping</div>
          <div class="onboarding-step-desc">Define your binary default flag, observation snapshot date, and variable measurement types.</div>
        </div>
        <div class="onboarding-step">
          <div class="onboarding-step-num">STEP 02</div>
          <div class="onboarding-step-title">Pooled CART Partitioning</div>
          <div class="onboarding-step-desc">Fit one optimal tree across all selected snapshots at once to derive a single global IV, AUC, and Gini per variable.</div>
        </div>
        <div class="onboarding-step">
          <div class="onboarding-step-num">STEP 03</div>
          <div class="onboarding-step-title">Overrides &amp; Baseline Refit</div>
          <div class="onboarding-step-desc">Customize numeric thresholds / category groups or refit splits on a single development snapshot.</div>
        </div>
        <div class="onboarding-step">
          <div class="onboarding-step-num">STEP 04</div>
          <div class="onboarding-step-title">Statistical Audit &amp; Export</div>
          <div class="onboarding-step-desc">Test Pearson χ² heterogeneity, track HHI concentration, PSI drift &amp; ODR ratios, and export workbooks, PowerPoint decks, plots, and findings.</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# --------------------------- File Loading & Optional Pre-Filter ---------------------------

file_ext = uploaded.name.lower().rsplit(".", 1)[-1] if "." in uploaded.name else ""
excel_sheet = 0
text_delimiter = "Auto-detect"
text_encoding = "Auto-detect"

if file_ext in {"xlsx", "xls"}:
    try:
        uploaded.seek(0)
        excel_book = pd.ExcelFile(uploaded)
        sheet_names = excel_book.sheet_names
        excel_sheet = st.selectbox("Select Excel worksheet", sheet_names, index=0)
    except Exception as exc:
        st.error(f"Unable to inspect Excel worksheets: {exc}")
        st.stop()
elif file_ext in {"csv", "tsv", "txt"}:
    with st.expander("Text file import options", expanded=False):
        c_del, c_enc = st.columns(2)
        with c_del:
            text_delimiter = st.selectbox("Delimiter", ["Auto-detect", "Comma", "Tab", "Semicolon", "Pipe"])
        with c_enc:
            text_encoding = st.selectbox("Character encoding", ["Auto-detect", "utf-8", "utf-8-sig", "cp1252", "latin1"])

try:
    raw_data = load_portfolio_file(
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

if raw_data.empty or len(raw_data.columns) < 3:
    st.error("Upload a non-empty dataset with at least three columns.")
    st.stop()

# Optional pre-analysis input data filtering
data, input_filter_sig = apply_optional_input_filters(raw_data)

# --------------------------- 01. Dataset Overview ---------------------------

section("01 · Dataset overview", f"Loaded {uploaded.name} — verify row counts, schema completeness, and sample records.")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Observations", f"{len(data):,}")
m2.metric("Variables", f"{len(data.columns):,}")
m3.metric("Duplicate records", f"{data.duplicated().sum():,}")
m4.metric("Missing cells", f"{data.isna().sum().sum():,}")
with st.expander("Preview active dataset records (first 30 rows)", expanded=False):
    st.dataframe(data.head(30), use_container_width=True, hide_index=True)

# --------------------------- 02. Portfolio Configuration ---------------------------

section("02 · Portfolio configuration", "Map the binary default indicator, snapshot timeline, and candidate predictor types.")
a, b = st.columns(2)
with a:
    target_col = st.selectbox("Default indicator", options=list(data.columns), help="A binary field such as 0/1.")
with b:
    snapshot_col = st.selectbox("Snapshot indicator", options=[c for c in data.columns if c != target_col])

values = list(pd.Series(data[target_col].dropna().unique()).tolist())
if len(values) != 2:
    st.error("The selected default indicator must have exactly two non-null values.")
    st.stop()

common = [v for v in values if str(v).strip().lower() in {"1", "1.0", "bad", "default", "yes", "y", "true", "t"}]
suggested = common[0] if common else values[-1]
a, b = st.columns(2)
with a:
    default_value = st.selectbox("Value representing default", values, index=values.index(suggested))
with b:
    st.metric("Overall Portfolio ODR", f"{(data[target_col] == default_value).mean():.2%}")

if not pd.api.types.is_datetime64_any_dtype(data[snapshot_col]):
    if not pd.api.types.is_numeric_dtype(data[snapshot_col]):
        parsed = pd.to_datetime(data[snapshot_col], errors="coerce")
        if parsed.notna().mean() > .95:
            data[snapshot_col] = parsed.dt.strftime("%Y-%m-%d")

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
    odr_snapshot_fig = px.line(
        snapshot_odr,
        x="snapshot_label",
        y="odr",
        markers=True,
        custom_data=["total_observations", "total_defaults"],
        labels={"snapshot_label": "Snapshot", "odr": "Portfolio ODR"},
        title="Baseline portfolio observed default rate (ODR) across snapshots"
    )
    odr_snapshot_fig.update_yaxes(tickformat=".2%")
    odr_snapshot_fig.update_traces(
        line=dict(color="#1D4ED8", width=2.5),
        marker=dict(size=7, color="#1D4ED8"),
        hovertemplate="Snapshot: %{x}<br>ODR: %{y:.2%}<br>Observations: %{customdata[0]:,}<br>Defaults: %{customdata[1]:,}<extra></extra>"
    )
    styled_plot(odr_snapshot_fig, 340)
else:
    st.info("No valid target and snapshot observations are available to plot portfolio ODR.")

auto = classify_columns(data, target_col, snapshot_col)
candidate_cols = list(auto)
type_options = ["continuous", "categorical", "date", "identifier", "constant", "exclude"]
with st.expander("Variable classification and overrides", expanded=True):
    st.caption("Review automatic types. Identifiers, dates, constants, and excluded variables are omitted from segmentation.")
    overrides = {}
    if not candidate_cols:
        st.warning("No candidate variables found.")
    for start in range(0, len(candidate_cols), 3):
        cols = st.columns(3)
        for j, name in enumerate(candidate_cols[start:start + 3]):
            with cols[j]:
                overrides[name] = st.selectbox(name, type_options, index=type_options.index(auto[name]), key=f"kind_{name}")

eligible = [c for c, t in overrides.items() if t in {"continuous", "categorical"}]
with st.container(border=True):
    st.markdown("**Analysis scope**")
    sc1, sc2 = st.columns(2)
    with sc1:
        selected_variables = st.multiselect(
            "Variables to segment",
            options=eligible,
            default=eligible,
            help="Select only the variables you want to include in this run."
        )
    with sc2:
        snapshot_values = sorted(data[snapshot_col].dropna().unique(), key=str)
        selected_snapshots = st.multiselect(
            "Snapshots to include",
            options=snapshot_values,
            default=snapshot_values,
            format_func=str,
            help="All selected snapshots are pooled together to fit one unified CART decision tree per variable."
        )

st.markdown(" ")
run = st.button("Run pooled segmentation analysis", type="primary", use_container_width=True)
config_key = (
    uploaded.name, uploaded.size, input_filter_sig, target_col, snapshot_col, str(default_value),
    int(n_segments), int(min_leaf), tuple(sorted(overrides.items())),
    tuple(map(str, selected_variables)), tuple(map(str, selected_snapshots))
)

if run:
    usable = list(selected_variables)
    if not usable:
        st.warning("Select at least one continuous or categorical variable.")
        st.stop()
    if not selected_snapshots:
        st.warning("Select at least one snapshot.")
        st.stop()
    global_rows, summaries, details, mappings, errors = [], [], [], [], []
    with st.spinner("Fitting pooled CART splits across all selected snapshots..."):
        bar = st.progress(0, text="Preparing pooled segmentation...")
        scoped_data = data[data[snapshot_col].isin(selected_snapshots)].copy()
        for i, var in enumerate(usable):
            try:
                g_row, s, d, m = process_variable(
                    scoped_data, var, overrides[var], target_col, snapshot_col,
                    int(n_segments), int(min_leaf), default_value
                )
                if g_row is not None:
                    global_rows.append(g_row)
                summaries.extend(s)
                details.extend(d)
                mappings.extend(m)
            except Exception as exc:
                errors.append(f"{var}: {exc}")
            bar.progress((i + 1) / len(usable), text=f"Processed {i + 1}/{len(usable)} variables")
        bar.empty()
    if errors:
        with st.expander(f"{len(errors)} variable(s) could not be processed"):
            for error in errors:
                st.warning(error)
    summary = pd.DataFrame(summaries)
    if summary.empty or not global_rows:
        st.error("No eligible segments were created. Try reducing the minimum pooled accounts per leaf.")
        st.stop()
    detail = pd.DataFrame(details)
    mapping = pd.DataFrame(mappings)

    ranking = (
        pd.DataFrame(global_rows)
        .sort_values("iv", ascending=False)
        .reset_index(drop=True)
    )
    ranking.insert(0, "rank", range(1, len(ranking) + 1))
    st.session_state["results"] = {
        "summary": summary, "detail": detail, "mapping": mapping,
        "ranking": ranking, "config": config_key
    }
    st.session_state["manual_results_by_variable"] = {}
    st.session_state.pop("visual_export_cache", None)
    st.rerun()

if "results" not in st.session_state:
    st.info("Configure your target, snapshot, and candidate variables above, then click **Run pooled segmentation analysis**.")
    st.stop()
if st.session_state["results"]["config"] != config_key:
    st.warning("Input data filters or configuration parameters have changed since the last run. Click **Run pooled segmentation analysis** to refresh results.")
    st.stop()

# --------------------------- 03. Segmentation Intelligence ---------------------------

res = st.session_state["results"]
summary, detail, mapping, ranking = res["summary"], res["detail"], res["mapping"], res["ranking"]
st.divider()
section("03 · Segmentation intelligence", "CART splits are fitted across all selected snapshots combined to yield a single IV, AUC, and Gini per variable.")

with st.expander("Global result filters & active variable focus", expanded=True):
    f1, f2, f3 = st.columns([2, 2, 2])
    with f1:
        result_variables = st.multiselect(
            "Filter variables in view",
            options=ranking["variable"].tolist(),
            default=ranking["variable"].tolist(),
            key="result_variable_filter"
        )
    with f2:
        result_snapshots = st.multiselect(
            "Filter snapshots in view",
            options=sorted(summary["snapshot"].unique(), key=str),
            default=sorted(summary["snapshot"].unique(), key=str),
            format_func=str,
            key="result_snapshot_filter"
        )
    filtered_summary = summary[summary["variable"].isin(result_variables) & summary["snapshot"].isin(result_snapshots)]
    filtered_detail = detail[detail["variable"].isin(result_variables) & detail["snapshot"].isin(result_snapshots)]
    filtered_ranking = ranking[ranking["variable"].isin(result_variables)]
    if filtered_summary.empty:
        st.warning("The current result filters contain no observations. Select at least one variable and snapshot.")
        st.stop()
    with f3:
        analysis_variable = st.selectbox(
            "Active variable for deep-dive",
            options=filtered_ranking["variable"].tolist(),
            index=0,
            key="analysis_variable",
            help="Controls all variable-specific diagnostics, baseline-snapshot refits, manual overrides, statistical tests, and single-variable exports."
        )

# Resolve active downstream state (custom/refit override if applied, else Pooled CART)
active_manual = st.session_state.get("manual_results_by_variable", {}).get(analysis_variable)
if active_manual:
    downstream_summary = active_manual["summary"]
    downstream_detail = active_manual["detail"]
    downstream_mapping = active_manual["mapping"]
else:
    downstream_summary = summary
    downstream_detail = detail
    downstream_mapping = mapping

# Compute single pooled IV, AUC, and Gini for the active variable under the active rule
active_var_row = filtered_ranking[filtered_ranking["variable"] == analysis_variable].iloc[0]
active_var_detail_all = downstream_detail[downstream_detail["variable"] == analysis_variable]
if active_manual and not active_var_detail_all.empty:
    pooled_seg_agg = (
        active_var_detail_all.groupby("segment", dropna=False)
        .agg(count=("count", "sum"), defaults=("defaults", "sum"))
        .reset_index()
    )
    n_good_tot = float((pooled_seg_agg["count"] - pooled_seg_agg["defaults"]).sum())
    n_bad_tot = float(pooled_seg_agg["defaults"].sum())
    k_bins = max(len(pooled_seg_agg), 1)
    dg = ((pooled_seg_agg["count"] - pooled_seg_agg["defaults"]) + 0.5) / (n_good_tot + 0.5 * k_bins)
    db = (pooled_seg_agg["defaults"] + 0.5) / (n_bad_tot + 0.5 * k_bins)
    active_iv = float(((dg - db) * np.log(dg / db)).sum())
    active_auc, active_gini = auc_gini_from_counts(pooled_seg_agg["count"], pooled_seg_agg["defaults"])
else:
    active_iv = float(active_var_row["iv"])
    active_auc = float(active_var_row["auc"]) if pd.notna(active_var_row["auc"]) else np.nan
    active_gini = float(active_var_row["gini"]) if pd.notna(active_var_row["gini"]) else np.nan

iv_label, iv_badge_cls = iv_strength_badge(active_iv)
if active_manual:
    source_label = active_manual.get("source_label", "Manual Rule Active")
    mode_badge = f'<span class="risk-badge badge-amber">{html.escape(source_label)}</span>'
else:
    mode_badge = '<span class="risk-badge badge-teal">Pooled CART Cuts (All Snapshots)</span>'

a, b, c, d, e = st.columns(5)
a.metric("Variables in view", len(filtered_ranking))
b.metric("Snapshots in view", filtered_summary["snapshot"].nunique())
c.metric("Pooled IV", f"{active_iv:.3f}")
d.metric("Pooled ROC-AUC", f"{active_auc:.3f}" if pd.notna(active_auc) else "—")
e.metric("Pooled Gini", f"{active_gini:.3f}" if pd.notna(active_gini) else "—")

st.markdown(f"""
<div class="context-ribbon">
  <div class="context-ribbon-title">
    Active View: <strong>{html.escape(str(active_view))}</strong>
    &nbsp;|&nbsp; Deep-Dive Variable: <strong>{html.escape(str(analysis_variable))}</strong>
    ({html.escape(str(active_var_row['type']))})
  </div>
  <div>
    <span class="risk-badge {iv_badge_cls}">Pooled IV: {active_iv:.3f} · {iv_label}</span>
    &nbsp;{mode_badge}
  </div>
</div>
""", unsafe_allow_html=True)

# Precompute shared downstream diagnostics so exports remain available from any sidebar view
manual_summary = downstream_summary[downstream_summary["variable"] == analysis_variable].copy().sort_values("snapshot", key=lambda col: col.astype(str))
manual_detail = downstream_detail[downstream_detail["variable"] == analysis_variable].copy()
manual_detail["snapshot_label"] = manual_detail["snapshot"].astype(str)
manual_summary["snapshot_label"] = manual_summary["snapshot"].astype(str)

share_data = manual_detail.copy()
if not share_data.empty:
    share_totals = share_data.groupby("snapshot", as_index=False)["count"].sum().rename(columns={"count": "snapshot_total"})
    share_data = share_data.merge(share_totals, on="snapshot", how="left")
    share_data["account_share"] = np.where(share_data["snapshot_total"] > 0, share_data["count"] / share_data["snapshot_total"], 0)
    share_data["account_share_pct"] = share_data["account_share"] * 100
    share_data["snapshot_label"] = share_data["snapshot"].astype(str)

test_detail = downstream_detail[downstream_detail["variable"] == analysis_variable].copy()
overall = homogeneity_chi_square(test_detail)
snapshot_results = []
for snap in sorted(test_detail["snapshot"].dropna().unique(), key=str):
    result = homogeneity_chi_square(test_detail, snapshot_value=snap)
    if result is not None:
        snapshot_results.append({
            "snapshot": snap, "chi_square": result["chi_square"],
            "degrees_freedom": result["degrees_freedom"], "p_value": result["p_value"],
            "segments_tested": result["segments_tested"], "observations": result["observations"],
            "minimum_expected_count": result["minimum_expected_count"],
            "expected_below_5_cells": result["expected_below_5_cells"]
        })
snap_tests = pd.DataFrame(snapshot_results)

box_data = test_detail.copy()
if not box_data.empty:
    box_data["snapshot_label"] = box_data["snapshot"].astype(str)
    box_data["odr_pct"] = box_data["odr"] * 100

ratio_df, ratio_summary_df = compute_consecutive_segment_ratios(
    test_detail,
    mapping_df=downstream_mapping,
    variable=analysis_variable,
    kind=overrides.get(analysis_variable, "continuous")
)

hhi_df, overall_hhi = compute_hhi_over_snapshots(test_detail)

psi_snaps = sorted(test_detail["snapshot"].dropna().unique(), key=str)
psi_base_key = f"psi_base_snapshot_{analysis_variable}"
if psi_snaps:
    if psi_base_key not in st.session_state or st.session_state[psi_base_key] not in psi_snaps:
        st.session_state[psi_base_key] = psi_snaps[-1]  # Default to last snapshot
    selected_psi_base = st.session_state[psi_base_key]
else:
    selected_psi_base = None

psi_df, psi_detail_df, psi_base_snapshot = compute_psi_over_snapshots(
    test_detail, base_snapshot=selected_psi_base
)

# ==================== VIEW 1: LEADERBOARD & RANK CONSISTENCY ====================
if active_view == ANALYTICAL_VIEWS[0]:
    st.markdown("### Variable predictive power leaderboard (Pooled across all snapshots)")
    st.caption("Each variable's decision tree is fitted once using all selected snapshots combined, yielding a single IV, ROC-AUC, and Gini.")
    rank_metric = st.radio(
        "Rank variables by",
        ["Information Value (IV)", "ROC-AUC", "Gini"],
        horizontal=True
    )
    rank_col = {
        "Information Value (IV)": "iv",
        "ROC-AUC": "auc",
        "Gini": "gini"
    }[rank_metric]
    rank_view = filtered_ranking.sort_values(rank_col, ascending=True)
    fig = px.bar(
        rank_view, x=rank_col, y="variable", color="type", orientation="h",
        color_discrete_map={"continuous": "#1D4ED8", "categorical": "#0D9488"},
        labels={rank_col: rank_metric, "variable": ""},
        title=f"Pooled {rank_metric} by variable (All snapshots combined)"
    )
    if rank_col == "auc":
        fig.update_xaxes(range=[0.45, 1.0])
    styled_plot(fig, max(350, 56 * len(rank_view) + 100))

    display_ranking = filtered_ranking.sort_values(rank_col, ascending=False).copy()
    display_ranking["rank"] = range(1, len(display_ranking) + 1)
    display_ranking["predictive_power"] = display_ranking["iv"].apply(lambda x: iv_strength_badge(x)[0])
    st.dataframe(
        display_ranking[["rank", "variable", "type", "iv", "auc", "gini", "segments", "snapshots_processed", "population", "defaults", "predictive_power"]],
        hide_index=True,
        use_container_width=True,
        column_config={
            "rank": st.column_config.NumberColumn("Rank", format="%d"),
            "variable": st.column_config.TextColumn("Variable"),
            "type": st.column_config.TextColumn("Type"),
            "iv": st.column_config.ProgressColumn(
                "IV", format="%.4f", min_value=0.0,
                max_value=max(float(display_ranking["iv"].max()), 0.5)
            ),
            "auc": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
            "gini": st.column_config.NumberColumn("Gini", format="%.4f"),
            "segments": st.column_config.NumberColumn("Segments", format="%d"),
            "snapshots_processed": st.column_config.NumberColumn("Snapshots", format="%d"),
            "population": st.column_config.NumberColumn("Observations", format="%d"),
            "defaults": st.column_config.NumberColumn("Defaults", format="%d"),
            "predictive_power": st.column_config.TextColumn("IV Band")
        }
    )

    st.divider()
    st.markdown(f"### Snapshot-by-snapshot performance of pooled cuts · `{analysis_variable}`")
    iv_view = filtered_summary[filtered_summary["variable"] == analysis_variable].copy()
    iv_view = iv_view.assign(snapshot_label=iv_view["snapshot"].astype(str))

    tr1, tr2 = st.columns(2)
    with tr1:
        fig2 = px.line(
            iv_view, x="snapshot_label", y="iv", markers=True,
            labels={"snapshot_label": "Snapshot", "iv": "Information Value"},
            title=f"Information Value across snapshots · {analysis_variable}"
        )
        fig2.update_traces(name=analysis_variable, showlegend=False, line=dict(color="#1D4ED8", width=2.5))
        styled_plot(fig2, 360)

    with tr2:
        if "auc" in iv_view.columns and "gini" in iv_view.columns:
            build_auc_gini_figure(
                iv_view,
                title_text=f"Segment ROC-AUC & Gini across snapshots · {analysis_variable}",
                height=360
            )
        else:
            st.info("AUC and Gini metrics are unavailable for this run.")

    snap_cols = [c for c in ["snapshot", "iv", "auc", "gini", "population", "segments"] if c in iv_view.columns]
    st.dataframe(
        iv_view[snap_cols].sort_values("snapshot").style.format(
            {"iv": "{:.4f}", "auc": "{:.4f}", "gini": "{:.4f}"}
        ),
        hide_index=True, use_container_width=True
    )

    st.divider()
    st.markdown(f"### Segment performance & rank ordering · `{analysis_variable}`")
    segment_data = filtered_detail[filtered_detail["variable"] == analysis_variable].copy()
    if segment_data.empty:
        st.info("No segment-level results are available for this variable in the selected snapshots.")
    else:
        totals = (
            segment_data.groupby("segment", dropna=False)
            .agg(total_count=("count", "sum"), total_defaults=("defaults", "sum"))
            .reset_index()
        )
        totals["overall_odr"] = np.where(totals["total_count"] > 0, totals["total_defaults"] / totals["total_count"], np.nan)
        denom = totals["total_count"].sum()
        totals["share_of_observations"] = totals["total_count"] / denom if denom else np.nan
        totals = totals.sort_values("overall_odr", ascending=False)
        totals.insert(0, "overall_risk_rank", range(1, len(totals) + 1))
        st.markdown("**1. Pooled segment totals across selected snapshots**")
        st.caption("Counts are summed across snapshots using the unified pooled CART segment boundaries.")
        st.dataframe(
            totals[["overall_risk_rank", "segment", "total_count", "total_defaults", "overall_odr", "share_of_observations"]]
            .style.format({"overall_odr": "{:.2%}", "share_of_observations": "{:.2%}"}),
            hide_index=True, use_container_width=True
        )

        st.markdown("**2. Snapshot risk rank matrix**")
        ranked = segment_data.copy()
        ranked["risk_rank"] = ranked.groupby("snapshot")["odr"].rank(method="min", ascending=False)
        ranked["snapshot_label"] = ranked["snapshot"].astype(str)
        rank_pivot = ranked.pivot_table(index="segment", columns="snapshot_label", values="risk_rank", aggfunc="first")
        st.caption("Rank 1 denotes the highest-ODR (riskiest) segment within that snapshot.")
        st.dataframe(rank_pivot, use_container_width=True)
        if rank_pivot.shape[1] >= 2:
            rank_corrs = []
            cols = list(rank_pivot.columns)
            for prev, curr in zip(cols[:-1], cols[1:]):
                pair = rank_pivot[[prev, curr]].dropna()
                if len(pair) >= 2 and pair[prev].nunique() > 1 and pair[curr].nunique() > 1:
                    corr = pair[prev].corr(pair[curr], method="spearman")
                    rank_corrs.append({
                        "from_snapshot": prev, "to_snapshot": curr,
                        "spearman_rank_correlation": corr, "segments_compared": len(pair)
                    })
            if rank_corrs:
                rc = pd.DataFrame(rank_corrs)
                avg_corr = rc["spearman_rank_correlation"].mean()
                st.metric("Average adjacent-snapshot Spearman rank correlation", f"{avg_corr:.3f}")
                st.dataframe(rc, hide_index=True, use_container_width=True)
            else:
                st.info("Not enough common segments with differing ranks to calculate adjacent-snapshot rank correlation.")
        else:
            st.info("At least two snapshots are needed to assess ranking consistency.")

        st.markdown("**3. Snapshot-wise ODR trajectory (Pooled CART segments)**")
        odr_plot = segment_data.copy()
        odr_plot["snapshot_label"] = odr_plot["snapshot"].astype(str)
        odr_plot["odr_pct"] = odr_plot["odr"] * 100
        odr_fig = px.line(
            odr_plot, x="snapshot_label", y="odr_pct", color="segment", markers=True,
            labels={"snapshot_label": "Snapshot", "odr_pct": "ODR (%)", "segment": "Segment"},
            title=f"Segment ODR across snapshots · {analysis_variable}"
        )
        styled_plot(odr_fig, 440)

# ==================== VIEW 2: SEGMENT EXPLORER & OVERRIDES ====================
elif active_view == ANALYTICAL_VIEWS[1]:
    variable = analysis_variable
    sub = downstream_summary[downstream_summary["variable"] == variable].copy()
    variable_detail = downstream_detail[downstream_detail["variable"] == variable].copy()
    snapshots = sorted(sub["snapshot"].unique(), key=str)

    total_observations = int(sub["population"].sum())
    total_defaults = int(sub["defaults"].sum()) if "defaults" in sub.columns else int(variable_detail["defaults"].sum())
    overall_odr = total_defaults / total_observations if total_observations else np.nan

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Pooled IV", f"{active_iv:.4f}" if pd.notna(active_iv) else "—")
    c2.metric("Pooled Gini", f"{active_gini:.4f}" if pd.notna(active_gini) else "—")
    c3.metric("Total observations", f"{total_observations:,}")
    c4.metric("Total defaults", f"{total_defaults:,}")
    c5.metric("Pooled ODR", f"{overall_odr:.2%}" if pd.notna(overall_odr) else "—")

    if not active_manual:
        st.info("Currently displaying **Pooled CART Cuts** fitted across all selected snapshots combined. These boundaries are already uniform across every snapshot.")

    overall_seg = (
        variable_detail.groupby("segment", dropna=False)
        .agg(count=("count", "sum"), defaults=("defaults", "sum"))
        .reset_index()
    )
    overall_seg["odr"] = np.where(overall_seg["count"] > 0, overall_seg["defaults"] / overall_seg["count"], np.nan)
    overall_seg["population_share"] = overall_seg["count"] / overall_seg["count"].sum() if overall_seg["count"].sum() else 0
    overall_seg["odr_pct"] = overall_seg["odr"] * 100

    metric_choice = st.radio("Segment chart metric", ["ODR", "Account count", "Population share"], horizontal=True, key="explorer_metric")
    metric_map = {
        "ODR": ("odr_pct", "ODR (%)"),
        "Account count": ("count", "Account-snapshot observations"),
        "Population share": ("population_share", "Population share")
    }
    y_col, y_label = metric_map[metric_choice]
    fig = px.bar(
        overall_seg, x="segment", y=y_col,
        text_auto=".2f" if metric_choice != "Account count" else True,
        color="segment",
        title=f"Pooled {metric_choice} by segment · {variable}",
        labels={y_col: y_label, "segment": "Segment"}
    )
    fig.update_layout(showlegend=False)
    if metric_choice == "Population share":
        fig.update_yaxes(tickformat=".0%")
    styled_plot(fig, 360)

    display_cols = ["segment", "count", "defaults", "odr", "population_share"]
    if not show_population:
        display_cols.remove("population_share")
    st.dataframe(
        overall_seg[display_cols].style.format({"odr": "{:.2%}", "population_share": "{:.2%}"}),
        hide_index=True, use_container_width=True
    )

    col_map1, col_map2 = st.columns(2)
    with col_map1:
        st.markdown("**Unified decision boundaries / category mapping**")
        if not downstream_mapping.empty:
            mp = downstream_mapping[downstream_mapping["variable"] == variable].copy()
            if not mp.empty:
                dedup_cols = [c for c in ["segment", "cutoff", "category"] if c in mp.columns]
                st.dataframe(mp[dedup_cols].drop_duplicates(), hide_index=True, use_container_width=True)
            else:
                st.info("No split mapping was generated for this variable.")
        else:
            st.info("No cut-off mapping was generated.")

    with col_map2:
        if overrides.get(variable, "continuous") == "continuous":
            st.markdown("**Numeric intervals by snapshot**")
            interval_rows = []
            for snap in snapshots:
                raw_values = pd.to_numeric(data.loc[data[snapshot_col] == snap, variable], errors="coerce").dropna()
                cut_rows = downstream_mapping[(downstream_mapping["variable"] == variable) & (downstream_mapping["snapshot"] == snap)] if not downstream_mapping.empty and "cutoff" in downstream_mapping.columns else pd.DataFrame()
                cut_values = sorted(pd.to_numeric(cut_rows["cutoff"], errors="coerce").dropna().tolist()) if not cut_rows.empty else []
                if raw_values.empty:
                    continue
                edges = [-np.inf] + cut_values + [np.inf]
                labels = [f"S{i}" for i in range(1, len(edges))]
                assigned = pd.cut(raw_values, bins=edges, labels=labels, include_lowest=True)
                for i, label in enumerate(labels):
                    vals_in_bin = raw_values[assigned.astype(str) == label]
                    if len(vals_in_bin):
                        interval_rows.append({
                            "snapshot": snap, "segment": label,
                            "lower_cut": "-∞" if i == 0 else cut_values[i - 1],
                            "upper_cut": "∞" if i == len(labels) - 1 else cut_values[i],
                            "observed_min": float(vals_in_bin.min()),
                            "observed_max": float(vals_in_bin.max()),
                            "count": int(len(vals_in_bin))
                        })
            if interval_rows:
                st.dataframe(pd.DataFrame(interval_rows), hide_index=True, use_container_width=True)
            else:
                st.info("No non-missing numeric values are available in the selected snapshots.")

    st.divider()
    section("Boundary Overrides & Single-Snapshot Refit", "Customize numeric cut-offs / category groups, change Missing treatment, or fit CART splits on a single development snapshot.")

    variable_snapshots = sorted(variable_detail["snapshot"].dropna().unique(), key=str)
    missing_segments = sorted(variable_detail["segment"].astype(str).unique().tolist())
    missing_choices = ["Keep separate"] + [x for x in missing_segments if x != "Missing"]
    missing_target = st.selectbox(
        "Missing-value treatment (applies to both Baseline Snapshot Refit & Manual Overrides)",
        options=missing_choices,
        index=0,
        help="Keep missing values in a separate segment or merge them into an existing segment.",
        key=f"missing_merge_global_{variable}"
    )

    # --- 1. SINGLE-SNAPSHOT BASELINE REFIT & FREEZE ---
    with st.container(border=True):
        st.markdown("""
        <div class="freeze-banner">
          <div class="freeze-banner-title">❄️ Single-Snapshot Development Refit &amp; Freeze</div>
          <p class="freeze-banner-desc">Fit a fresh CART tree exclusively on one baseline development snapshot and apply its boundaries across all other snapshots for strict out-of-time validation.</p>
        </div>
        """, unsafe_allow_html=True)

        fz_col1, fz_btn_col, fz_reset_col = st.columns([2, 2, 1])
        with fz_col1:
            ref_snapshot = st.selectbox(
                "Development baseline snapshot",
                options=variable_snapshots,
                index=0,
                format_func=str,
                key=f"ref_snap_select_{variable}"
            )
        with fz_btn_col:
            st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            freeze_clicked = st.button(
                f"❄️ Fit on '{ref_snapshot}' & Freeze",
                type="primary",
                use_container_width=True,
                key=f"freeze_ref_btn_{variable}"
            )
        with fz_reset_col:
            st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            reset_clicked_top = st.button(
                "Reset to Pooled CART",
                use_container_width=True,
                disabled=not bool(active_manual),
                key=f"reset_manual_top_{variable}"
            )

        if reset_clicked_top:
            manual_results = st.session_state.get("manual_results_by_variable", {})
            manual_results.pop(variable, None)
            st.session_state["manual_results_by_variable"] = manual_results
            st.rerun()

        if freeze_clicked:
            try:
                if not variable_snapshots:
                    raise ValueError("No selected snapshots are available.")
                all_observed_cats = None
                if overrides.get(variable, "continuous") != "continuous":
                    all_observed_cats = (
                        data.loc[data[snapshot_col].isin(variable_snapshots), variable]
                        .dropna().astype(str).unique().tolist()
                    )
                scoped_data = data[data[snapshot_col].isin(selected_snapshots)].copy()
                ref_cuts, ref_cat_df, unseen_cats = fit_single_snapshot_rules(
                    scoped_data, variable, overrides[variable], target_col, snapshot_col,
                    ref_snapshot, int(n_segments), int(min_leaf), default_value,
                    all_categories=all_observed_cats
                )
                new_summaries, new_details, new_mappings = [], [], []
                for snap in variable_snapshots:
                    summary_row, detail_rows, mapping_rows = apply_manual_snapshot_segmentation(
                        data, variable, overrides[variable], target_col, snapshot_col, snap,
                        default_value, missing_target,
                        numeric_cutoffs=ref_cuts, category_mapping=ref_cat_df
                    )
                    new_summaries.append(summary_row)
                    new_details.extend(detail_rows)
                    new_mappings.extend(mapping_rows)

                manual_results = st.session_state.get("manual_results_by_variable", {})
                manual_results[variable] = {
                    "source_label": f"Frozen Dev Snapshot: {ref_snapshot}",
                    "summary": pd.concat([summary[summary["variable"] != variable], pd.DataFrame(new_summaries)], ignore_index=True),
                    "detail": pd.concat([detail[detail["variable"] != variable], pd.DataFrame(new_details)], ignore_index=True),
                    "mapping": pd.concat([mapping[mapping["variable"] != variable] if not mapping.empty else mapping, pd.DataFrame(new_mappings)], ignore_index=True)
                }
                st.session_state["manual_results_by_variable"] = manual_results
                msg = f"Fitted CART splits on '{ref_snapshot}' and froze across all {len(variable_snapshots)} snapshots."
                if unseen_cats:
                    msg += f" Note: {len(unseen_cats)} category(s) absent in '{ref_snapshot}' were assigned to S1: {', '.join(unseen_cats[:5])}."
                st.success(msg)
                st.rerun()
            except Exception as exc:
                st.error(f"Could not refit/freeze on baseline snapshot: {exc}")

    # --- 2. CUSTOM MANUAL OVERRIDES ---
    with st.expander("Custom manual cut-offs & category editor", expanded=False):
        numeric_cutoffs = None
        category_editor = None
        if overrides.get(variable, "continuous") == "continuous":
            st.markdown("**Manually adjust numeric segment cut-offs**")
            current_cuts = []
            active_map_source = active_manual["mapping"] if active_manual else mapping
            if not active_map_source.empty and "cutoff" in active_map_source.columns and variable_snapshots:
                cut_rows = active_map_source[
                    (active_map_source["variable"] == variable) &
                    (active_map_source["snapshot"] == variable_snapshots[0]) &
                    active_map_source["cutoff"].notna()
                ]
                current_cuts = sorted(pd.to_numeric(cut_rows["cutoff"], errors="coerce").dropna().tolist())
            cuts_text = st.text_input(
                "Cut-offs (comma-separated, ascending)",
                value=", ".join(f"{x:.8g}" for x in current_cuts),
                help="These exact cut-offs will define S1, S2, etc. in every selected snapshot.",
                key=f"manual_cuts_global_{variable}"
            )
            try:
                numeric_cutoffs = [] if not cuts_text.strip() else [float(x.strip()) for x in cuts_text.split(",")]
                if numeric_cutoffs != sorted(numeric_cutoffs) or len(numeric_cutoffs) != len(set(numeric_cutoffs)):
                    st.error("Cut-offs must be unique and in ascending order.")
                    numeric_cutoffs = None
            except ValueError:
                st.error("Enter numeric cut-offs separated by commas.")
                numeric_cutoffs = None
        else:
            st.markdown("**Manually assign categories to segments**")
            category_values = sorted(
                data.loc[data[snapshot_col].isin(variable_snapshots), variable].dropna().astype(str).unique().tolist()
            )
            existing_category_map = {}
            active_map_source = active_manual["mapping"] if active_manual else mapping
            if not active_map_source.empty and "category" in active_map_source.columns:
                prior = active_map_source[
                    (active_map_source["variable"] == variable) &
                    active_map_source["category"].notna() &
                    (active_map_source["category"] != "<Missing values>")
                ]
                for _, row in prior.iterrows():
                    existing_category_map.setdefault(str(row["category"]), str(row["segment"]))
            category_rows = pd.DataFrame({
                "category": category_values,
                "segment": [existing_category_map.get(cat, "S1") for cat in category_values]
            })
            if not category_rows.empty:
                category_editor = st.data_editor(
                    category_rows,
                    hide_index=True, use_container_width=True,
                    column_config={
                        "category": st.column_config.TextColumn("Category", disabled=True),
                        "segment": st.column_config.TextColumn("Assigned segment")
                    },
                    key=f"category_adjust_global_{variable}"
                )
            else:
                st.info("No non-missing categories are available in the selected snapshots.")

        if st.button("Apply custom segment definition to all selected snapshots", type="primary", use_container_width=True, key=f"apply_manual_global_{variable}"):
            try:
                if not variable_snapshots:
                    raise ValueError("No selected snapshots are available.")
                if overrides.get(variable, "continuous") == "continuous" and numeric_cutoffs is None:
                    raise ValueError("Please correct the cut-off values before applying.")
                new_summaries, new_details, new_mappings = [], [], []
                for snap in variable_snapshots:
                    summary_row, detail_rows, mapping_rows = apply_manual_snapshot_segmentation(
                        data, variable, overrides[variable], target_col, snapshot_col, snap,
                        default_value, missing_target,
                        numeric_cutoffs=numeric_cutoffs, category_mapping=category_editor
                    )
                    new_summaries.append(summary_row)
                    new_details.extend(detail_rows)
                    new_mappings.extend(mapping_rows)

                manual_results = st.session_state.get("manual_results_by_variable", {})
                manual_results[variable] = {
                    "source_label": "Custom Manual Override",
                    "summary": pd.concat([summary[summary["variable"] != variable], pd.DataFrame(new_summaries)], ignore_index=True),
                    "detail": pd.concat([detail[detail["variable"] != variable], pd.DataFrame(new_details)], ignore_index=True),
                    "mapping": pd.concat([mapping[mapping["variable"] != variable] if not mapping.empty else mapping, pd.DataFrame(new_mappings)], ignore_index=True)
                }
                st.session_state["manual_results_by_variable"] = manual_results
                st.success(f"Custom segment definition applied across {len(variable_snapshots)} snapshots.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not apply custom adjustments: {exc}")

# ==================== VIEW 3: MONITORING & CROSSOVERS ====================
elif active_view == ANALYTICAL_VIEWS[2]:
    variable = analysis_variable

    st.markdown("### 1. Information Value trend across snapshots")
    iv_trend = px.line(
        manual_summary, x="snapshot_label", y="iv", markers=True,
        labels={"snapshot_label": "Snapshot", "iv": "Information Value"},
        title=f"Information Value trend · {variable}"
    )
    iv_trend.update_traces(line=dict(color="#1D4ED8", width=2.5))
    styled_plot(iv_trend, 340)

    st.markdown("### 2. Segment ROC-AUC & Gini trend across snapshots")
    if "auc" in manual_summary.columns and "gini" in manual_summary.columns and not manual_summary.empty:
        build_auc_gini_figure(
            manual_summary,
            title_text=f"Segment ROC-AUC & Gini over time · {variable}",
            height=360
        )
    else:
        st.info("AUC and Gini series are unavailable for this variable.")

    st.markdown("### 3. ODR by snapshot and segment")
    odr_plot_df = manual_detail.copy()
    odr_plot_df["odr_pct"] = odr_plot_df["odr"] * 100
    odr_trend = px.line(
        odr_plot_df, x="snapshot_label", y="odr_pct", color="segment", markers=True,
        labels={"snapshot_label": "Snapshot", "odr_pct": "ODR (%)", "segment": "Segment"},
        title=f"Segment ODR across snapshots · {variable}"
    )
    styled_plot(odr_trend, 410)

    st.markdown("### 4. Population stability · Account share by segment")
    share_fig = px.area(
        share_data, x="snapshot_label", y="account_share", color="segment",
        groupnorm="fraction",
        labels={"snapshot_label": "Snapshot", "account_share": "Account share", "segment": "Segment"},
        title=f"Segment account share over time · {variable}"
    )
    share_fig.update_yaxes(range=[0, 1], tickformat=".0%")
    styled_plot(share_fig, 400)

    st.divider()
    st.markdown("### 5. Snapshot-by-segment ODR matrix & heatmap")
    d = downstream_detail[downstream_detail["variable"] == variable].copy()
    d["snapshot_label"] = d["snapshot"].astype(str)
    pivot = d.pivot_table(index="segment", columns="snapshot_label", values="odr", aggfunc="mean")
    st.dataframe(
        pivot.style.format("{:.2%}").background_gradient(cmap="RdYlGn_r", axis=None),
        use_container_width=True
    )
    if show_heatmap:
        hfig = px.imshow(
            pivot, aspect="auto", color_continuous_scale="RdYlGn_r",
            labels={"x": "Snapshot", "y": "Segment", "color": "ODR"},
            title=f"Segment risk profile heatmap · {variable}"
        )
        hfig.update_traces(hovertemplate="Segment: %{y}<br>Snapshot: %{x}<br>ODR: %{z:.2%}<extra></extra>")
        styled_plot(hfig, 350)

    st.divider()
    st.markdown("### 6. Rank-order crossover alerts")
    cross_active = detect_crossovers(downstream_detail, variable)
    c1, c2 = st.columns(2)
    c1.metric("Pairwise rank reversals", len(cross_active))
    c2.metric("Snapshots with crossovers", cross_active["to_snapshot"].nunique() if not cross_active.empty else 0)
    if cross_active.empty:
        st.success("No pairwise ODR ordering reversals detected across consecutive snapshots.")
    else:
        st.warning(f"{len(cross_active)} pairwise ODR ranking reversal(s) detected between consecutive snapshots.")
        st.dataframe(cross_active, hide_index=True, use_container_width=True)

    with st.expander("View underlying snapshot-level monitoring table"):
        st.dataframe(d.drop(columns=["snapshot_label"]), hide_index=True, use_container_width=True)

# ==================== VIEW 4: STATISTICAL VALIDATION ====================
elif active_view == ANALYTICAL_VIEWS[3]:
    test_variable = analysis_variable

    st.markdown("### 1. Pooled heterogeneity test · Pearson chi-square")
    st.caption("Null hypothesis ($H_0$): default rate is homogeneous across all segments. Alternative ($H_1$): segments exhibit heterogeneous default rates.")
    if overall is None:
        st.warning("The overall chi-square test cannot be calculated: at least two populated segments and both default outcomes are required.")
    else:
        pval = overall["p_value"]
        a, b, c, dcol = st.columns(4)
        a.metric("Chi-square statistic", f"{overall['chi_square']:.3f}")
        b.metric("Degrees of freedom", overall["degrees_freedom"])
        c.metric("P-value", f"{pval:.4g}")
        dcol.metric("Observations", f"{overall['observations']:,}")
        if pval < 0.05:
            st.success("Heterogeneity confirmed at α = 0.05: statistically significant risk differentiation across segments.")
        else:
            st.info("No significant heterogeneity at α = 0.05: insufficient evidence of distinct default rates across segments.")
        if overall["minimum_expected_count"] < 5:
            st.warning(f"Asymptotic approximation note: minimum expected cell count is {overall['minimum_expected_count']:.2f} ({overall['expected_below_5_cells']} of {overall['total_cells']} cells below 5).")
        with st.expander("Overall contingency table (Goods vs. Defaults)"):
            st.dataframe(overall["contingency"], hide_index=True, use_container_width=True)

    st.divider()
    st.markdown("### 2. Snapshot-wise heterogeneity tracking")
    if snap_tests.empty:
        st.info("No snapshot has sufficient data to calculate a chi-square test.")
    else:
        snap_tests_view = snap_tests.copy()
        snap_tests_view["result_at_5pct"] = np.where(snap_tests_view["p_value"] < 0.05, "Heterogeneous default rates", "No significant difference")
        st.dataframe(
            snap_tests_view.style.format({"chi_square": "{:.3f}", "p_value": "{:.4g}", "minimum_expected_count": "{:.2f}"}),
            hide_index=True, use_container_width=True
        )
        snap_tests_view["snapshot_label"] = snap_tests_view["snapshot"].astype(str)
        snap_tests_view = snap_tests_view.sort_values("snapshot_label")
        snap_tests_view["critical_value_5pct"] = snap_tests_view["degrees_freedom"].apply(lambda df_val: float(chi2.ppf(0.95, df_val)))
        snap_tests_view["significance"] = np.where(snap_tests_view["chi_square"] > snap_tests_view["critical_value_5pct"], "Heterogeneous (p < 0.05)", "Not significant at 5%")

        ch1, ch2 = st.columns(2)
        with ch1:
            chi_fig = go.Figure()
            chi_fig.add_trace(go.Scatter(
                x=snap_tests_view["snapshot_label"], y=snap_tests_view["chi_square"],
                mode="lines+markers", name="Chi-square statistic",
                line=dict(color="#1D4ED8", width=2.5),
                customdata=np.column_stack([
                    snap_tests_view["p_value"], snap_tests_view["degrees_freedom"],
                    snap_tests_view["observations"], snap_tests_view["significance"]
                ]),
                hovertemplate="Snapshot: %{x}<br>Chi-square: %{y:.3f}<br>p-value: %{customdata[0]:.4g}<br>df: %{customdata[1]}<br>Obs: %{customdata[2]:,.0f}<br>%{customdata[3]}<extra></extra>"
            ))
            chi_fig.add_trace(go.Scatter(
                x=snap_tests_view["snapshot_label"], y=snap_tests_view["critical_value_5pct"],
                mode="lines", name="5% critical value",
                line={"dash": "dash", "color": "#DC2626"},
                hovertemplate="Snapshot: %{x}<br>5% critical value: %{y:.3f}<extra></extra>"
            ))
            chi_fig.update_layout(
                title="Chi-square heterogeneity statistic vs. 5% critical value",
                xaxis_title="Snapshot", yaxis_title="Pearson χ² statistic"
            )
            styled_plot(chi_fig, 380)

        with ch2:
            pval_plot = snap_tests_view.copy()
            pval_plot["minus_log10_p"] = -np.log10(np.maximum(pval_plot["p_value"].astype(float), 1e-300))
            pval_fig = px.line(
                pval_plot, x="snapshot_label", y="minus_log10_p", markers=True,
                labels={"snapshot_label": "Snapshot", "minus_log10_p": "-log10(p-value)"},
                title="Snapshot heterogeneity significance (-log10 p-value)"
            )
            pval_fig.update_traces(line=dict(color="#0D9488", width=2.5))
            pval_fig.add_hline(y=-np.log10(0.05), line_dash="dash", line_color="#DC2626", annotation_text="α = 0.05")
            styled_plot(pval_fig, 380)

    st.divider()
    st.markdown("### 3. Segment heterogeneity · ODR dispersion across snapshots")
    if box_data.empty:
        st.info("No segment ODR data is available for this variable.")
    else:
        box_fig = go.Figure()
        segment_order = sorted(box_data["segment"].dropna().unique(), key=str)
        for segment_name in segment_order:
            seg_df = box_data[box_data["segment"] == segment_name].sort_values("snapshot")
            custom = np.column_stack([
                seg_df["snapshot_label"].astype(str).to_numpy(),
                seg_df["count"].to_numpy(),
                seg_df["defaults"].to_numpy()
            ])
            box_fig.add_trace(go.Box(
                name=str(segment_name),
                y=seg_df["odr_pct"].astype(float).to_numpy(),
                x=[str(segment_name)] * len(seg_df),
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
        styled_plot(box_fig, 440)
        with st.expander("View snapshot observations behind the box plot"):
            st.dataframe(box_data[["snapshot", "segment", "count", "defaults", "odr"]].sort_values(["segment", "snapshot"]), hide_index=True, use_container_width=True)

    st.divider()
    st.markdown("### 4. Consecutive-segment ODR separation & temporal stability (ODR Ratio)")
    st.caption("Tracks the relative ODR ratio between consecutive segments oriented as Higher-ODR / Lower-ODR (e.g., S1 / S2 if S1 > S2, or S2 / S1 if S2 > S1), showing cutoff/category bands and a dedicated snapshot table per adjacent pair.")
    if ratio_df.empty or ratio_summary_df.empty:
        st.info("At least two non-missing ordered segments with non-zero ODR across snapshots are required to compute consecutive ODR ratios.")
    else:
        ratio_fig = go.Figure()
        pair_palette = ["#1D4ED8", "#0D9488", "#D97706", "#7C3AED", "#DC2626", "#0284C7", "#65A30D", "#DB2777"]
        for idx, sum_row in ratio_summary_df.iterrows():
            pair_name = sum_row["segment_ratio_pair"]
            num_band_lbl = sum_row["numerator_band"]
            den_band_lbl = sum_row["denominator_band"]
            sub_pair = ratio_df[ratio_df["segment_ratio_pair"] == pair_name].sort_values("snapshot_label")
            color = pair_palette[idx % len(pair_palette)]
            custom_ratio = np.column_stack([
                sub_pair["numerator_odr_pct"].to_numpy(),
                sub_pair["denominator_odr_pct"].to_numpy(),
                sub_pair["odr_diff_pp"].to_numpy()
            ])
            ratio_fig.add_trace(go.Scatter(
                x=sub_pair["snapshot_label"],
                y=sub_pair["odr_ratio"],
                mode="lines+markers",
                name=pair_name,
                line=dict(color=color, width=2.5),
                marker=dict(size=7, color=color),
                customdata=custom_ratio,
                hovertemplate=(
                    f"Ratio Pair: {pair_name}<br>"
                    f"Numerator Band ({sum_row['numerator_segment']}): {num_band_lbl}<br>"
                    f"Denominator Band ({sum_row['denominator_segment']}): {den_band_lbl}<br>"
                    "Snapshot: %{x}<br>"
                    "ODR Ratio: %{y:.2f}x<br>"
                    "Numerator ODR: %{customdata[0]:.2f}%<br>"
                    "Denominator ODR: %{customdata[1]:.2f}%<br>"
                    "Absolute Spread: %{customdata[2]:+.2f} pp<extra></extra>"
                )
            ))
        ratio_fig.add_hline(
            y=1.0,
            line_dash="dash",
            line_color="#94A3B8",
            annotation_text="1.00x (Equal ODR / Crossover boundary)",
            annotation_position="bottom right"
        )
        ratio_fig.update_layout(
            title=f"Consecutive-segment ODR ratio over time (Higher / Lower) · {test_variable}",
            xaxis_title="Snapshot",
            yaxis_title="Relative ODR Ratio (x)"
        )
        styled_plot(ratio_fig, 420)

        st.markdown("**Overall summary across all consecutive pairs**")
        st.dataframe(
            ratio_summary_df[[
                "segment_ratio_pair", "numerator_band", "denominator_band",
                "snapshots", "mean_ratio", "min_ratio", "max_ratio", "std_dev", "cv", "snapshots_above_1x"
            ]],
            hide_index=True,
            use_container_width=True,
            column_config={
                "segment_ratio_pair": st.column_config.TextColumn("Ratio Pair"),
                "numerator_band": st.column_config.TextColumn("Numerator Cutoff / Band"),
                "denominator_band": st.column_config.TextColumn("Denominator Cutoff / Band"),
                "snapshots": st.column_config.NumberColumn("Snapshots", format="%d"),
                "mean_ratio": st.column_config.NumberColumn("Mean (x)", format="%.2f"),
                "min_ratio": st.column_config.NumberColumn("Min (x)", format="%.2f"),
                "max_ratio": st.column_config.NumberColumn("Max (x)", format="%.2f"),
                "std_dev": st.column_config.NumberColumn("Std Dev (x)", format="%.2f"),
                "cv": st.column_config.NumberColumn("CV", format="%.2f"),
                "snapshots_above_1x": st.column_config.TextColumn("Snapshots > 1.00x")
            }
        )

        st.markdown("**Pair-by-pair snapshot breakdown & cutoff bands**")
        for sum_row in ratio_summary_df.to_dict(orient="records"):
            pair_name = sum_row["segment_ratio_pair"]
            num_seg = sum_row["numerator_segment"]
            den_seg = sum_row["denominator_segment"]
            num_band = html.escape(str(sum_row["numerator_band"]))
            den_band = html.escape(str(sum_row["denominator_band"]))
            sub_pair_tbl = ratio_df[ratio_df["segment_ratio_pair"] == pair_name].sort_values("snapshot").copy()

            with st.container(border=True):
                st.markdown(f"#### Pair: `{pair_name}`")
                st.markdown(f"""
                <div class="band-strip">
                  <div class="band-item">
                    <span class="band-tag band-num">{html.escape(num_seg)} (Higher ODR)</span>
                    <span class="band-val">{num_band}</span>
                  </div>
                  <div class="band-item">
                    <span class="band-tag band-den">{html.escape(den_seg)} (Lower ODR)</span>
                    <span class="band-val">{den_band}</span>
                  </div>
                </div>
                """, unsafe_allow_html=True)

                pk1, pk2, pk3, pk4, pk5 = st.columns(5)
                pk1.metric("Mean Ratio", f"{sum_row['mean_ratio']:.2f}x")
                pk2.metric("Min Ratio", f"{sum_row['min_ratio']:.2f}x")
                pk3.metric("Max Ratio", f"{sum_row['max_ratio']:.2f}x")
                pk4.metric("Std Dev", f"{sum_row['std_dev']:.2f}x")
                pk5.metric("Snapshots > 1.00x", sum_row["snapshots_above_1x"])

                pair_display = sub_pair_tbl[[
                    "snapshot", "numerator_band", "denominator_band",
                    "numerator_odr_pct", "denominator_odr_pct", "odr_ratio", "odr_diff_pp"
                ]].rename(columns={
                    "snapshot": "Snapshot",
                    "numerator_band": f"{num_seg} Cutoff / Band",
                    "denominator_band": f"{den_seg} Cutoff / Band",
                    "numerator_odr_pct": f"{num_seg} ODR",
                    "denominator_odr_pct": f"{den_seg} ODR",
                    "odr_ratio": f"Ratio ({pair_name})",
                    "odr_diff_pp": "Spread (pp)"
                })
                st.dataframe(
                    pair_display.style.format({
                        f"{num_seg} ODR": "{:.2f}%",
                        f"{den_seg} ODR": "{:.2f}%",
                        f"Ratio ({pair_name})": "{:.2f}x",
                        "Spread (pp)": "{:+.2f} pp"
                    }),
                    hide_index=True,
                    use_container_width=True
                )

    st.divider()
    st.markdown("### 5. Discriminatory power validation · IV & Gini over time")
    st.caption("Tracks Information Value (IV) and Gini coefficient ($2 \\times \\text{AUC} - 1$) across snapshots to confirm sustained predictive power and rank-order discrimination.")
    if manual_summary.empty or "iv" not in manual_summary.columns or "gini" not in manual_summary.columns:
        st.info("IV and Gini time-series data are unavailable for this variable.")
    else:
        iv_series = manual_summary["iv"].dropna()
        gini_series = manual_summary["gini"].dropna()

        m_iv1, m_iv2, m_g1, m_g2 = st.columns(4)
        m_iv1.metric("Pooled IV", f"{active_iv:.4f}" if pd.notna(active_iv) else "—")
        m_iv2.metric("Snapshot IV Range", f"{iv_series.min():.3f} – {iv_series.max():.3f}" if not iv_series.empty else "—")
        m_g1.metric("Pooled Gini", f"{active_gini:.4f}" if pd.notna(active_gini) else "—")
        m_g2.metric("Snapshot Gini Std Dev", f"{gini_series.std(ddof=1):.4f}" if len(gini_series) > 1 else "0.0000")

        build_iv_gini_figure(
            manual_summary,
            title_text=f"Information Value (IV) & Gini coefficient over time · {test_variable}",
            height=390
        )

        with st.expander("View snapshot-level IV, ROC-AUC & Gini table"):
            val_disc_cols = [c for c in ["snapshot", "iv", "auc", "gini", "population", "segments"] if c in manual_summary.columns]
            st.dataframe(
                manual_summary[val_disc_cols].sort_values("snapshot").style.format(
                    {"iv": "{:.4f}", "auc": "{:.4f}", "gini": "{:.4f}"}
                ),
                hide_index=True,
                use_container_width=True
            )

    st.divider()
    st.markdown("### 6. Population concentration validation · HHI & Normalized HHI over snapshots")
    st.caption(
        "Measures segment population concentration per snapshot: "
        "$\\text{HHI} = \\sum p_i^2$ (0–1 and 0–10,000 scales) and "
        "$\\text{Normalized HHI} = (\\text{HHI} - 1/K) / (1 - 1/K)$."
    )
    if hhi_df.empty or overall_hhi is None:
        st.info("Insufficient segment population data to compute HHI across snapshots.")
    else:
        hc1, hc2, hc3, hc4 = st.columns(4)
        hc1.metric("Pooled HHI", f"{overall_hhi['hhi']:.4f}")
        hc2.metric(
            "Pooled Normalized HHI",
            f"{overall_hhi['normalized_hhi']:.4f}" if pd.notna(overall_hhi["normalized_hhi"]) else "—"
        )
        hc3.metric("Mean Snapshot HHI", f"{hhi_df['hhi'].mean():.4f}")
        hc4.metric(
            "Max Snapshot Normalized HHI",
            f"{hhi_df['normalized_hhi'].max():.4f}" if hhi_df["normalized_hhi"].notna().any() else "—"
        )

        build_hhi_figure(
            hhi_df,
            title_text=f"Population concentration (HHI & Normalized HHI) over time · {test_variable}",
            height=380
        )

        with st.expander("View snapshot-level HHI & Normalized HHI table"):
            st.dataframe(
                hhi_df[["snapshot", "segments", "population", "hhi", "hhi_10000", "normalized_hhi"]].style.format({
                    "hhi": "{:.4f}",
                    "hhi_10000": "{:,.1f}",
                    "normalized_hhi": "{:.4f}"
                }),
                hide_index=True,
                use_container_width=True
            )

    st.divider()
    st.markdown("### 7. Population Stability Index (PSI) across snapshots")
    st.caption(
        "Measures segment population drift relative to a user-selected baseline snapshot "
        "(defaults to the last snapshot): "
        "$\\text{PSI} = \\sum (p_{i,t} - p_{i,\\text{base}}) \\ln(p_{i,t} / p_{i,\\text{base}})$. "
        "Benchmarks: < 0.10 Stable, 0.10–0.25 Moderate Shift, ≥ 0.25 Significant Shift."
    )
    if len(psi_snaps) < 2 or psi_df.empty:
        st.info("At least two snapshots are required to compute Population Stability Index (PSI).")
    else:
        psi_ctrl_col, _ = st.columns([2, 3])
        with psi_ctrl_col:
            chosen_base = st.selectbox(
                "Baseline snapshot for PSI (default: last snapshot)",
                options=psi_snaps,
                format_func=str,
                key=psi_base_key
            )
        if chosen_base != psi_base_snapshot:
            psi_df, psi_detail_df, psi_base_snapshot = compute_psi_over_snapshots(
                test_detail, base_snapshot=chosen_base
            )

        non_base_psi = psi_df[psi_df["snapshot"] != psi_base_snapshot]["psi"]
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Baseline Snapshot", str(psi_base_snapshot))
        p2.metric("Mean PSI", f"{non_base_psi.mean():.4f}" if not non_base_psi.empty else "0.0000")
        p3.metric("Max PSI", f"{non_base_psi.max():.4f}" if not non_base_psi.empty else "0.0000")
        p4.metric(
            "Snapshots ≥ 0.25",
            f"{int((non_base_psi >= 0.25).sum())}/{len(non_base_psi)}" if not non_base_psi.empty else "0/0"
        )

        build_psi_figure(
            psi_df,
            base_snapshot=psi_base_snapshot,
            title_text=f"Population Stability Index (PSI) vs. {psi_base_snapshot} · {test_variable}",
            height=380
        )

        with st.expander("View snapshot-level PSI summary & segment contributions"):
            st.dataframe(
                psi_df[["snapshot", "base_snapshot", "population", "psi", "status"]].style.format({"psi": "{:.4f}"}),
                hide_index=True,
                use_container_width=True
            )
            if not psi_detail_df.empty:
                st.markdown("**Segment-level PSI breakdown**")
                st.dataframe(
                    psi_detail_df.style.format({
                        "base_share": "{:.2%}",
                        "snapshot_share": "{:.2%}",
                        "share_diff_pp": "{:+.2f} pp",
                        "psi_contribution": "{:.4f}"
                    }),
                    hide_index=True,
                    use_container_width=True
                )

# --------------------------- 04. Workbook, Visual Report, Deck & Findings Export ---------------------------

st.divider()
section("04 · Export workbooks, deck, plots & findings", "Download Excel workbooks, an executive PowerPoint deck (.pptx), an interactive HTML report, or a ZIP bundle with high-resolution PNG images and automated governance findings.")

selected_variable = analysis_variable
selected_summary = downstream_summary[downstream_summary["variable"] == selected_variable].copy()
selected_detail = downstream_detail[downstream_detail["variable"] == selected_variable].copy()
selected_mapping = downstream_mapping[downstream_mapping["variable"] == selected_variable].copy() if not downstream_mapping.empty else pd.DataFrame()
selected_cross = detect_crossovers(downstream_detail, selected_variable)

selected_segment_summary = (
    selected_detail.groupby("segment", dropna=False)
    .agg(account_snapshot_count=("count", "sum"), defaults=("defaults", "sum"))
    .reset_index()
)
if not selected_segment_summary.empty:
    selected_segment_summary["odr"] = np.where(
        selected_segment_summary["account_snapshot_count"] > 0,
        selected_segment_summary["defaults"] / selected_segment_summary["account_snapshot_count"], np.nan
    )
    selected_segment_summary["account_share"] = (
        selected_segment_summary["account_snapshot_count"] /
        selected_segment_summary["account_snapshot_count"].sum()
        if selected_segment_summary["account_snapshot_count"].sum() else 0
    )

selected_odr_pivot = selected_detail.pivot_table(
    index="segment", columns="snapshot", values="odr", aggfunc="mean"
) if not selected_detail.empty else pd.DataFrame()
selected_share_export = share_data[[
    "snapshot", "segment", "count", "snapshot_total", "account_share", "account_share_pct"
]].copy() if not share_data.empty else pd.DataFrame()

selected_overall_rows = []
selected_contingency = pd.DataFrame()
if overall is not None:
    selected_overall_rows.append({
        "variable": selected_variable, "chi_square": overall["chi_square"],
        "p_value": overall["p_value"], "degrees_freedom": overall["degrees_freedom"],
        "segments_tested": overall["segments_tested"], "observations": overall["observations"],
        "minimum_expected_count": overall["minimum_expected_count"],
        "expected_below_5_cells": overall["expected_below_5_cells"],
        "total_cells": overall["total_cells"],
        "result_at_5pct": "Heterogeneous default rates" if overall["p_value"] < 0.05 else "No significant difference"
    })
    selected_contingency = overall["contingency"].copy()

selected_snapshot_tests = snap_tests.copy() if isinstance(snap_tests, pd.DataFrame) else pd.DataFrame()
if not selected_snapshot_tests.empty and "critical_value_5pct" not in selected_snapshot_tests.columns:
    selected_snapshot_tests["critical_value_5pct"] = selected_snapshot_tests["degrees_freedom"].apply(
        lambda df_value: float(chi2.ppf(0.95, df_value))
    )
if not selected_snapshot_tests.empty:
    selected_snapshot_tests["result_at_5pct"] = np.where(
        selected_snapshot_tests["p_value"] < 0.05, "Heterogeneous default rates", "No significant difference"
    )

selected_portfolio_source = data[data[snapshot_col].isin(selected_snapshots)][[snapshot_col, target_col]].dropna().copy()
selected_portfolio_odr = pd.DataFrame()
if not selected_portfolio_source.empty:
    selected_portfolio_source["__is_default"] = (selected_portfolio_source[target_col] == default_value).astype(int)
    selected_portfolio_odr = (
        selected_portfolio_source.groupby(snapshot_col)
        .agg(observations=("__is_default", "size"), defaults=("__is_default", "sum"))
        .reset_index()
        .rename(columns={snapshot_col: "snapshot"})
    )
    selected_portfolio_odr["portfolio_odr"] = (
        selected_portfolio_odr["defaults"] / selected_portfolio_odr["observations"]
    )

non_base_psi_export = psi_df[psi_df["snapshot"] != psi_base_snapshot]["psi"] if not psi_df.empty else pd.Series(dtype=float)

selected_overview = pd.DataFrame([{
    "selected_variable": selected_variable,
    "variable_type": overrides.get(selected_variable, ""),
    "default_indicator": target_col,
    "default_value": str(default_value),
    "snapshot_indicator": snapshot_col,
    "snapshots_included": len(selected_snapshots),
    "input_filter_applied": input_filter_sig[0] == "filtered",
    "segmentation_rule_mode": active_manual.get("source_label", "Manual Override") if active_manual else "Pooled CART (All Snapshots)",
    "pooled_iv": active_iv,
    "pooled_auc": active_auc,
    "pooled_gini": active_gini,
    "pooled_hhi": overall_hhi["hhi"] if overall_hhi else np.nan,
    "pooled_normalized_hhi": overall_hhi["normalized_hhi"] if overall_hhi else np.nan,
    "psi_baseline_snapshot": str(psi_base_snapshot) if psi_base_snapshot is not None else "",
    "max_psi": float(non_base_psi_export.max()) if not non_base_psi_export.empty else np.nan,
    "account_snapshot_observations": int(selected_detail["count"].sum()) if not selected_detail.empty else 0,
    "defaults_across_segment_snapshots": int(selected_detail["defaults"].sum()) if not selected_detail.empty else 0
}])

selected_output = io.BytesIO()
with pd.ExcelWriter(selected_output, engine="openpyxl") as writer:
    selected_overview.to_excel(writer, sheet_name="Analysis_Overview", index=False)
    selected_summary.to_excel(writer, sheet_name="IV_AUC_Gini_Trend", index=False)
    selected_segment_summary.to_excel(writer, sheet_name="Overall_Segments", index=False)
    selected_detail.to_excel(writer, sheet_name="Segment_by_Snapshot", index=False)
    selected_mapping.to_excel(writer, sheet_name="Cutoffs_Category_Map", index=False)
    selected_odr_pivot.to_excel(writer, sheet_name="ODR_by_Snapshot", index=True)
    selected_share_export.to_excel(writer, sheet_name="Account_Share", index=False)
    (hhi_df.drop(columns=["snapshot_label"]) if not hhi_df.empty else pd.DataFrame()).to_excel(
        writer, sheet_name="Population_HHI", index=False
    )
    (psi_df.drop(columns=["snapshot_label"]) if not psi_df.empty else pd.DataFrame()).to_excel(
        writer, sheet_name="Population_PSI", index=False
    )
    (psi_detail_df if not psi_detail_df.empty else pd.DataFrame()).to_excel(
        writer, sheet_name="Population_PSI_Detail", index=False
    )
    selected_portfolio_odr.to_excel(writer, sheet_name="Portfolio_ODR", index=False)
    pd.DataFrame(selected_overall_rows).to_excel(writer, sheet_name="ChiSquare_Overall", index=False)
    selected_contingency.to_excel(writer, sheet_name="Overall_Contingency", index=False)
    selected_snapshot_tests.to_excel(writer, sheet_name="ChiSquare_Snapshot", index=False)
    (box_data[["snapshot", "segment", "count", "defaults", "odr"]] if not box_data.empty else pd.DataFrame()).to_excel(
        writer, sheet_name="Heterogeneity_BoxData", index=False
    )
    ratio_summary_df.to_excel(writer, sheet_name="Consecutive_Ratio_Summary", index=False)
    (ratio_df.drop(columns=["snapshot_label"]) if not ratio_df.empty else pd.DataFrame()).to_excel(
        writer, sheet_name="Consecutive_Ratio_Trend", index=False
    )
    selected_cross.to_excel(writer, sheet_name="Crossover_Alerts", index=False)

output = io.BytesIO()
with pd.ExcelWriter(output, engine="openpyxl") as writer:
    ranking.to_excel(writer, sheet_name="Pooled_IV_AUC_Gini_Ranking", index=False)
    downstream_summary.to_excel(writer, sheet_name="Snapshot_IV_AUC_Gini", index=False)
    downstream_detail.to_excel(writer, sheet_name="Segment_Detail", index=False)
    downstream_mapping.to_excel(writer, sheet_name="Cutoffs_Category_Map", index=False)
    cross_all = []
    for v in ranking["variable"]:
        x = detect_crossovers(downstream_detail, v)
        if not x.empty:
            x.insert(0, "variable", v)
            cross_all.append(x)
    if cross_all:
        pd.concat(cross_all, ignore_index=True).to_excel(writer, sheet_name="Crossovers", index=False)
    homogeneity_rows = []
    for v in ranking["variable"]:
        vd = downstream_detail[downstream_detail["variable"] == v]
        overall_test = homogeneity_chi_square(vd)
        if overall_test is not None:
            homogeneity_rows.append({"variable": v, "scope": "Overall pooled", "snapshot": "All", **{k: overall_test[k] for k in ["chi_square", "p_value", "degrees_freedom", "segments_tested", "observations", "minimum_expected_count", "expected_below_5_cells"]}})
        for snap in sorted(vd["snapshot"].dropna().unique(), key=str):
            snap_test = homogeneity_chi_square(vd, snapshot_value=snap)
            if snap_test is not None:
                homogeneity_rows.append({"variable": v, "scope": "Snapshot-wise", "snapshot": snap, **{k: snap_test[k] for k in ["chi_square", "p_value", "degrees_freedom", "segments_tested", "observations", "minimum_expected_count", "expected_below_5_cells"]}})
    if homogeneity_rows:
        pd.DataFrame(homogeneity_rows).to_excel(writer, sheet_name="ChiSquare_Heterogeneity", index=False)

exp1, exp2, exp3 = st.columns(3)

with exp1:
    with st.container(border=True):
        st.markdown(f"**Active Variable Data (`{selected_variable}`)**")
        st.caption("18-sheet Excel workbook: IV/AUC/Gini trends, segment totals, ODR matrix, account share, HHI concentration, PSI stability, cut-offs, chi-square tests, consecutive ODR ratios, and crossovers.")
        st.download_button(
            f"Download {selected_variable} workbook (.xlsx)",
            data=selected_output.getvalue(),
            file_name=f"{selected_variable}_complete_analysis.xlsx".replace("/", "_").replace("\\", "_"),
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            use_container_width=True
        )

with exp2:
    with st.container(border=True):
        st.markdown("**Full Portfolio Package**")
        st.caption("Consolidated multi-variable Excel workbook: pooled IV/AUC/Gini leaderboard, snapshot metrics, segment details, cut-off mappings, crossovers, and chi-square results.")
        st.download_button(
            "Download full portfolio report (.xlsx)",
            data=output.getvalue(),
            file_name="portfolio_segmentation_results.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )

with exp3:
    with st.container(border=True):
        st.markdown(f"**Plots, Deck & Findings (`{selected_variable}`)**")
        st.caption("Generates an executive PowerPoint deck (.pptx), interactive HTML report, and ZIP bundle with all 15 high-res PNG plots, deck, and governance findings.")

        bundle_sig = (
            config_key,
            selected_variable,
            active_manual.get("source_label") if active_manual else "pooled_cart",
            str(psi_base_snapshot)
        )
        cached_bundle = st.session_state.get("visual_export_cache")

        if st.button("Generate Deck, Plots & Findings", type="primary", use_container_width=True, key="gen_visual_bundle_btn"):
            with st.spinner("Building executive findings, PowerPoint deck, HTML report, and high-res plot images..."):
                overview_dict = selected_overview.iloc[0].to_dict()
                exec_findings = generate_executive_findings(
                    variable=selected_variable,
                    var_type=overrides.get(selected_variable, ""),
                    rule_mode=overview_dict["segmentation_rule_mode"],
                    active_iv=active_iv,
                    active_auc=active_auc,
                    active_gini=active_gini,
                    manual_summary=manual_summary,
                    segment_summary=selected_segment_summary,
                    share_data=share_data,
                    overall_chi2=overall,
                    snap_tests=selected_snapshot_tests,
                    cross_df=selected_cross,
                    ratio_summary_df=ratio_summary_df,
                    hhi_df=hhi_df,
                    overall_hhi=overall_hhi,
                    psi_df=psi_df,
                    psi_base_snapshot=psi_base_snapshot
                )
                export_figs = build_export_figures(
                    variable=selected_variable,
                    filtered_ranking=filtered_ranking,
                    portfolio_odr=selected_portfolio_odr,
                    segment_summary=selected_segment_summary,
                    manual_summary=manual_summary,
                    manual_detail=manual_detail,
                    share_data=share_data,
                    odr_pivot=selected_odr_pivot,
                    snap_tests=selected_snapshot_tests,
                    box_data=box_data,
                    ratio_df=ratio_df,
                    ratio_summary_df=ratio_summary_df,
                    hhi_df=hhi_df,
                    psi_df=psi_df,
                    psi_base_snapshot=psi_base_snapshot
                )
                findings_md = build_findings_markdown(selected_variable, overview_dict, exec_findings)
                report_tables = {
                    "Pooled Segment Summary": selected_segment_summary,
                    "Snapshot IV / AUC / Gini": selected_summary,
                    "Chi-Square Heterogeneity by Snapshot": selected_snapshot_tests,
                    "Consecutive Segment ODR Ratio Summary": ratio_summary_df,
                    "Population Concentration (HHI & Normalized HHI)": (
                        hhi_df[["snapshot", "segments", "population", "hhi", "hhi_10000", "normalized_hhi"]]
                        if not hhi_df.empty else pd.DataFrame()
                    ),
                    "Population Stability Index (PSI)": (
                        psi_df[["snapshot", "base_snapshot", "population", "psi", "status"]]
                        if not psi_df.empty else pd.DataFrame()
                    ),
                    "Rank-Order Crossover Alerts": selected_cross
                }
                html_report = build_html_report(
                    selected_variable, overview_dict, exec_findings, export_figs, report_tables
                )

                pptx_bytes, pptx_charts, pptx_error = None, 0, None
                try:
                    pptx_bytes, pptx_charts = build_pptx_report(
                        variable=selected_variable,
                        overview_dict=overview_dict,
                        findings=exec_findings,
                        figures=export_figs,
                        segment_summary=selected_segment_summary,
                        mapping_df=selected_mapping,
                        ratio_summary_df=ratio_summary_df,
                        hhi_df=hhi_df,
                        psi_df=psi_df,
                        psi_base_snapshot=psi_base_snapshot
                    )
                except Exception as exc:
                    pptx_error = str(exc)

                zip_bytes, png_count, png_error = build_visual_export_bundle(
                    selected_variable,
                    html_report,
                    findings_md,
                    export_figs,
                    selected_output.getvalue(),
                    pptx_bytes=pptx_bytes
                )

                st.session_state["visual_export_cache"] = {
                    "sig": bundle_sig,
                    "html": html_report.encode("utf-8"),
                    "zip": zip_bytes,
                    "pptx": pptx_bytes,
                    "pptx_charts": pptx_charts,
                    "pptx_error": pptx_error,
                    "png_count": png_count,
                    "total_figs": len(export_figs),
                    "png_error": png_error,
                    "findings": exec_findings
                }
                cached_bundle = st.session_state["visual_export_cache"]

        if cached_bundle and cached_bundle.get("sig") == bundle_sig:
            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(selected_variable))
            if cached_bundle.get("pptx"):
                st.download_button(
                    "Download Executive Deck (.pptx)",
                    data=cached_bundle["pptx"],
                    file_name=f"{safe_name}_executive_deck.pptx",
                    mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                    type="primary",
                    use_container_width=True
                )
            elif cached_bundle.get("pptx_error"):
                st.warning(cached_bundle["pptx_error"])

            st.download_button(
                "Download Visual Report (.html)",
                data=cached_bundle["html"],
                file_name=f"{safe_name}_executive_report.html",
                mime="text/html",
                use_container_width=True
            )
            st.download_button(
                "Download All Plots, Deck, PNGs & Findings (.zip)",
                data=cached_bundle["zip"],
                file_name=f"{safe_name}_plots_deck_findings.zip",
                mime="application/zip",
                use_container_width=True
            )
            if cached_bundle["png_count"] > 0:
                st.success(f"Bundled {cached_bundle['png_count']}/{cached_bundle['total_figs']} high-res PNG images.")
            else:
                st.info("Install `kaleido==0.2.1` (`pip install kaleido==0.2.1`) to embed static PNG charts in the deck and ZIP.")

# Optional live preview of generated findings right below the export cards
cached_bundle = st.session_state.get("visual_export_cache")
if cached_bundle and cached_bundle.get("sig") == (
    config_key,
    selected_variable,
    active_manual.get("source_label") if active_manual else "pooled_cart",
    str(psi_base_snapshot)
):
    with st.expander(f"Preview automated executive findings · {selected_variable}", expanded=True):
        for item in cached_bundle["findings"]:
            st.markdown(f"**[{item['status']}] {item['category']} — {item['headline']}**")
            st.caption(item["detail"])

st.markdown("---")
st.caption("Portfolio Segmentation Studio · Institutional Credit Risk Analytics")
