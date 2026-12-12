import io
import json
import math
import tempfile
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.tree import DecisionTreeClassifier
from scipy.stats import chi2_contingency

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
