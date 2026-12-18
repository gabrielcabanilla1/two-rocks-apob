import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import json
import pickle
import re
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

import analysis as A

HERE = Path(__file__).resolve().parent
DATA_REPO = os.environ.get("DATA_REPO", "").strip()
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
DATA_DIR = Path(os.environ.get("DATA_DIR", HERE / "data"))
ORIGINAL_CSV = DATA_DIR / "original_14_trials.csv"
CACHE_FILE = DATA_DIR / "lasso_cache.pkl"
VERSIONS_DIR = Path(os.environ.get("VERSIONS_DIR", DATA_DIR / "versions"))
ORIGINAL = "Original"
BOOT_CHOICES = [100, 500, 2000]
DEFAULT_BOOT = 2000
COLORS = {"apoB": "#1f3b73", "LDL-C": "#d9822b", "non-HDL-C": "#2a9d8f"}
LOCK = threading.Lock()

NOTICE = (
    '<div class="prototype-notice" style="background:#fdecea;border:1px solid #f5c2bc;'
    'padding:8px 14px;border-radius:6px;font-size:14px;">'
    "<b>Research prototype.</b> Unpublished thesis results for discussion with Dr. Sniderman. "
    "Not for clinical use. Do not share.</div>"
)

CSS = """
.prototype-notice, .prototype-notice * {color: #7a271a !important;}
#notice-bar {position: fixed; left: 0; right: 0; bottom: 0; z-index: 1000; margin: 0;}
#notice-bar > div {border-radius: 0; margin: 0;}
.gradio-container {padding-bottom: 90px !important;}
.formula, .formula * {font-size: 14px;}
:root {--changed-red: #c0392b;}
.dark {--changed-red: #f04438;}
"""

PIN_NOTICE_JS = """
() => {
  if (window.self === window.top) return;
  let pinned = false;
  const pin = () => {
    const resizer = window.parentIFrame;
    if (pinned || !resizer || typeof resizer.getPageInfo !== 'function') return pinned;
    pinned = true;
    resizer.getPageInfo((page) => {
      const bar = document.getElementById('notice-bar');
      if (!bar || !page) return;
      const visibleBottom = page.scrollTop + (page.windowHeight || page.clientHeight) - page.offsetTop;
      const top = Math.max(0, Math.min(visibleBottom, window.innerHeight) - bar.offsetHeight);
      bar.style.top = top + 'px';
      bar.style.bottom = 'auto';
    });
    return true;
  };
  if (!pin()) {
    window.addEventListener('gradio:iframe-resizer-ready', pin);
    let tries = 0;
    const timer = setInterval(() => {
      tries += 1;
      if (pin() || tries > 120) clearInterval(timer);
    }, 500);
  }
}
"""

COLUMN_LEGEND = """
**Include:** ticked trials are used in every table and figure; untick a trial to leave it out, then press **Update**
(at least 5 trials; the Time tab needs 6).
**Lipids:** mg/dL, at baseline and at 1 year, in the control and treated groups; corrected values (means, except
FOURIER, which are medians). **HR and 95% CI:** outcome used in the analysis. **Follow-up:** median, in years.
**Secondary prevention** and **Dose comparison:** 1 = yes, 0 = no. **ln baseline risk:** used only in the LASSO.
"""
COLUMN_LEGEND_2 = """
**Other lipids:** mg/dL, from the corrected lipid table (v22); means, except FOURIER (medians; its TC, HDL-C, TG and
remnant are not in the table). Remnant (VLDL-C) = non-HDL-C − LDL-C. Not used in the calculations.
**Lipid visit:** when the 1-year values were measured. **Time inputs**, used only in the Time tab: year = midpoint of the
randomization window; background statin = share of patients on a statin at baseline (0 to 1); baseline TG for Time =
mean of the two arms, entered in the model as its log (FOURIER: Circulation 2020, Table 1).
"""

F_ROCK1 = "% fall = (treated baseline − treated at 1 year) ÷ treated baseline × 100. REVEAL: LDL-C not compared."
F_DELTA = ("Δ = (control 1 year − control baseline) − (treated 1 year − treated baseline), mg/dL. "
           "Residual = treated at 1 year, mg/dL. Both enter the models ÷ 10. "
           "REVEAL: LDL-C Δ fixed at 11 mg/dL (beta-quantification).")
F_ROCK2 = ("ln HR = b₀ + b₁·(Δ ÷ 10). HR at Δ = 0 = e^b₀: where the line starts; its p tests whether it differs "
           "from HR 1. REML + Knapp–Hartung. R² = (τ²₀ − τ²) ÷ τ²₀.")
F_META = ("ln HR = b₀ + b₁·(Δ ÷ 10) [+ b₂·(Residual ÷ 10)]. REML + Knapp–Hartung. "
          "R² = (τ²₀ − τ²) ÷ τ²₀.")
F_LASSO = ("Weighted LASSO on ln HR: weights 1 ÷ (v + τ²₀), standardized, leave-one-out CV, 1-SE rule. "
           "Kept = % of bootstrap resamples (R's set.seed(2026)) with a non-zero coefficient at the 1-SE λ of the "
           "included trials. Negative = lower HR.")
F_ABS = "Events avoided per 100 patient-years = (control risk − treated risk) ÷ follow-up × 100. REML + Knapp–Hartung."
F_RR = ("Treated events per 100 patient-years = events, treated ÷ patients, treated ÷ follow-up × 100, "
        "regressed on Residual ÷ 10.")
F_PSD = ("Fall in SD = Δ ÷ SD (Boekholdt 2012). Pooled: ln HR ÷ fall, random effects. "
         "% per SD = (1 − HR^(1 ÷ fall)) × 100.")
F_TIME = ("Ratio = baseline value of one marker ÷ the other, mean of the two arms, log scale, minus the background-statin "
          "effect (mean within the included statin-versus-placebo trials × share on a statin). Model: ratio ~ ln TG + year + "
          "year². REML + Knapp–Hartung. Peak shown when curvature p < 0.05.")
F_TIME_TRIALS = "Baseline ratios × 100, mean of the two arms, before any adjustment."

DATA_COLUMNS = [
    ("include", "Include"),
    ("trial", "Trial"),
    ("base_c_ldl", "LDL-C control baseline"), ("ldl_c", "LDL-C control 1 year"),
    ("base_t_ldl", "LDL-C treated baseline"), ("ldl_t", "LDL-C treated 1 year"),
    ("base_c_nonhdl", "non-HDL-C control baseline"), ("nonhdl_c", "non-HDL-C control 1 year"),
    ("base_t_nonhdl", "non-HDL-C treated baseline"), ("nonhdl_t", "non-HDL-C treated 1 year"),
    ("base_c_apob", "apoB control baseline"), ("apob_c", "apoB control 1 year"),
    ("base_t_apob", "apoB treated baseline"), ("apob_t", "apoB treated 1 year"),
    ("hr", "HR"), ("ci_low", "HR 95% CI low"), ("ci_high", "HR 95% CI high"),
    ("followup", "Follow-up (years)"),
    ("e_t", "Events, treated"), ("n_t", "Patients, treated"),
    ("e_c", "Events, control"), ("n_c", "Patients, control"),
    ("secondary", "Secondary prevention"), ("dose_comparison", "Dose comparison"),
    ("ln_baseline_risk", "ln baseline risk"),
]
DATA2_COLUMNS = [("trial", "Trial"), ("lipid_visit", "Lipid visit"), ("statistic", "Statistic")] + [
    (col, f"{label} {arm} {visit}")
    for key, label in A.OTHER_LIPIDS
    for col, arm, visit in ((f"base_c_{key}", "control", "baseline"), (f"{key}_c", "control", "1 year"),
                            (f"base_t_{key}", "treated", "baseline"), (f"{key}_t", "treated", "1 year"))
] + [("year", "Year (randomization midpoint)"), ("statin_bg", "Background statin (0–1)"),
     ("tg", "Baseline TG for Time (mg/dL)")]
HIDDEN_COLUMNS = ["non_ldlr", "delta_override_ldl", "v_apoB_nonHDL", "v_apoB_LDL", "v_LDL_nonHDL"]
TO_DISPLAY = dict(DATA_COLUMNS)
TO_INTERNAL = {d: i for i, d in DATA_COLUMNS}
TO_DISPLAY2 = dict(DATA2_COLUMNS)
TO_INTERNAL2 = {d: i for i, d in DATA2_COLUMNS}
LABELS = TO_DISPLAY | TO_DISPLAY2 | {"non_ldlr": "Non-LDLR drug", "delta_override_ldl": "LDL-C Δ override",
                       "v_apoB_nonHDL": "variance of apoB/non-HDL-C", "v_apoB_LDL": "variance of apoB/LDL-C",
                       "v_LDL_nonHDL": "variance of LDL-C/non-HDL-C"}
MARKER_ORDER = ["LDL-C", "non-HDL-C", "apoB"]
ROCK1_ORDER = MARKER_ORDER
ROCK1_COLUMNS = ["Trial"] + [f"{n} fall (%)" for n in ROCK1_ORDER] + ["Falls least"]


DATA_TYPES = ["bool"] + ["str"] * (len(DATA_COLUMNS) - 1)


def as_bool(x):
    """Include flag from a checkbox, a CSV or a typed value; anything unclear counts as included."""
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return True
    return str(x).strip().lower() not in ("false", "0", "no", "n", "f")


def include_of(df):
    df = pd.DataFrame(df)
    if "include" not in df.columns:
        return pd.Series(True, index=df.index)
    return df["include"].map(as_bool).astype(bool)


def include_map(df):
    df = pd.DataFrame(df)
    return dict(zip(df["trial"].astype(str).str.strip(), include_of(df)))


def to_display(df):
    df = pd.DataFrame(df).copy()
    df["include"] = include_of(df)
    return df.reindex(columns=[i for i, _ in DATA_COLUMNS]).rename(columns=TO_DISPLAY)


def to_display2(df):
    return pd.DataFrame(df).reindex(columns=[i for i, _ in DATA2_COLUMNS]).rename(columns=TO_DISPLAY2)


def hidden_of(df):
    return pd.DataFrame(df).reindex(columns=["trial"] + HIDDEN_COLUMNS).copy()


def to_internal(display_df, display2_df, hidden):
    d = pd.DataFrame(display_df).copy()
    if TO_DISPLAY["include"] not in d.columns:
        d[TO_DISPLAY["include"]] = True
    missing = [c for c in TO_INTERNAL if c not in d.columns]
    if missing:
        raise A.DataError("Missing columns: " + ", ".join(missing))
    d = d[list(TO_INTERNAL)].rename(columns=TO_INTERNAL)
    d["include"] = d["include"].map(as_bool).astype(bool)
    d["trial"] = d["trial"].astype(str).str.strip()
    d = d[d["trial"].ne("") & d["trial"].ne("nan")]
    d2 = pd.DataFrame(display2_df).copy() if display2_df is not None else pd.DataFrame(columns=list(TO_INTERNAL2))
    d2 = d2.reindex(columns=list(TO_INTERNAL2)).rename(columns=TO_INTERNAL2)
    d2["trial"] = d2["trial"].astype(str).str.strip()
    absent = [t for t in d["trial"] if t not in set(d2["trial"])]
    if absent:
        raise A.DataError("The second table has no row for: " + ", ".join(absent) +
                          ". Use the same trial names in both tables.")
    d = d.merge(d2.drop_duplicates("trial"), on="trial", how="left")
    h = pd.DataFrame(hidden).copy() if hidden is not None else pd.DataFrame(columns=["trial"] + HIDDEN_COLUMNS)
    h["trial"] = h["trial"].astype(str).str.strip()
    d = d.merge(h.drop_duplicates("trial"), on="trial", how="left")
    d["non_ldlr"] = pd.to_numeric(d["non_ldlr"], errors="coerce").fillna(0)
    return d[A.ALL_COLUMNS + ["include"]]


def with_include(data, source):
    """Validated data plus the include flag of each trial, taken from `source` by trial name."""
    inc = include_map(source)
    out = data.copy()
    out["include"] = out["trial"].map(inc).fillna(True).astype(bool)
    return out


def load_original():
    return pd.read_csv(ORIGINAL_CSV)


def load_cache():
    try:
        with open(CACHE_FILE, "rb") as f:
            return pickle.load(f)
    except Exception:
        return {}


def save_cache(cache):
    try:
        with open(CACHE_FILE, "wb") as f:
            pickle.dump(cache, f)
    except Exception:
        pass




def sync_down():
    if not (DATA_REPO and HF_TOKEN):
        print("Data: DATA_REPO or HF_TOKEN not set; using the files already in the data folder.", flush=True)
        return
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(DATA_REPO, repo_type="dataset", local_dir=str(DATA_DIR), token=HF_TOKEN)
        print("Data: downloaded from the dataset.", flush=True)
    except Exception as e:
        status = getattr(getattr(e, "response", None), "status_code", None)
        print(f"Data: could not download from the dataset ({type(e).__name__}"
              f"{f', HTTP {status}' if status else ''}); using the files already in the data folder.", flush=True)


def check_original(df):
    """Say in the logs when the Original data file is an older one without the Time inputs."""
    cols = [c for c in A.TIME_COLUMNS if c not in df.columns or df[c].isna().all()]
    if cols:
        print("Data: the original data file has no " + ", ".join(cols) + ". Upload the current "
              "original_14_trials.csv to the dataset, then restart the Space.", flush=True)


def sync_up():
    if not (DATA_REPO and HF_TOKEN):
        return "Saved on this server."
    try:
        from huggingface_hub import HfApi
        HfApi(token=HF_TOKEN).upload_folder(folder_path=str(VERSIONS_DIR), path_in_repo="versions",
                                            repo_id=DATA_REPO, repo_type="dataset",
                                            commit_message="Update data versions")
        return "Saved and backed up."
    except Exception:
        return "Saved on this server, but the backup copy failed."


def index_path():
    return VERSIONS_DIR / "index.json"


def read_index():
    try:
        return json.loads(index_path().read_text(encoding="utf-8"))
    except Exception:
        return {}


def write_index(idx):
    VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
    index_path().write_text(json.dumps(idx, indent=1, ensure_ascii=False), encoding="utf-8")


def version_names():
    idx = read_index()
    return [ORIGINAL] + sorted(idx, key=lambda n: idx[n].get("saved_at", ""), reverse=True)


def read_version(name):
    if name == ORIGINAL or not name:
        return load_original()
    idx = read_index()
    if name not in idx:
        raise A.DataError(f"Version “{name}” was not found.")
    try:
        df = pd.read_csv(VERSIONS_DIR / idx[name]["file"])
    except Exception:
        raise A.DataError(f"The file for version “{name}” could not be read.")
    missing = [c for c in A.ALL_COLUMNS if c not in df.columns]
    # A version saved while the Original lacked the Time and other-lipid columns has them empty: take them from the Original.
    empty = [c for c in A.TIME_COLUMNS + A.OTHER_COLUMNS + A.INFO_COLUMNS if c in df.columns and df[c].isna().all()]
    if missing or empty:
        orig = load_original().reindex(columns=["trial"] + missing + empty)
        df = df.drop(columns=empty).merge(orig, on="trial", how="left")
    return df


def clean_name(name):
    name = re.sub(r"\s+", " ", (name or "").strip())
    return name


def check_name(name):
    if not name:
        return "Please type a name for this version before saving."
    if name.lower() == ORIGINAL.lower():
        return "“Original” is reserved. Please choose a different name."
    if len(name) > 60:
        return "The name is too long (60 characters at most)."
    if not re.fullmatch(r"[\w .\-()]+", name):
        return "Use only letters, numbers, spaces and . - _ ( ) in the name."
    return None


def file_for(name):
    slug = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")[:40] or "version"
    return f"{slug}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')}.csv"


def same_data(a, b):
    try:
        return A.validate(a).round(8).equals(A.validate(b).round(8)) and include_map(a) == include_map(b)
    except Exception:
        return False


def fmt(df, decimals):
    out = df.copy()
    for col, dec in decimals.items():
        if col in out.columns:
            out[col] = out[col].map(lambda x: "" if pd.isna(x) else (f"{x:.{dec}f}" if dec >= 0 else f"{x:.3g}"))
    return out


def fmt_p(df, cols):
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = out[c].map(lambda x: "" if pd.isna(x) else ("<0.001" if x < 0.001 else f"{x:.3f}"))
    return out


CHANGED_CSS = "color: var(--changed-red); font-weight: 700;"


def mark_changes(new, old):
    if old is None or new.shape != old.shape or list(new.columns) != list(old.columns):
        return new, 0
    mask = new.astype(str).to_numpy() != old.astype(str).to_numpy()
    if not mask.any():
        return new, 0
    out = new.astype(str).copy()
    vals = out.to_numpy()
    vals[mask] = [f'<span style="{CHANGED_CSS}">{v}</span>' for v in vals[mask]]
    return pd.DataFrame(vals, index=new.index, columns=new.columns), int(mask.sum())


def change_note(n_changed, old_n, new_n):
    if old_n == new_n:
        return ""
    if n_changed == 0:
        return f"<p>No values changed when LASSO bootstraps went from {old_n} to {new_n}.</p>"
    return (f'<p>Values in <b style="color: var(--changed-red);">bold red</b> changed when LASSO bootstraps '
            f"went from {old_n} to {new_n}.</p>")


def rock1_figure(res):
    t = res["rock1"]
    fig = Figure(figsize=(9, 0.42 * len(t) + 1.4))
    ax = fig.subplots()
    y = np.arange(len(t))
    h = 0.26
    for i, n in enumerate(ROCK1_ORDER):
        vals = t[f"{n} fall (%)"].values.astype(float).copy()
        if n == "LDL-C":
            vals[t["Trial"].str.upper().str.startswith("REVEAL").values] = np.nan
        ax.barh(y + (i - 1) * h, vals, height=h, color=COLORS[n], label=n)
    labels = [f"{tr}  ({least} least)" for tr, least in zip(t["Trial"], t["Falls least"])]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("% fall from baseline, treated group")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def rock2_figure(res, marker, delta_mg=None):
    d = res["derived"]
    fit = res["fits"][marker]["delta"]
    x = d[f"delta_{marker}"].values
    hr = d["hr"].values
    w = 1 / (d["vi"].values + fit["tau2"])
    fig = Figure(figsize=(9, 5.2))
    ax = fig.subplots()
    ax.scatter(x, hr, s=w / w.max() * 900, color=COLORS[marker], alpha=0.45, edgecolor=COLORS[marker],
               label="Trial (size = weight)")
    for xi, yi, name in zip(x, hr, d["trial"]):
        ax.annotate(name, (xi, yi), fontsize=8, xytext=(4, 4), textcoords="offset points")
    grid = np.linspace(0, max(x.max(), delta_mg or 0) * 1.08, 100)
    pred = np.array([A.predict_relative(fit, g) for g in grid])
    ax.plot(grid, pred[:, 0], color=COLORS[marker], lw=2, label="Meta-regression")
    ax.fill_between(grid, pred[:, 1], pred[:, 2], color=COLORS[marker], alpha=0.12, label="95% CI")
    if delta_mg is not None:
        p = A.predict_relative(fit, delta_mg)
        ax.axvline(delta_mg, color="#555555", ls="--", lw=1)
        ax.plot([delta_mg], [p[0]], marker="D", color="black", ms=8, label=f"Δ = {delta_mg:.0f} mg/dL")
    ax.axhline(1, color="#999999", lw=0.8)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel(f"Δ {marker} (mg/dL)")
    ax.set_ylabel("Hazard ratio (log scale)")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def by_marker(df):
    if "Marker" not in df.columns:
        return df
    key = df["Marker"].map({m: i for i, m in enumerate(MARKER_ORDER)})
    return df.assign(_order=key).sort_values("_order", kind="stable").drop(columns="_order").reset_index(drop=True)


def inputs_ordered(res):
    cols = ["Trial", "HR"] + [f"Δ {m}" for m in MARKER_ORDER] + [f"Residual {m}" for m in MARKER_ORDER]
    return res["inputs"][cols]


def rock2_numeric(res):
    rel = res["relative"]
    rows = []
    for m in MARKER_ORDER:
        f = res["fits"][m]["delta"]
        r2 = rel[(rel["Marker"] == m) & (rel["Model"] == "Δ alone")]["R² (%)"].iloc[0]
        rows.append({"Marker": m, "HR per 10 mg/dL": np.exp(f["b"][1]), "CI low": np.exp(f["ci_low"][1]),
                     "CI high": np.exp(f["ci_high"][1]), "p": f["p"][1], "HR at Δ = 0": np.exp(f["b"][0]),
                     "CI low (Δ = 0)": np.exp(f["ci_low"][0]), "CI high (Δ = 0)": np.exp(f["ci_high"][0]),
                     "p (Δ = 0)": f["p"][0], "R² (%)": r2})
    return pd.DataFrame(rows)


def rock2_table(res):
    t = rock2_numeric(res)
    p = lambda x: "<0.001" if x < 0.001 else f"{x:.3f}"
    return pd.DataFrame({
        "Marker": t["Marker"],
        "HR per 10 mg/dL": t["HR per 10 mg/dL"].map(lambda x: f"{x:.3f}"),
        "95% CI": [f"{a:.3f}–{b:.3f}" for a, b in zip(t["CI low"], t["CI high"])],
        "p": t["p"].map(p),
        "HR at Δ = 0": t["HR at Δ = 0"].map(lambda x: f"{x:.3f}"),
        "95% CI (Δ = 0)": [f"{a:.3f}–{b:.3f}" for a, b in zip(t["CI low (Δ = 0)"], t["CI high (Δ = 0)"])],
        "p (Δ = 0)": t["p (Δ = 0)"].map(p),
        "R² (%)": t["R² (%)"].map(lambda x: f"{x:.0f}"),
    })


TIME_COLORS = {"apoB / non-HDL-C": "#1f3b73", "apoB / LDL-C": "#7a3e9d", "LDL-C / non-HDL-C": "#d9822b"}


TIME_LABELS = [label for label, _, _, _ in A.RATIOS]
TIME_DEFAULT = TIME_LABELS[0]


def time_figure(res, label=TIME_DEFAULT):
    if res.get("time") is None:
        fig = Figure(figsize=(9, 1.2))
        ax = fig.subplots()
        ax.axis("off")
        ax.text(0.5, 0.5, "Time inputs are missing" if res.get("time_missing") else
                f"The Time analysis needs at least {A.MIN_TIME_TRIALS} included trials", ha="center", va="center")
        return fig
    if label not in TIME_LABELS:
        label = TIME_DEFAULT
    d = res["derived"]
    r = res["time"].set_index("Ratio").loc[label]
    cur = res["time_curves"][label]
    pts = res["time_points"][label] * 100
    col = TIME_COLORS[label]
    fig = Figure(figsize=(9, 5.2))
    ax = fig.subplots()
    ax.fill_between(cur["year"], cur["lo"] * 100, cur["hi"] * 100, color=col, alpha=0.12, label="95% CI")
    ax.plot(cur["year"], cur["pred"] * 100, color=col, lw=2, label="Year + year²")
    ax.scatter(d["year"], pts, color=col, s=46, zorder=3, label="Trial")
    for x, yv, name in zip(d["year"], pts, d["trial"]):
        ax.annotate(name, (x, yv), fontsize=8, xytext=(4, 4), textcoords="offset points")
    txt = f"curvature p = {r['Curvature p']:.3f}"
    if r["Curvature p"] < 0.05:
        txt += f"; peak {r['Peak year']:.0f} ({r['Peak low']:.0f}–{r['Peak high']:.0f})"
    ax.set_title(label, fontsize=12)
    ax.text(0.01, 0.02, txt, transform=ax.transAxes, fontsize=9, va="bottom")
    ax.set_xlabel("Year (randomization midpoint)")
    ax.set_ylabel(f"{label} × 100 (adjusted to mean TG and no statin)")
    ax.legend(frameon=False, fontsize=9, loc="best")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def on_time_ratio(res, label):
    if res is None:
        return gr.update()
    return time_figure(res, label)


def tables(res):
    r1 = fmt(res["rock1"][ROCK1_COLUMNS], {"apoB fall (%)": 1, "LDL-C fall (%)": 1, "non-HDL-C fall (%)": 1})
    reveal = r1["Trial"].str.upper().str.startswith("REVEAL")
    r1.loc[reveal, "LDL-C fall (%)"] = "N/A"
    inputs = inputs_ordered(res)
    inputs = fmt(inputs, {c: 1 for c in inputs.columns if c not in ("Trial",)} | {"HR": 3})
    rel = fmt_p(fmt(by_marker(res["relative"]), {"HR per 10 mg/dL": 3, "R² (%)": 0}), ["p"])
    delta_only = rock2_table(res)
    l2 = fmt(by_marker(res["lasso_dr"]), {"Coefficient at 1-SE": 4, "Kept in bootstraps (%)": 0,
                                         "Of those, negative (%)": 0})
    l7 = fmt(by_marker(res["lasso_7"]), {"Coefficient at 1-SE": 4, "Kept in bootstraps (%)": 0,
                                        "Of those, negative (%)": 0})
    ab = fmt_p(fmt(by_marker(res["absolute"]), {"Events avoided /100 pt-yr per 10 mg/dL": 3, "R² (%)": 0}), ["p"])
    rr = fmt_p(fmt(by_marker(res["residual_risk"]), {"Residual slope (%/yr per 10 mg/dL)": 2, "Secondary prevention (%/yr)": 2,
                                          "R² (%)": 0, "I² (%)": 1}), ["p (Residual)", "p (secondary)"])
    psd = fmt(by_marker(res["percent_sd"]), {"SD (mg/dL)": 0, "Pooled % lower risk per 1 SD": 1, "Meta-regression % per 1 SD": 1})
    wins = res["rock1_wins"]
    k = len(res["rock1"])
    rock1_md = f"### apoB falls least in **{wins} of {k}** trials"
    if res.get("time") is None:
        msg = pd.DataFrame({"Message": [time_message(res)]})
        return r1, inputs, rel, delta_only, l2, l7, ab, rr, psd, rock1_md, msg, msg
    tres = res["time"]
    p3 = lambda x: "" if pd.isna(x) else ("<0.001" if x < 0.001 else f"{x:.3f}")
    time_tbl = pd.DataFrame({
        "Ratio": tres["Ratio"],
        "Linear trend (% per year)": tres["Linear trend (% per year)"].map(lambda x: f"{x:+.2f}"),
        "p (linear)": tres["p (linear)"].map(p3),
        "Curvature p": tres["Curvature p"].map(p3),
        "Time p (both terms)": tres["Time p (both terms)"].map(p3),
        "R² of time (%)": tres["R² of time (%)"].map(lambda x: f"{x:.0f}"),
        "Peak year (95% CI)": [f"{p:.0f} ({lo:.0f}–{hi:.0f})" if cp < 0.05 else "—"
                               for p, lo, hi, cp in zip(tres["Peak year"], tres["Peak low"], tres["Peak high"],
                                                        tres["Curvature p"])],
        "Curvature p without 4S": tres["Curvature p without 4S"].map(p3),
        "Leave one out: curvature p": [f"{p3(a)}–{p3(b)}" for a, b in zip(tres["Curvature p, leave one out (min)"],
                                                                        tres["Curvature p, leave one out (max)"])],
    })
    tt = res["time_trials"].copy()
    time_trials = pd.DataFrame({
        "Trial": tt["Trial"], "Year": tt["Year"].map(lambda x: f"{x:.1f}"),
        "Baseline TG (mg/dL)": tt["Baseline TG (mg/dL)"].map(lambda x: f"{x:.0f}"),
        "Background statin": tt["Background statin"].map(lambda x: f"{x:.2f}"),
        "apoB per 100 non-HDL-C": tt["apoB / non-HDL-C"].map(lambda x: f"{x:.1f}"),
        "apoB per 100 LDL-C": tt["apoB / LDL-C"].map(lambda x: f"{x:.1f}"),
        "LDL-C per 100 non-HDL-C": tt["LDL-C / non-HDL-C"].map(lambda x: f"{x:.1f}"),
    })
    return r1, inputs, rel, delta_only, l2, l7, ab, rr, psd, rock1_md, time_tbl, time_trials


def excel_file(res, label):
    path = Path(tempfile.gettempdir()) / f"Results_{re.sub(r'[^A-Za-z0-9]+', '_', label)[:40]}.xlsx"
    full = res.get("data_full", res["data"])
    with pd.ExcelWriter(path) as xw:
        to_display(full).to_excel(xw, sheet_name="Data", index=False)
        to_display2(full).to_excel(xw, sheet_name="Other lipids and Time inputs", index=False)
        res["rock1"][ROCK1_COLUMNS].to_excel(xw, sheet_name="Rock 1", index=False)
        rock2_numeric(res).to_excel(xw, sheet_name="Rock 2", index=False)
        inputs_ordered(res).to_excel(xw, sheet_name="Delta and Residual", index=False)
        by_marker(res["relative"]).to_excel(xw, sheet_name="Meta-regression", index=False)
        by_marker(res["lasso_dr"]).to_excel(xw, sheet_name="LASSO Delta+Residual", index=False)
        by_marker(res["lasso_7"]).to_excel(xw, sheet_name="LASSO 7 candidates", index=False)
        by_marker(res["absolute"]).to_excel(xw, sheet_name="Absolute benefit", index=False)
        by_marker(res["residual_risk"]).to_excel(xw, sheet_name="Residual risk", index=False)
        by_marker(res["percent_sd"]).to_excel(xw, sheet_name="Percent per SD", index=False)
        if res.get("time") is not None:
            res["time"].to_excel(xw, sheet_name="Time results", index=False)
            res["time_trials"].to_excel(xw, sheet_name="Time by trial", index=False)
    return str(path)


def compute(df, n_boot, progress=None):
    """Validate every row, then run the analyses on the trials whose Include box is ticked."""
    full = with_include(A.validate(df, LABELS), df)
    used = full[full["include"]].drop(columns="include").reset_index(drop=True)
    if len(used) < A.MIN_TRIALS:
        raise A.DataError(f"Tick at least {A.MIN_TRIALS} trials in the Include column (now {len(used)}).")
    with LOCK:
        res = A.run_all(used, n_boot=int(n_boot), progress=progress, lasso_cache=LASSO_CACHE, labels=LABELS)
        save_cache(LASSO_CACHE)
    res["data_full"] = full
    res["excluded"] = list(full.loc[~full["include"], "trial"])
    return res


def status_text(label, res):
    when = datetime.now().strftime("%Y-%m-%d %H:%M")
    k = len(res["data"])
    excluded = res.get("excluded") or []
    trials = f"{k} trials" if not excluded else f"{k} of {k + len(excluded)} trials (left out: {', '.join(excluded)})"
    return (f"**Tables computed from:** {label} · {trials} · "
            f"LASSO bootstraps: {res['n_boot']} · {when}")


def time_message(res):
    miss = res.get("time_missing") or []
    if miss:
        return f"Year, baseline TG, background statin or their variances are missing for: {', '.join(miss)}."
    return f"The Time analysis needs at least {A.MIN_TIME_TRIALS} included trials."


def render(res, label, marker, delta_mg, calc=(160, 80, 30), time_ratio=TIME_DEFAULT):
    res = dict(res, label=label)
    t = tables(res)
    return (
        res, status_text(label, res), t[9], t[0], rock1_figure(res), t[3],
        rock2_figure(res, marker, delta_mg), prediction_md(res, marker, delta_mg), t[1], t[2], t[4], t[5],
        t[6], t[7], t[8], excel_file(res, label), calculator(res, marker, *calc), "",
        t[10], time_figure(res, time_ratio), t[11],
    )


def prediction_md(res, marker, delta_mg):
    hr, lo, hi = A.predict_relative(res["fits"][marker]["delta"], delta_mg)
    return (f"**Δ {marker} = {delta_mg:.0f} mg/dL → HR {hr:.3f} ({lo:.3f}–{hi:.3f}), "
            f"{(1 - hr) * 100:.1f}% lower risk**")


def calculator(res, marker, base_a, base_b, pct):
    if res is None:
        return gr.update()
    try:
        rows = []
        for who, base in (("A", base_a), ("B", base_b)):
            base = float(base)
            if not (0 < base < 1000):
                return pd.DataFrame({"Message": ["Baseline must be between 0 and 1000 mg/dL."]})
            fall = base * float(pct) / 100
            hr, lo, hi = A.predict_relative(res["fits"][marker]["delta"], fall)
            rows.append({"Person": who, f"Baseline {marker} (mg/dL)": f"{base:.0f}", "% fall": f"{float(pct):.0f}",
                         "Fall (mg/dL)": f"{fall:.1f}", "Expected HR": f"{hr:.3f} ({lo:.3f}–{hi:.3f})",
                         "Lower risk (%)": f"{(1 - hr) * 100:.1f}"})
        return pd.DataFrame(rows)
    except Exception:
        return pd.DataFrame({"Message": ["Could not compute. Check the numbers."]})


print_safe_error = "Something went wrong. Please check the data and try again."

sync_down()
LASSO_CACHE = load_cache()
check_original(load_original())
ORIGINAL_RESULTS = compute(load_original(), DEFAULT_BOOT)


def on_start():
    return render(ORIGINAL_RESULTS, ORIGINAL, "apoB", 30) + (gr.update(choices=version_names(), value=ORIGINAL),)


def on_update(df, df2, hidden, version, n_boot, marker, delta_mg, base_a, base_b, pct, time_ratio=TIME_DEFAULT,
              progress=gr.Progress()):
    try:
        progress(0, desc="Meta-regressions")
        data = to_internal(df, df2, hidden)
        res = compute(data, n_boot, progress=lambda f: progress(f, desc="LASSO bootstraps"))
        label = version if (version and same_data(data, read_version(version))) else f"{version or ORIGINAL} (unsaved edits)"
        out = render(res, label, marker, delta_mg, (base_a, base_b, pct), time_ratio)
        return out + ("Tables updated.",)
    except A.DataError as e:
        gr.Warning(str(e))
        return tuple(gr.update() for _ in range(21)) + (f"**Not updated.** {e}",)
    except Exception:
        gr.Warning(print_safe_error)
        return tuple(gr.update() for _ in range(21)) + (f"**Not updated.** {print_safe_error}",)


def on_save(df, df2, hidden, name, current):
    name = clean_name(name)
    problem = check_name(name)
    if problem:
        gr.Warning(problem)
        return gr.update(), f"**Not saved.** {problem}"
    try:
        raw = to_internal(df, df2, hidden)
        data = with_include(A.validate(raw, LABELS), raw)
    except A.DataError as e:
        gr.Warning(str(e))
        return gr.update(), f"**Not saved.** {e}"
    idx = read_index()
    if name in idx and name != current:
        msg = f"A version called “{name}” already exists. Choose another name, or load it first to change it."
        gr.Warning(msg)
        return gr.update(), f"**Not saved.** {msg}"
    VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
    old = idx.get(name, {}).get("file")
    fname = file_for(name)
    data.to_csv(VERSIONS_DIR / fname, index=False)
    if old and old != fname and (VERSIONS_DIR / old).exists():
        (VERSIONS_DIR / old).unlink()
    idx[name] = {"file": fname, "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    write_index(idx)
    where = sync_up()
    gr.Info(f"Saved as “{name}”.")
    return gr.update(choices=version_names(), value=name), f"**Saved as “{name}”.** {where} Press **Update** to recompute the tables."


def on_rename(name, current):
    name = clean_name(name)
    if current in (None, "", ORIGINAL):
        msg = "The Original cannot be renamed. Load a saved version first."
        gr.Warning(msg)
        return gr.update(), msg
    problem = check_name(name)
    if problem:
        gr.Warning(problem)
        return gr.update(), problem
    idx = read_index()
    if name in idx:
        msg = f"A version called “{name}” already exists."
        gr.Warning(msg)
        return gr.update(), msg
    idx[name] = idx.pop(current)
    write_index(idx)
    where = sync_up()
    return gr.update(choices=version_names(), value=name), f"**Renamed “{current}” to “{name}”.** {where}"


def on_load(version):
    try:
        df = read_version(version)
        name = "" if version == ORIGINAL else version
        return (to_display(df), to_display2(df), hidden_of(df), name,
                f"Loaded **{version}**. Edit the tables, then **Save** (with a name) or **Update**.")
    except Exception as e:
        gr.Warning(str(e))
        return gr.update(), gr.update(), gr.update(), gr.update(), f"**Could not load.** {e}"


def on_lasso(res, n_boot, progress=gr.Progress()):
    if res is None:
        return tuple(gr.update() for _ in range(6))
    try:
        n_boot = int(n_boot)
        old_n = res["n_boot"]
        if n_boot == old_n:
            return tuple(gr.update() for _ in range(6))
        old = tables(res)
        with LOCK:
            key = A.data_key(res["data"], n_boot)
            if key in LASSO_CACHE:
                l2, l7 = LASSO_CACHE[key]
            else:
                progress(0, desc="LASSO bootstraps")
                l2, l7 = A.lasso_tables(res["derived"], n_boot=n_boot,
                                        progress=lambda f: progress(f, desc="LASSO bootstraps"))
                LASSO_CACHE[key] = (l2, l7)
                save_cache(LASSO_CACHE)
        res = dict(res, lasso_dr=l2, lasso_7=l7, n_boot=n_boot, key=key)
        t = tables(res)
        new2, c2 = mark_changes(t[4], old[4])
        new7, c7 = mark_changes(t[5], old[5])
        label = res.get("label", ORIGINAL)
        return (res, new2, new7, status_text(label, res), excel_file(res, label),
                change_note(c2 + c7, old_n, n_boot))
    except Exception:
        gr.Warning(print_safe_error)
        return tuple(gr.update() for _ in range(6))


def on_marker(res, marker, delta_mg):
    if res is None:
        return gr.update(), gr.update()
    return rock2_figure(res, marker, delta_mg), prediction_md(res, marker, delta_mg)


def formula(text):
    return gr.Markdown(text, elem_classes="formula")


with gr.Blocks(title="Two rocks: apoB, LDL-C and non-HDL-C") as demo:
    state = gr.State()
    hidden_state = gr.State(hidden_of(load_original()))
    gr.HTML(NOTICE)
    gr.Markdown("# apoB, LDL-C and non-HDL-C in 14 trials")
    status = gr.Markdown()
    with gr.Tabs():
        with gr.Tab("Data"):
            with gr.Row():
                version_dd = gr.Dropdown(choices=[ORIGINAL], value=ORIGINAL, label="Version", scale=3)
                load_btn = gr.Button("Load version", scale=1)
            data_df = gr.Dataframe(value=to_display(load_original()), datatype=DATA_TYPES, interactive=True,
                                   wrap=False, max_height=520, label="Trial data (editable)")
            gr.Markdown(COLUMN_LEGEND)
            data2_df = gr.Dataframe(value=to_display2(load_original()), interactive=True, wrap=False, max_height=520,
                                    static_columns=[0], label="Other lipids and Time inputs (editable)")
            gr.Markdown(COLUMN_LEGEND_2)
            name_tb = gr.Textbox(label="Version name", placeholder="Type a name to save these data")
            with gr.Row():
                save_btn = gr.Button("Save", variant="primary")
                update_btn = gr.Button("Update", variant="secondary")
                rename_btn = gr.Button("Rename loaded version", size="sm")
            msg = gr.Markdown()
            results_file = gr.File(label="Results (Excel)", interactive=False)
        with gr.Tab("Rock 1"):
            rock1_md = gr.Markdown()
            rock1_tbl = gr.Dataframe(interactive=False, label="Fall from baseline, treated group")
            rock1_plot = gr.Plot(label="Fall from baseline, treated group")
            formula(F_ROCK1)
        with gr.Tab("Rock 2"):
            delta_only_tbl = gr.Dataframe(interactive=False, label="Meta-regression of ln HR on Δ (per 10 mg/dL)")
            formula(F_ROCK2)
            with gr.Row():
                marker_rb = gr.Radio(MARKER_ORDER, value="apoB", label="Marker")
                delta_sl = gr.Slider(0, 100, value=30, step=1, label="Δ (mg/dL)")
            pred_md = gr.Markdown()
            rock2_plot = gr.Plot(label="ln HR vs Δ")
            gr.Markdown("#### Same % fall, different baseline")
            with gr.Row():
                base_a = gr.Number(value=160, label="Baseline A (mg/dL)", minimum=1, maximum=999)
                base_b = gr.Number(value=80, label="Baseline B (mg/dL)", minimum=1, maximum=999)
                pct_sl = gr.Slider(1, 80, value=30, step=1, label="% fall")
            calc_btn = gr.Button("Compare A and B", size="sm")
            calc_tbl = gr.Dataframe(interactive=False, label="Expected benefit")
            formula("Fall (mg/dL) = baseline × % fall ÷ 100, used as Δ in the meta-regression of the marker chosen above.")
        with gr.Tab("Δ vs Residual"):
            inputs_tbl = gr.Dataframe(interactive=False, label="Delta and Residual by trial (mg/dL)")
            formula(F_DELTA)
            rel_tbl = gr.Dataframe(interactive=False, label="Δ alone, Residual alone and together (relative benefit)")
            formula(F_META)
            with gr.Row():
                with gr.Column(scale=1, min_width=240):
                    boot_dd = gr.Dropdown(choices=BOOT_CHOICES, value=DEFAULT_BOOT, label="LASSO bootstraps",
                                          info="Changes only the two LASSO tables below.")
                with gr.Column(scale=3):
                    pass
            lasso_note = gr.HTML("", elem_id="lasso-note")
            lasso2_tbl = gr.Dataframe(interactive=False, label="LASSO: Δ and Residual", datatype="html")
            lasso7_tbl = gr.Dataframe(interactive=False, label="LASSO: 7 candidates", datatype="html")
            formula(F_LASSO)
        with gr.Tab("Other tables"):
            abs_tbl = gr.Dataframe(interactive=False, label="Absolute benefit per year")
            formula(F_ABS)
            rr_tbl = gr.Dataframe(interactive=False, label="Residual risk (treated group)")
            formula(F_RR)
            psd_tbl = gr.Dataframe(interactive=False, label="Percent per SD")
            formula(F_PSD)
        with gr.Tab("Time"):
            time_tbl = gr.Dataframe(interactive=False, label="Baseline ratio of two markers by year")
            formula(F_TIME)
            time_ratio_rb = gr.Radio(TIME_LABELS, value=TIME_DEFAULT, label="Ratio to plot")
            time_plot = gr.Plot(label="Ratio by year")
            time_trials_tbl = gr.Dataframe(interactive=False, label="By trial, sorted by year")
            formula(F_TIME_TRIALS)
    gr.HTML(NOTICE, elem_id="notice-bar")

    outputs = [state, status, rock1_md, rock1_tbl, rock1_plot, delta_only_tbl, rock2_plot, pred_md, inputs_tbl,
               rel_tbl, lasso2_tbl, lasso7_tbl, abs_tbl, rr_tbl, psd_tbl, results_file, calc_tbl, lasso_note,
               time_tbl, time_plot, time_trials_tbl]

    demo.load(on_start, None, outputs + [version_dd])
    update_btn.click(on_update, [data_df, data2_df, hidden_state, version_dd, boot_dd, marker_rb, delta_sl, base_a,
                                 base_b, pct_sl, time_ratio_rb],
                     outputs + [msg],
                     concurrency_limit=1, concurrency_id="compute")
    boot_dd.input(on_lasso, [state, boot_dd], [state, lasso2_tbl, lasso7_tbl, status, results_file, lasso_note],
                  concurrency_limit=1, concurrency_id="compute")
    save_btn.click(on_save, [data_df, data2_df, hidden_state, name_tb, version_dd], [version_dd, msg])
    rename_btn.click(on_rename, [name_tb, version_dd], [version_dd, msg])
    load_btn.click(on_load, [version_dd], [data_df, data2_df, hidden_state, name_tb, msg])
    marker_rb.change(on_marker, [state, marker_rb, delta_sl], [rock2_plot, pred_md])
    delta_sl.release(on_marker, [state, marker_rb, delta_sl], [rock2_plot, pred_md])
    calc_inputs = [state, marker_rb, base_a, base_b, pct_sl]
    calc_btn.click(calculator, calc_inputs, calc_tbl)
    marker_rb.change(calculator, calc_inputs, calc_tbl)
    pct_sl.release(calculator, calc_inputs, calc_tbl)
    time_ratio_rb.change(on_time_ratio, [state, time_ratio_rb], time_plot)


def auth():
    user = os.environ.get("APP_USERNAME", "").strip()
    pw = os.environ.get("APP_PASSWORD", "").strip()
    return (user, pw) if user and pw else None


if __name__ == "__main__":
    demo.queue(max_size=20).launch(css=CSS, js=PIN_NOTICE_JS, auth=auth())
