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
DEFAULT_BOOT = 500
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
**Columns.** `hr`, `ci_low`, `ci_high`: hazard ratio and 95% CI · `followup`: median years ·
`secondary`, `non_ldlr`, `dose_comparison`: 1 = yes, 0 = no · `ln_baseline_risk`: LASSO covariate ·
`e_t`/`n_t`, `e_c`/`n_c`: events/patients, treated and control ·
`base_c_*`, `*_c`, `base_t_*`, `*_t`: baseline and 1 year, control and treated (mg/dL) ·
`delta_override_ldl`: fixed LDL-C Δ (REVEAL = 11, beta-quantification); leave empty to compute it.
"""

F_ROCK1 = "% fall = (treated baseline − treated at 1 year) ÷ treated baseline × 100. REVEAL: LDL-C not compared."
F_DELTA = ("Δ = (control 1 year − control baseline) − (treated 1 year − treated baseline), mg/dL. "
           "Residual = treated at 1 year, mg/dL. Both enter the models ÷ 10.")
F_META = ("ln HR = b₀ + b₁·(Δ ÷ 10) [+ b₂·(Residual ÷ 10)]. REML + Knapp–Hartung. "
          "R² = (τ²₀ − τ²) ÷ τ²₀.")
F_LASSO = ("Weighted LASSO on ln HR: weights 1 ÷ (v + τ²₀), standardized, leave-one-out CV, 1-SE rule; "
           "kept = % of bootstraps with a non-zero coefficient at 1-SE. Negative = lower HR.")
F_ABS = "Events avoided per 100 patient-years = (control risk − treated risk) ÷ follow-up × 100. REML + Knapp–Hartung."
F_RR = "Treated events per 100 patient-years = e_t ÷ n_t ÷ follow-up × 100, regressed on Residual ÷ 10."
F_PSD = ("Fall in SD = Δ ÷ SD (Boekholdt 2012). Pooled: ln HR ÷ fall, random effects. "
         "% per SD = (1 − HR^(1 ÷ fall)) × 100.")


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
        return
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(DATA_REPO, repo_type="dataset", local_dir=str(DATA_DIR), token=HF_TOKEN)
    except Exception:
        pass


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
        return pd.read_csv(VERSIONS_DIR / idx[name]["file"])
    except Exception:
        raise A.DataError(f"The file for version “{name}” could not be read.")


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
        return A.validate(a).round(8).equals(A.validate(b).round(8))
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


def rock1_figure(res):
    t = res["rock1"]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(t) + 1.4))
    y = np.arange(len(t))
    h = 0.26
    for i, (n, _) in enumerate(A.MARKERS):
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
    fig, ax = plt.subplots(figsize=(9, 5.2))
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


def tables(res):
    r1 = fmt(res["rock1"], {"apoB fall (%)": 1, "LDL-C fall (%)": 1, "non-HDL-C fall (%)": 1})
    reveal = r1["Trial"].str.upper().str.startswith("REVEAL")
    r1.loc[reveal, "LDL-C fall (%)"] = "N/A"
    inputs = fmt(res["inputs"], {c: 1 for c in res["inputs"].columns if c not in ("Trial",)} | {"HR": 3})
    rel = fmt_p(fmt(res["relative"], {"HR per 10 mg/dL": 3, "R² (%)": 0}), ["p"])
    delta_only = rel[rel["Model"] == "Δ alone"].drop(columns=["Model", "Term"])
    l2 = fmt(res["lasso_dr"], {"Coefficient at 1-SE": 4, "Kept in bootstraps (%)": 0, "Of those, negative (%)": 0})
    l7 = fmt(res["lasso_7"], {"Coefficient at 1-SE": 4, "Kept in bootstraps (%)": 0, "Of those, negative (%)": 0})
    ab = fmt_p(fmt(res["absolute"], {"Events avoided /100 pt-yr per 10 mg/dL": 3, "R² (%)": 0}), ["p"])
    rr = fmt_p(fmt(res["residual_risk"], {"Residual slope (%/yr per 10 mg/dL)": 2, "Secondary prevention (%/yr)": 2,
                                          "R² (%)": 0, "I² (%)": 1}), ["p (Residual)", "p (secondary)"])
    psd = fmt(res["percent_sd"], {"SD (mg/dL)": 0, "Pooled % lower risk per 1 SD": 1, "Meta-regression % per 1 SD": 1})
    wins = res["rock1_wins"]
    k = len(res["rock1"])
    rock1_md = f"### apoB falls least in **{wins} of {k}** trials"
    return r1, inputs, rel, delta_only, l2, l7, ab, rr, psd, rock1_md


def excel_file(res, label):
    path = Path(tempfile.gettempdir()) / f"Results_{re.sub(r'[^A-Za-z0-9]+', '_', label)[:40]}.xlsx"
    with pd.ExcelWriter(path) as xw:
        res["data"].to_excel(xw, sheet_name="Data", index=False)
        res["rock1"].to_excel(xw, sheet_name="Rock 1", index=False)
        res["inputs"].to_excel(xw, sheet_name="Delta and Residual", index=False)
        res["relative"].to_excel(xw, sheet_name="Meta-regression", index=False)
        res["lasso_dr"].to_excel(xw, sheet_name="LASSO Delta+Residual", index=False)
        res["lasso_7"].to_excel(xw, sheet_name="LASSO 7 candidates", index=False)
        res["absolute"].to_excel(xw, sheet_name="Absolute benefit", index=False)
        res["residual_risk"].to_excel(xw, sheet_name="Residual risk", index=False)
        res["percent_sd"].to_excel(xw, sheet_name="Percent per SD", index=False)
    return str(path)


def compute(df, n_boot, progress=None):
    with LOCK:
        res = A.run_all(df, n_boot=int(n_boot), progress=progress, lasso_cache=LASSO_CACHE)
        save_cache(LASSO_CACHE)
    return res


def status_text(label, res):
    when = datetime.now().strftime("%Y-%m-%d %H:%M")
    return (f"**Tables computed from:** {label} · {len(res['data'])} trials · "
            f"LASSO bootstraps: {res['n_boot']} · {when}")


def render(res, label, marker, delta_mg, calc=(160, 80, 30)):
    t = tables(res)
    return (
        res, status_text(label, res), t[9], t[0], rock1_figure(res), t[3],
        rock2_figure(res, marker, delta_mg), prediction_md(res, marker, delta_mg), t[1], t[2], t[4], t[5],
        t[6], t[7], t[8], excel_file(res, label), calculator(res, marker, *calc),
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
ORIGINAL_RESULTS = compute(load_original(), DEFAULT_BOOT)


def on_start():
    return render(ORIGINAL_RESULTS, ORIGINAL, "apoB", 30) + (gr.update(choices=version_names(), value=ORIGINAL),)


def on_update(df, version, n_boot, marker, delta_mg, base_a, base_b, pct, progress=gr.Progress()):
    try:
        progress(0, desc="Meta-regressions")
        res = compute(df, n_boot, progress=lambda f: progress(f, desc="LASSO bootstraps"))
        label = version if (version and same_data(df, read_version(version))) else f"{version or ORIGINAL} (unsaved edits)"
        out = render(res, label, marker, delta_mg, (base_a, base_b, pct))
        return out + ("Tables updated.",)
    except A.DataError as e:
        gr.Warning(str(e))
        return tuple(gr.update() for _ in range(17)) + (f"**Not updated.** {e}",)
    except Exception:
        gr.Warning(print_safe_error)
        return tuple(gr.update() for _ in range(17)) + (f"**Not updated.** {print_safe_error}",)


def on_save(df, name, current):
    name = clean_name(name)
    problem = check_name(name)
    if problem:
        gr.Warning(problem)
        return gr.update(), f"**Not saved.** {problem}"
    try:
        data = A.validate(df)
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
        return df, name, f"Loaded **{version}**. Edit the table, then **Save** (with a name) or **Update**."
    except Exception as e:
        gr.Warning(str(e))
        return gr.update(), gr.update(), f"**Could not load.** {e}"


def on_marker(res, marker, delta_mg):
    if res is None:
        return gr.update(), gr.update()
    return rock2_figure(res, marker, delta_mg), prediction_md(res, marker, delta_mg)


def formula(text):
    return gr.Markdown(text, elem_classes="formula")


with gr.Blocks(title="Two rocks: apoB, LDL-C and non-HDL-C") as demo:
    state = gr.State()
    gr.HTML(NOTICE)
    gr.Markdown("# apoB, LDL-C and non-HDL-C in 14 trials")
    status = gr.Markdown()
    with gr.Tabs():
        with gr.Tab("Data"):
            with gr.Row():
                version_dd = gr.Dropdown(choices=[ORIGINAL], value=ORIGINAL, label="Version", scale=3)
                load_btn = gr.Button("Load version", scale=1)
            data_df = gr.Dataframe(value=load_original(), interactive=True, wrap=False, max_height=520,
                                   label="Baseline and 1-year data (editable)")
            with gr.Row():
                name_tb = gr.Textbox(label="Version name", placeholder="Type a name to save these data", scale=3)
                boot_dd = gr.Dropdown(choices=BOOT_CHOICES, value=DEFAULT_BOOT, label="LASSO bootstraps", scale=1)
            with gr.Row():
                save_btn = gr.Button("Save", variant="primary")
                update_btn = gr.Button("Update", variant="secondary")
                rename_btn = gr.Button("Rename loaded version", size="sm")
            msg = gr.Markdown()
            gr.Markdown(COLUMN_LEGEND)
            results_file = gr.File(label="Results (Excel)", interactive=False)
        with gr.Tab("Rock 1"):
            rock1_md = gr.Markdown()
            rock1_tbl = gr.Dataframe(interactive=False, label="Fall from baseline, treated group")
            rock1_plot = gr.Plot(label="Fall from baseline, treated group")
            formula(F_ROCK1)
        with gr.Tab("Rock 2"):
            delta_only_tbl = gr.Dataframe(interactive=False, label="Meta-regression of ln HR on Δ (per 10 mg/dL)")
            formula(F_META)
            with gr.Row():
                marker_rb = gr.Radio([n for n, _ in A.MARKERS], value="apoB", label="Marker")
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
            lasso2_tbl = gr.Dataframe(interactive=False, label="LASSO: Δ and Residual")
            lasso7_tbl = gr.Dataframe(interactive=False, label="LASSO: 7 candidates")
            formula(F_LASSO)
        with gr.Tab("Other tables"):
            abs_tbl = gr.Dataframe(interactive=False, label="Absolute benefit per year")
            formula(F_ABS)
            rr_tbl = gr.Dataframe(interactive=False, label="Residual risk (treated group)")
            formula(F_RR)
            psd_tbl = gr.Dataframe(interactive=False, label="Percent per SD")
            formula(F_PSD)
    gr.HTML(NOTICE, elem_id="notice-bar")

    outputs = [state, status, rock1_md, rock1_tbl, rock1_plot, delta_only_tbl, rock2_plot, pred_md, inputs_tbl,
               rel_tbl, lasso2_tbl, lasso7_tbl, abs_tbl, rr_tbl, psd_tbl, results_file, calc_tbl]

    demo.load(on_start, None, outputs + [version_dd])
    update_btn.click(on_update, [data_df, version_dd, boot_dd, marker_rb, delta_sl, base_a, base_b, pct_sl],
                     outputs + [msg],
                     concurrency_limit=1)
    save_btn.click(on_save, [data_df, name_tb, version_dd], [version_dd, msg])
    rename_btn.click(on_rename, [name_tb, version_dd], [version_dd, msg])
    load_btn.click(on_load, [version_dd], [data_df, name_tb, msg])
    marker_rb.change(on_marker, [state, marker_rb, delta_sl], [rock2_plot, pred_md])
    delta_sl.release(on_marker, [state, marker_rb, delta_sl], [rock2_plot, pred_md])
    calc_inputs = [state, marker_rb, base_a, base_b, pct_sl]
    calc_btn.click(calculator, calc_inputs, calc_tbl)
    marker_rb.change(calculator, calc_inputs, calc_tbl)
    pct_sl.release(calculator, calc_inputs, calc_tbl)


def auth():
    user = os.environ.get("APP_USERNAME", "").strip()
    pw = os.environ.get("APP_PASSWORD", "").strip()
    return (user, pw) if user and pw else None


if __name__ == "__main__":
    demo.queue(max_size=20).launch(css=CSS, js=PIN_NOTICE_JS, auth=auth())
