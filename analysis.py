import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.linear_model import lars_path
import warnings
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

MARKERS = [("apoB", "apob"), ("LDL-C", "ldl"), ("non-HDL-C", "nonhdl")]
SD_BOEKHOLDT = {"apoB": 27.0, "LDL-C": 32.0, "non-HDL-C": 36.0}

NUMERIC_COLUMNS = [
    "hr", "ci_low", "ci_high", "followup", "secondary", "non_ldlr", "dose_comparison",
    "ln_baseline_risk", "e_t", "n_t", "e_c", "n_c",
    "base_c_apob", "apob_c", "base_t_apob", "apob_t",
    "base_c_ldl", "ldl_c", "base_t_ldl", "ldl_t",
    "base_c_nonhdl", "nonhdl_c", "base_t_nonhdl", "nonhdl_t",
]
ALL_COLUMNS = ["trial"] + NUMERIC_COLUMNS + ["delta_override_ldl"]
BINARY_COLUMNS = ["secondary", "non_ldlr", "dose_comparison"]


class DataError(ValueError):
    pass


def validate(df, labels=None):
    labels = labels or {}
    name = lambda c: labels.get(c, c)
    df = pd.DataFrame(df).copy()
    missing = [c for c in ALL_COLUMNS if c not in df.columns]
    if missing:
        raise DataError("Missing columns: " + ", ".join(name(c) for c in missing))
    df = df[ALL_COLUMNS]
    df["trial"] = df["trial"].astype(str).str.strip()
    df = df[df["trial"].ne("") & df["trial"].ne("nan")].reset_index(drop=True)
    if len(df) < 5:
        raise DataError("At least 5 trials are needed.")
    if df["trial"].duplicated().any():
        raise DataError("Trial names must be unique.")
    for c in NUMERIC_COLUMNS + ["delta_override_ldl"]:
        df[c] = pd.to_numeric(df[c].replace("", np.nan), errors="coerce")
    bad = [f"{t}: {name(c)}" for c in NUMERIC_COLUMNS for t, v in zip(df["trial"], df[c]) if not np.isfinite(v)]
    if bad:
        raise DataError("Empty or non-numeric values: " + "; ".join(bad[:8]) + (" …" if len(bad) > 8 else ""))
    problems = []
    for _, r in df.iterrows():
        t = r["trial"]
        if not (0 < r["ci_low"] <= r["hr"] <= r["ci_high"]):
            problems.append(f"{t}: needs 0 < CI low ≤ HR ≤ CI high")
        if r["followup"] <= 0:
            problems.append(f"{t}: follow-up must be > 0")
        for a, n in (("e_t", "n_t"), ("e_c", "n_c")):
            if not (0 <= r[a] <= r[n] and r[n] > 0):
                problems.append(f"{t}: {name(a)} must be between 0 and {name(n)}")
        for c in BINARY_COLUMNS:
            if r[c] not in (0, 1):
                problems.append(f"{t}: {name(c)} must be 0 or 1")
        for _, m in MARKERS:
            for c in (f"base_c_{m}", f"{m}_c", f"base_t_{m}", f"{m}_t"):
                if r[c] <= 0:
                    problems.append(f"{t}: {name(c)} must be > 0")
    if problems:
        raise DataError("; ".join(problems[:8]) + (" …" if len(problems) > 8 else ""))
    return df


def derive(df):
    out = df.copy()
    out["yi"] = np.log(out["hr"])
    out["vi"] = ((np.log(out["ci_high"]) - np.log(out["ci_low"])) / 3.92) ** 2
    for name, m in MARKERS:
        delta = (out[f"{m}_c"] - out[f"base_c_{m}"]) - (out[f"{m}_t"] - out[f"base_t_{m}"])
        if m == "ldl":
            delta = out["delta_override_ldl"].where(out["delta_override_ldl"].notna(), delta)
        out[f"delta_{name}"] = delta
        out[f"residual_{name}"] = out[f"{m}_t"]
        out[f"pctdrop_{name}"] = (out[f"base_t_{m}"] - out[f"{m}_t"]) / out[f"base_t_{m}"] * 100
    return out


def _fit_fixed(y, v, X, tau2):
    w = 1.0 / (v + tau2)
    XtW = X.T * w
    cov = np.linalg.inv(XtW @ X)
    b = cov @ (XtW @ y)
    return b, cov, w


def _reml_negll(tau2, y, v, X):
    b, cov, w = _fit_fixed(y, v, X, tau2)
    r = y - X @ b
    return 0.5 * (np.sum(np.log(v + tau2)) + np.log(np.linalg.det(X.T @ (X * w[:, None]))) + np.sum(w * r ** 2))


def _tau2_reml(y, v, X):
    upper = max(10.0 * np.var(y), 1.0)
    res = optimize.minimize_scalar(_reml_negll, bounds=(0.0, upper), args=(y, v, X), method="bounded",
                                   options={"xatol": 1e-12})
    tau2 = res.x
    if _reml_negll(0.0, y, v, X) <= res.fun:
        tau2 = 0.0
    return float(tau2)


def rma(y, v, X, names):
    y = np.asarray(y, float)
    v = np.asarray(v, float)
    X = np.asarray(X, float)
    k, p = X.shape
    tau2 = _tau2_reml(y, v, X)
    b, cov, w = _fit_fixed(y, v, X, tau2)
    r = y - X @ b
    s2 = np.sum(w * r ** 2) / (k - p)
    cov_kh = cov * s2
    se = np.sqrt(np.diag(cov_kh))
    df = k - p
    tval = b / se
    pval = 2 * stats.t.sf(np.abs(tval), df)
    crit = stats.t.ppf(0.975, df)
    W = np.diag(1.0 / v)
    P = W - W @ X @ np.linalg.inv(X.T @ W @ X) @ X.T @ W
    s2typ = (k - p) / np.trace(P)
    i2 = 100 * tau2 / (tau2 + s2typ)
    return {
        "names": names, "b": b, "se": se, "cov": cov_kh, "p": pval, "ci_low": b - crit * se, "ci_high": b + crit * se,
        "tau2": tau2, "i2": i2, "k": k, "df": df,
    }


def r2(tau2_null, tau2):
    if tau2_null <= 0:
        return 0.0
    return max(0.0, (tau2_null - tau2) / tau2_null) * 100


def rock1(d):
    rows = []
    for _, r in d.iterrows():
        drops = {n: r[f"pctdrop_{n}"] for n, _ in MARKERS}
        compare = dict(drops)
        if r["trial"].upper().startswith("REVEAL"):
            compare.pop("LDL-C")
        least = min(compare, key=compare.get)
        rows.append({"Trial": r["trial"], "apoB fall (%)": drops["apoB"], "LDL-C fall (%)": drops["LDL-C"],
                     "non-HDL-C fall (%)": drops["non-HDL-C"], "Falls least": least})
    t = pd.DataFrame(rows)
    wins = int((t["Falls least"] == "apoB").sum())
    return t, wins


def delta_residual_inputs(d):
    t = pd.DataFrame({"Trial": d["trial"], "HR": d["hr"]})
    for n, _ in MARKERS:
        t[f"Δ {n}"] = d[f"delta_{n}"]
    for n, _ in MARKERS:
        t[f"Residual {n}"] = d[f"residual_{n}"]
    return t


def _hr_row(label, fit, idx, tau2_null):
    b, lo, hi = fit["b"][idx], fit["ci_low"][idx], fit["ci_high"][idx]
    return {"HR per 10 mg/dL": np.exp(b), "95% CI": f"{np.exp(lo):.3f}–{np.exp(hi):.3f}", "p": fit["p"][idx],
            "R² (%)": r2(tau2_null, fit["tau2"])}


def relative_models(d):
    y, v = d["yi"].values, d["vi"].values
    null = rma(y, v, np.ones((len(y), 1)), ["intercept"])
    rows, fits = [], {}
    for n, _ in MARKERS:
        D = d[f"delta_{n}"].values / 10
        R = d[f"residual_{n}"].values / 10
        one = np.ones_like(D)
        fd = rma(y, v, np.column_stack([one, D]), ["intercept", "delta"])
        fr = rma(y, v, np.column_stack([one, R]), ["intercept", "residual"])
        fj = rma(y, v, np.column_stack([one, D, R]), ["intercept", "delta", "residual"])
        fits[n] = {"delta": fd, "residual": fr, "joint": fj}
        for model, fit, idxs in (("Δ alone", fd, [(1, "Δ")]), ("Residual alone", fr, [(1, "Residual")]),
                                 ("Δ + Residual", fj, [(1, "Δ"), (2, "Residual")])):
            for idx, term in idxs:
                row = {"Marker": n, "Model": model, "Term": term}
                row.update(_hr_row(term, fit, idx, null["tau2"]))
                rows.append(row)
    return pd.DataFrame(rows), fits, null


def absolute_models(d):
    pt = d["e_t"] / d["n_t"]
    pc = d["e_c"] / d["n_c"]
    fu = d["followup"]
    y = ((pc - pt) / fu * 100).values
    v = ((pt * (1 - pt) / d["n_t"] + pc * (1 - pc) / d["n_c"]) / fu ** 2 * 1e4).values
    null = rma(y, v, np.ones((len(y), 1)), ["intercept"])
    rows = []
    for n, _ in MARKERS:
        D = d[f"delta_{n}"].values / 10
        R = d[f"residual_{n}"].values / 10
        one = np.ones_like(D)
        for model, X, terms in (("Δ alone", np.column_stack([one, D]), ["Δ"]),
                                ("Residual alone", np.column_stack([one, R]), ["Residual"]),
                                ("Δ + Residual", np.column_stack([one, D, R]), ["Δ", "Residual"])):
            f = rma(y, v, X, ["intercept"] + terms)
            for i, term in enumerate(terms, start=1):
                rows.append({"Marker": n, "Model": model, "Term": term,
                             "Events avoided /100 pt-yr per 10 mg/dL": f["b"][i],
                             "95% CI": f"{f['ci_low'][i]:.2f} to {f['ci_high'][i]:.2f}", "p": f["p"][i],
                             "R² (%)": r2(null["tau2"], f["tau2"])})
    return pd.DataFrame(rows)


def residual_risk(d):
    p = d["e_t"] / d["n_t"]
    fu = d["followup"]
    y = (p / fu * 100).values
    v = (p * (1 - p) / d["n_t"] / fu ** 2 * 1e4).values
    null = rma(y, v, np.ones((len(y), 1)), ["intercept"])
    rows = []
    for n, _ in MARKERS:
        R = d[f"residual_{n}"].values / 10
        one = np.ones_like(R)
        for model, X in (("Residual alone", np.column_stack([one, R])),
                         ("Residual + secondary prevention", np.column_stack([one, R, d["secondary"].values]))):
            f = rma(y, v, X, ["intercept", "residual"] + (["secondary"] if X.shape[1] == 3 else []))
            row = {"Marker": n, "Model": model, "Residual slope (%/yr per 10 mg/dL)": f["b"][1],
                   "95% CI": f"{f['ci_low'][1]:.2f} to {f['ci_high'][1]:.2f}", "p (Residual)": f["p"][1]}
            row["Secondary prevention (%/yr)"] = f["b"][2] if X.shape[1] == 3 else np.nan
            row["p (secondary)"] = f["p"][2] if X.shape[1] == 3 else np.nan
            row["R² (%)"] = r2(null["tau2"], f["tau2"])
            row["I² (%)"] = f["i2"]
            rows.append(row)
    return pd.DataFrame(rows)


def percent_per_sd(d, fits):
    rows = []
    y, v = d["yi"].values, d["vi"].values
    for n, _ in MARKERS:
        sd = SD_BOEKHOLDT[n]
        fall = d[f"delta_{n}"].values / sd
        ok = fall > 0
        yy = y[ok] / fall[ok]
        vv = v[ok] / fall[ok] ** 2
        pooled = rma(yy, vv, np.ones((ok.sum(), 1)), ["intercept"])
        b, lo, hi = pooled["b"][0], pooled["ci_low"][0], pooled["ci_high"][0]
        fd = fits[n]["delta"]
        slope_sd = fd["b"][1] * sd / 10
        rows.append({"Marker": n, "SD (mg/dL)": sd,
                     "Pooled % lower risk per 1 SD": (1 - np.exp(b)) * 100,
                     "95% CI": f"{(1 - np.exp(hi)) * 100:.1f}–{(1 - np.exp(lo)) * 100:.1f}",
                     "Meta-regression % per 1 SD": (1 - np.exp(slope_sd)) * 100,
                     "Trials used": int(ok.sum())})
    return pd.DataFrame(rows)


def _standardize(X, w):
    wn = w / w.sum()
    mu = wn @ X
    sd = np.sqrt(wn @ (X - mu) ** 2)
    sd[sd < 1e-12] = 1.0
    return (X - mu) / sd, mu, sd


def _lambda_path(Xs, y, w, nlam=100):
    wn = w / w.sum()
    ybar = wn @ y
    lmax = np.max(np.abs((wn * (y - ybar)) @ Xs))
    n, p = Xs.shape
    ratio = 1e-4 if n > p else 1e-2
    if lmax <= 0:
        lmax = 1e-6
    return np.exp(np.linspace(np.log(lmax), np.log(lmax * ratio), nlam))


def _path(X, y, w, lams):
    Xs, mu, sd = _standardize(X, w)
    wn = w / w.sum()
    n = len(y)
    xbar = wn @ Xs
    ybar = wn @ y
    scale = np.sqrt(n * wn)[:, None]
    Xt = (Xs - xbar) * scale
    yt = (y - ybar) * scale[:, 0]
    alphas, _, coefs = lars_path(Xt, yt, method="lasso")
    a = alphas[::-1]
    C = coefs[:, ::-1]
    Bs = np.column_stack([np.interp(lams, a, C[j]) for j in range(Xt.shape[1])])
    B = Bs / sd
    A = ybar - Bs @ xbar - B @ mu
    return A, B


def lasso_1se(X, y, w, nlam=100):
    Xs, _, _ = _standardize(X, w)
    lams = _lambda_path(Xs, y, w, nlam)
    n = len(y)
    errs = np.zeros((n, len(lams)))
    for i in range(n):
        m = np.arange(n) != i
        A, B = _path(X[m], y[m], w[m], lams)
        pred = A + B @ X[i]
        errs[i] = (y[i] - pred) ** 2
    wn = w / w.sum()
    cvm = wn @ errs
    cvsd = np.sqrt((wn @ (errs - cvm) ** 2) / (n - 1))
    imin = int(np.argmin(cvm))
    ok = np.where(cvm <= cvm[imin] + cvsd[imin])[0]
    i1se = int(ok.min())
    A, B = _path(X, y, w, lams)
    order = []
    for j in range(X.shape[1]):
        nz = np.where(B[:, j] != 0)[0]
        order.append(int(nz.min()) if len(nz) else len(lams))
    return B[i1se], order, lams[i1se]


def lasso(d, marker, candidates, n_boot=200, seed=2026, progress=None):
    names = {"delta": "Δ", "residual": "Residual", "followup": "Follow-up", "ln_baseline_risk": "ln baseline risk",
             "secondary": "Secondary prevention", "non_ldlr": "Non-LDLR drug", "dose_comparison": "Dose comparison"}
    cols = {"delta": d[f"delta_{marker}"].values / 10, "residual": d[f"residual_{marker}"].values / 10,
            "followup": d["followup"].values, "ln_baseline_risk": d["ln_baseline_risk"].values,
            "secondary": d["secondary"].values, "non_ldlr": d["non_ldlr"].values,
            "dose_comparison": d["dose_comparison"].values}
    X = np.column_stack([cols[c] for c in candidates]).astype(float)
    y = d["yi"].values
    v = d["vi"].values
    tau2_0 = rma(y, v, np.ones((len(y), 1)), ["intercept"])["tau2"]
    w = 1.0 / (v + tau2_0)
    beta, order, _ = lasso_1se(X, y, w)
    rng = np.random.default_rng(seed)
    keep = np.zeros(len(candidates))
    sign_neg = np.zeros(len(candidates))
    done = 0
    for b in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        bb, _, _ = lasso_1se(X[idx], y[idx], w[idx])
        keep += bb != 0
        sign_neg += bb < 0
        done += 1
        if progress is not None and b % 20 == 0:
            progress((b + 1) / n_boot)
    rank = np.argsort(order, kind="stable")
    entry = np.empty(len(candidates), int)
    entry[rank] = np.arange(1, len(candidates) + 1)
    rows = []
    for j, c in enumerate(candidates):
        rows.append({"Marker": marker, "Candidate": names[c], "Order of entry": int(entry[j]),
                     "Coefficient at 1-SE": beta[j],
                     "Kept in bootstraps (%)": keep[j] / done * 100 if done else np.nan,
                     "Of those, negative (%)": sign_neg[j] / keep[j] * 100 if keep[j] else np.nan})
    return pd.DataFrame(rows), done


def predict_relative(fit, delta_mg):
    x = np.array([1.0, delta_mg / 10])
    est = float(x @ fit["b"])
    se = float(np.sqrt(x @ fit["cov"] @ x))
    crit = stats.t.ppf(0.975, fit["df"])
    return np.exp(est), np.exp(est - crit * se), np.exp(est + crit * se)


def lasso_tables(d, n_boot=100, progress=None):
    lasso_dr, lasso_7 = [], []
    total = len(MARKERS) * 2
    step = 0
    for n, _ in MARKERS:
        for cands, store in ((["delta", "residual"], lasso_dr),
                             (["delta", "residual", "followup", "ln_baseline_risk", "secondary", "non_ldlr",
                               "dose_comparison"], lasso_7)):
            sub = None
            if progress is not None:
                base = step / total
                sub = lambda f, base=base: progress(base + f / total)
            t, _ = lasso(d, n, cands, n_boot=n_boot, progress=sub)
            store.append(t)
            step += 1
    return pd.concat(lasso_dr, ignore_index=True), pd.concat(lasso_7, ignore_index=True)


def data_key(data, n_boot):
    import hashlib
    payload = data.to_csv(index=False, float_format="%.10g").encode() + str(n_boot).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def run_all(df, n_boot=100, progress=None, lasso_cache=None, labels=None):
    data = validate(df, labels)
    d = derive(data)
    r1, wins = rock1(d)
    inputs = delta_residual_inputs(d)
    rel, fits, null = relative_models(d)
    ab = absolute_models(d)
    rr = residual_risk(d)
    psd = percent_per_sd(d, fits)
    key = data_key(data, n_boot)
    if lasso_cache is not None and key in lasso_cache:
        l2, l7 = lasso_cache[key]
    else:
        l2, l7 = lasso_tables(d, n_boot=n_boot, progress=progress)
        if lasso_cache is not None:
            lasso_cache[key] = (l2, l7)
    return {
        "data": data, "derived": d, "rock1": r1, "rock1_wins": wins, "inputs": inputs, "relative": rel,
        "fits": fits, "tau2_null": null["tau2"], "absolute": ab, "residual_risk": rr, "percent_sd": psd,
        "lasso_dr": l2, "lasso_7": l7, "n_boot": n_boot, "key": key,
    }
