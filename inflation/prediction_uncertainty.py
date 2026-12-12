import argparse
import csv
import glob
import os
import time
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import BEND, DATA, load_inflation, parse_numbers

warnings.filterwarnings("ignore")

N_MEMBERS = 10
COL = {"in-distribution test": "#257de0", "bend data: at rest": "#f47230",
       "bend data: bent, 0 kPa": "#00b894", "bend data: bent + inflated": "#f2a600"}
GROUPS = list(COL)
ALARM_WINDOW = 34  # about 2 s of frames
ALARM_PERCENTILE = 95


def load_bend_recording(folder):
    """Read one bend recording: EIT frames plus pressure, motor angle and cycle per frame."""
    t, v = [], []
    with open(os.path.join(folder, "eit.txt")) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            cols = line.split("\t")  # time_s, mean_diff, median_diff, v1..v256
            t.append(float(cols[0]))
            v.append(parse_numbers(cols[3]))
    t, v = np.array(t), np.array(v)

    press = np.genfromtxt(os.path.join(folder, "pressure.csv"), delimiter=",", names=True,
                          dtype=None, encoding=None)
    motor = np.genfromtxt(os.path.join(folder, "motor.csv"), delimiter=",", names=True)
    kpa = np.interp(t, press["time_s"], press["kpa"])
    deg = np.interp(t, motor["time_s"], motor["deg_from_origin"])

    starts = []
    with open(os.path.join(folder, "events.csv")) as f:
        for row in csv.reader(f):
            if len(row) >= 3 and row[1] == "seq" and "step 1:" in row[2]:
                starts.append(float(row[0]))
    cycle = np.searchsorted(np.array(starts), t, side="right")
    return dict(name=os.path.basename(folder).split("_")[0], t=t, v=v, kpa=kpa,
                deg=deg, cycle=cycle)


def frame_group(kpa, deg):
    g = np.full(len(kpa), None, dtype=object)
    g[(kpa < 0.3) & (np.abs(deg) < 5)] = "bend data: at rest"
    g[(kpa < 0.3) & (np.abs(deg) > 100)] = "bend data: bent, 0 kPa"
    g[(kpa > 3) & (np.abs(deg) > 100)] = "bend data: bent + inflated"
    return g


def make_member(kind, k, ridge_alpha):
    if kind == "Neural-net ensemble":
        net = MLPRegressor(hidden_layer_sizes=(128, 64), learning_rate_init=1e-2,
                           batch_size=32, alpha=1.0, max_iter=100, random_state=k)
        return make_pipeline(StandardScaler(), net)
    return make_pipeline(StandardScaler(), Ridge(alpha=ridge_alpha))


def fit_ensemble(kind, x, y):
    """Neural nets differ by random start, Ridge members by bootstrap resample."""
    ridge_alpha = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 30))) \
        .fit(x, y)[-1].alpha_
    members = []
    for k in range(N_MEMBERS):
        rows = np.arange(len(y))
        if kind == "Ridge ensemble (bootstrap)":
            rows = np.random.default_rng(k).integers(0, len(y), len(y))
        members.append(make_member(kind, k, ridge_alpha).fit(x[rows], y[rows]))
    return members


def predict_ensemble(members, x):
    """Return the mean prediction and the spread between members."""
    preds = np.array([m.predict(x) for m in members])
    return preds.mean(axis=0), preds.std(axis=0)


def pca_distance(x_train, x_test, n_comp=20):
    """Reconstruction error with 20 PCA directions of the training data."""
    sc = StandardScaler().fit(x_train)
    pca = PCA(n_comp, random_state=0).fit(sc.transform(x_train))

    def resid(a):
        z = sc.transform(a)
        return np.linalg.norm(z - pca.inverse_transform(pca.transform(z)), axis=1)
    return resid(x_train), resid(x_test)


def rolling_mean(a, k, segment):
    """Mean of the last k frames, restarting at every new segment."""
    out = np.empty_like(a)
    for s in np.unique(segment):
        idx = np.where(segment == s)[0]
        c = np.cumsum(np.vstack([np.zeros((1, a.shape[1])), a[idx]]), axis=0)
        for j in range(len(idx)):
            lo = max(0, j - k + 1)
            out[idx[j]] = (c[j + 1] - c[lo]) / (j + 1 - lo)
    return out


def fit_alarm(x, file_id, n_pressure_dirs=2):
    """Mahalanobis distance to the training noise, with the pressure directions removed."""
    sc = StandardScaler().fit(x)
    means = np.array([x[file_id == f].mean(0) for f in np.unique(file_id)])
    pdirs = PCA(n_pressure_dirs, random_state=0).fit(sc.transform(means))

    def remove_pressure(a):
        z = sc.transform(a)
        return z - pdirs.inverse_transform(pdirs.transform(z))

    noise = np.vstack([remove_pressure(x[file_id == f]) - remove_pressure(x[file_id == f]).mean(0)
                       for f in np.unique(file_id)])
    precision = LedoitWolf().fit(noise).precision_

    def score(a):
        res = remove_pressure(a)
        return np.sqrt(np.einsum("ij,jk,ik->i", res, precision, res))
    return score


def summary(err, sd, scale):
    z = np.abs(err) / np.maximum(sd, 1e-9)
    return dict(n=len(err), rmse=np.sqrt(np.mean(err ** 2)), bias=np.mean(err),
                mean_sd=np.mean(sd), cov1=np.mean(z <= 1), cov2=np.mean(z <= 2),
                cov1_cal=np.mean(z <= 1 * scale), cov2_cal=np.mean(z <= 2 * scale))


def coverage_curve(err, sd, scale, levels):
    z = np.abs(err) / np.maximum(sd * scale, 1e-9)
    return np.array([np.mean(z <= norm.ppf(0.5 + q / 2)) for q in levels])


def load_recordings(folder, x, y, rep, useful, keep_cycle1):
    """Load the bend recordings and re-zero them with their own at-rest frames."""
    rest_train = x[y == 0].mean(axis=0)
    recs = []
    for sub in sorted(glob.glob(os.path.join(folder, "*"))):
        if not os.path.exists(os.path.join(sub, "eit.txt")):
            continue
        r = load_bend_recording(sub)
        if not np.array_equal(r["v"].std(axis=0) > 0, useful):
            print("  WARNING: the always-zero columns differ from the training data!")
        r["v"] = r["v"][:, useful]
        r["group"] = frame_group(r["kpa"], r["deg"])
        keep = np.ones(len(r["t"]), bool)
        if r["name"].startswith("6cm") and not keep_cycle1:
            keep = r["cycle"] >= 2  # pump was blocked in cycle 1
        r["keep"] = keep
        rest = (r["group"] == "bend data: at rest") & keep
        drift = np.abs(r["v"][rest].mean(0) - rest_train).mean()
        rep_to_rep = np.abs(x[(y == 0) & (rep == 1)].mean(0) - x[(y == 0) & (rep == 3)].mean(0)).mean()
        print(f"{r['name']}: {len(r['t'])} frames ({keep.sum()} kept), max pressure {r['kpa'].max():.1f} kPa. "
              f"At-rest drift vs training: {drift:.4f} (normal repetition-to-repetition: {rep_to_rep:.4f})")
        r["v_raw"] = r["v"]
        r["v"] = r["v"] - r["v"][rest].mean(axis=0) + rest_train
        recs.append(r)
    if not recs:
        raise FileNotFoundError(f"No sub-folders with eit.txt found in {folder}")
    return recs


def run_alarm(x, y, rep, recs):
    """Set the alarm threshold on held-out repetitions and score the bend frames."""
    file_id = rep * 100 + y.astype(int)
    id_scores = []
    for r_out in np.unique(rep):
        tr, te = rep != r_out, rep == r_out
        score = fit_alarm(x[tr], file_id[tr])
        id_scores.append(score(rolling_mean(x[te], ALARM_WINDOW, file_id[te])))
    id_scores = np.concatenate(id_scores)
    alarm_thr = np.percentile(id_scores, ALARM_PERCENTILE)
    score = fit_alarm(x, file_id)
    for r in recs:
        r["alarm_score"] = score(rolling_mean(r["v"], ALARM_WINDOW, np.zeros(len(r["t"]))))
        r["alarm"] = r["alarm_score"] > alarm_thr
    print(f"\nUnfamiliar-input alarm: threshold {alarm_thr:.1f} (= {ALARM_PERCENTILE}th percentile "
          f"of held-out inflation frames, so 5% false alarms there)")
    alarm_groups = {"in-distribution test": id_scores}
    for g in GROUPS[1:]:
        alarm_groups[g] = np.concatenate([r["alarm_score"][(r["group"] == g) & r["keep"]] for r in recs])
        print(f"  {g:28s} alarm on {np.mean(alarm_groups[g] > alarm_thr):.0%} of frames")
    return alarm_thr, alarm_groups


def run_ensemble(kind, x, y, rep, recs, alarm_thr, rows):
    """In-distribution and bend-data results for one kind of ensemble."""
    print(f"\n=== {kind} ({N_MEMBERS} members)")
    err_id, sd_id, pca_id, pca_tr_id = [], [], [], []
    for r_out in np.unique(rep):
        tr, te = rep != r_out, rep == r_out
        members = fit_ensemble(kind, x[tr], y[tr])
        mu, sd = predict_ensemble(members, x[te])
        err_id.append(mu - y[te])
        sd_id.append(sd)
        a, b = pca_distance(x[tr], x[te])
        pca_tr_id.append(a)
        pca_id.append(b)
    err_id, sd_id = np.concatenate(err_id), np.concatenate(sd_id)
    # stretch sigma so it matches the real held-out error (inflation data only)
    scale = np.sqrt(np.mean((err_id / sd_id) ** 2))
    print(f"  in-distribution RMSE {np.sqrt(np.mean(err_id ** 2)):.2f} kPa, "
          f"mean sigma {sd_id.mean():.2f} kPa, calibration factor {scale:.2f}")

    members = fit_ensemble(kind, x, y)
    pca_train, _ = pca_distance(x, x[:5])
    pca_thr = np.percentile(pca_train, 99)
    groups = {"in-distribution test": (err_id, sd_id, None)}
    for r in recs:
        r[kind] = predict_ensemble(members, r["v"])
        r[kind + " raw"] = predict_ensemble(members, r["v_raw"])
        _, r["pca"] = pca_distance(x, r["v"])
    for g in GROUPS[1:]:
        e, s, p = [], [], []
        for r in recs:
            m = (r["group"] == g) & r["keep"]
            mu, sd = r[kind]
            e.append(mu[m] - r["kpa"][m])
            s.append(sd[m])
            p.append(r["pca"][m])
        groups[g] = (np.concatenate(e), np.concatenate(s), np.concatenate(p))
    id_flag = np.mean(np.concatenate(pca_id) > np.percentile(np.concatenate(pca_tr_id), 99))

    for g, (e, s, p) in groups.items():
        st = summary(e, s, scale)
        st["pca_flag"] = id_flag if p is None else np.mean(p > pca_thr)
        rows.append((kind, g, st))
        print(f"  {g:28s} n={st['n']:5d} RMSE {st['rmse']:5.2f} bias {st['bias']:+5.2f} | "
              f"mean sigma {st['mean_sd']:.2f} | inside +-1s {st['cov1']:.0%} +-2s {st['cov2']:.0%} "
              f"| after calibration +-1s {st['cov1_cal']:.0%} +-2s {st['cov2_cal']:.0%} "
              f"| PCA says unfamiliar {st['pca_flag']:.0%}")
    for r in recs:
        mu, sd = r[kind + " raw"]
        m = (r["group"] == "bend data: at rest") & r["keep"]
        print(f"  WITHOUT re-zeroing, {r['name']} at rest: predicted {mu[m].mean():.1f} kPa "
              f"(true 0), sigma {sd[m].mean():.2f}")

    # fix 1: widen sigma by score / threshold when the alarm is on
    wide = {}
    for g in GROUPS[1:]:
        e_all, s_all = [], []
        for r in recs:
            m = (r["group"] == g) & r["keep"]
            mu, sd = r[kind]
            factor = np.maximum(1.0, r["alarm_score"][m] / alarm_thr)
            e_all.append(mu[m] - r["kpa"][m])
            s_all.append(sd[m] * scale * factor)
        e_all, s_all = np.concatenate(e_all), np.concatenate(s_all)
        wide[g] = np.mean(np.abs(e_all) <= 2 * s_all)

    # fix 2: one widening factor for bent frames, learned on the other recording
    def bent(r):
        return (np.abs(r["deg"]) > 100) & r["keep"]

    angle_cov = {}
    for i, r_test in enumerate(recs):
        r_fit = recs[1 - i] if len(recs) == 2 else r_test
        mu, sd = r_fit[kind]
        m = bent(r_fit)
        k_angle = np.sqrt(np.mean(((mu[m] - r_fit["kpa"][m]) / (sd[m] * scale)) ** 2))
        mu, sd = r_test[kind]
        m = bent(r_test)
        angle_cov[r_test["name"]] = (k_angle, np.mean(np.abs(mu[m] - r_test["kpa"][m])
                                                      <= 2 * k_angle * scale * sd[m]))
        r_test["angle_factor"] = np.where(np.abs(r_test["deg"]) > 100, k_angle, 1.0)
    angle_group = {}
    for g in GROUPS[1:]:
        hits = []
        for r in recs:
            m = (r["group"] == g) & r["keep"]
            mu, sd = r[kind]
            hits.append(np.abs(mu[m] - r["kpa"][m]) <= 2 * scale * sd[m] * r["angle_factor"][m])
        angle_group[g] = np.mean(np.concatenate(hits))
    print("  inside +-2 sigma with the alarm widening: "
          + ", ".join(f"{g[11:]} {v:.0%}" for g, v in wide.items()))
    print("  inside +-2 sigma with the bend-angle rule (factor learned on the other recording): "
          + ", ".join(f"{n} x{k:.1f} -> {c:.0%}" for n, (k, c) in angle_cov.items()))
    return dict(groups=groups, scale=scale, wide=wide, angle=angle_cov, angle_group=angle_group)


def write_table(rows, out):
    with open(os.path.join(out, "table_confidence.csv"), "w") as f:
        f.write("ensemble,group,n_frames,rmse_kPa,bias_kPa,mean_sigma_kPa,inside_1sigma,inside_2sigma,"
                "inside_1sigma_calibrated,inside_2sigma_calibrated,pca_unfamiliar\n")
        for kind, g, s in rows:
            f.write(f"{kind},{g},{s['n']},{s['rmse']:.3f},{s['bias']:.3f},{s['mean_sd']:.3f},"
                    f"{s['cov1']:.3f},{s['cov2']:.3f},{s['cov1_cal']:.3f},{s['cov2_cal']:.3f},"
                    f"{s['pca_flag']:.3f}\n")


def fig_timeseries(recs, results, kind, out):
    sc = results[kind]["scale"]
    fig, ax = plt.subplots(3, len(recs), figsize=(6 * len(recs), 7), sharex="col",
                           gridspec_kw=dict(height_ratios=[3, 1.4, 1]))
    ax = np.atleast_2d(ax).reshape(3, len(recs))
    for j, r in enumerate(recs):
        mu, sd = r[kind]
        t = r["t"]
        ax[0, j].fill_between(t, mu - 2 * sc * sd, mu + 2 * sc * sd, color="#257de0", alpha=0.25,
                              lw=0, label="prediction +-2 sigma (calibrated)")
        ax[0, j].plot(t, mu, color="#257de0", lw=1, label="predicted pressure")
        ax[0, j].plot(t, r["kpa"], color="black", lw=1.2, label="measured pressure")
        if not r["keep"].all():
            ax[0, j].axvspan(t[0], t[~r["keep"]][-1], color="0.9", zorder=0, label="excluded (cycle 1)")
        ax[0, j].set_ylabel("pressure (kPa)")
        ax[0, j].set_title(f"{r['name']}: {kind}")
        ax[1, j].plot(t, sc * sd, color="#257de0", lw=1)
        ax[1, j].axhline(sc * np.median(results[kind]["groups"]["in-distribution test"][1]),
                         color="0.4", ls="--", lw=1, label="typical in-distribution")
        ax[1, j].set_ylabel("sigma (kPa)")
        ax[1, j].legend(loc="upper right", fontsize=8, frameon=False)
        ax[2, j].plot(t, r["deg"], color="#00b894", lw=1)
        ax[2, j].set_ylabel("bend (deg)")
        ax[2, j].set_xlabel("time (s)")
    ax[0, 0].legend(loc="upper left", fontsize=8, frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig11_conf_timeseries.png"), dpi=150)
    plt.close()


def fig_spread(results, kinds, out):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, kind in enumerate(kinds):
        grp = results[kind]["groups"]
        data = [grp[g][1] for g in GROUPS]
        bp = ax[i].boxplot(data, showfliers=False, patch_artist=True, widths=0.6,
                           medianprops=dict(color="black"))
        for patch, g in zip(bp["boxes"], GROUPS):
            patch.set_facecolor(COL[g])
            patch.set_alpha(0.7)
        labels = [g.replace("bend data: ", "bend:\n") + f"\nreal RMSE {np.sqrt(np.mean(grp[g][0] ** 2)):.1f} kPa"
                  for g in GROUPS]
        ax[i].set_xticks(range(1, 5), labels, fontsize=8)
        ax[i].set_ylabel("ensemble spread sigma (kPa, before calibration)")
        ax[i].set_title(kind)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig12_conf_spread_by_group.png"), dpi=150)
    plt.close()


def fig_calibration(results, kinds, levels, out):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for i, kind in enumerate(kinds):
        grp, sc = results[kind]["groups"], results[kind]["scale"]
        ax[i].plot([0, 1], [0, 1], "k--", lw=1, label="perfectly calibrated")
        for g in GROUPS:
            e, s, _ = grp[g]
            ax[i].plot(levels, coverage_curve(e, s, sc, levels), color=COL[g], lw=2, label=g)
            ax[i].plot(levels, coverage_curve(e, s, 1.0, levels), color=COL[g], lw=1, ls=":")
        ax[i].set_xlabel("promised coverage (e.g. 0.95 = +-2 sigma)")
        ax[i].set_title(f"{kind}\nsolid: calibrated (x{sc:.1f}), dotted: raw sigma", fontsize=10)
        ax[i].set_xlim(0, 1)
        ax[i].set_ylim(0, 1)
    ax[0].set_ylabel("real fraction of frames inside the interval")
    ax[0].legend(fontsize=8, frameon=False, loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig13_conf_calibration.png"), dpi=150)
    plt.close()


def fig_error_vs_sigma(results, kinds, out):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
    for i, kind in enumerate(kinds):
        grp, sc = results[kind]["groups"], results[kind]["scale"]
        e = np.concatenate([grp[g][0] for g in GROUPS])
        s = np.concatenate([grp[g][1] for g in GROUPS]) * sc
        edges = np.quantile(s, np.linspace(0, 1, 11))
        b = np.clip(np.digitize(s, edges[1:-1]), 0, 9)
        xs = [s[b == k].mean() for k in range(10)]
        ys = [np.sqrt(np.mean(e[b == k] ** 2)) for k in range(10)]
        top = max(max(xs), max(ys)) * 1.1
        ax[i].plot([0, top], [0, top], "k--", lw=1, label="error = sigma")
        ax[i].plot(xs, ys, "o-", color="#257de0", ms=8, lw=2, label="10 bins of frames")
        corr = np.corrcoef(s, np.abs(e))[0, 1]
        ax[i].set_title(f"{kind}\ncorrelation(sigma, |error|) = {corr:.2f}", fontsize=10)
        ax[i].set_xlabel("calibrated sigma (kPa)")
        ax[i].set_ylabel("real RMSE in that bin (kPa)")
        ax[i].legend(fontsize=8, frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig14_conf_error_vs_sigma.png"), dpi=150)
    plt.close()


def fig_alarm(recs, alarm_thr, alarm_groups, out):
    fig, ax = plt.subplots(2, len(recs) + 1, figsize=(5.5 * (len(recs) + 1), 5.5),
                           gridspec_kw=dict(height_ratios=[2, 1]))
    for j, r in enumerate(recs):
        t = r["t"]
        ax[0, j].plot(t, r["alarm_score"], color="#257de0", lw=1, label="unfamiliarity score")
        ax[0, j].axhline(alarm_thr, color="#e0402b", ls="--", lw=1.2, label="alarm threshold")
        if not r["keep"].all():
            ax[0, j].axvspan(t[0], t[~r["keep"]][-1], color="0.9", zorder=0, label="excluded (cycle 1)")
        ax[0, j].set_title(r["name"])
        ax[0, j].set_ylabel("score (noise units)")
        ax[1, j].plot(t, r["kpa"], color="black", lw=1, label="pressure (kPa)")
        ax[1, j].plot(t, r["deg"] / 20, color="#00b894", lw=1, label="bend angle / 20 (deg)")
        ax[1, j].set_xlabel("time (s)")
        ax[1, j].set_ylim(-1, max(r["kpa"].max(), r["deg"].max() / 20) * 1.6)
        ax[1, j].legend(fontsize=7, frameon=False, loc="upper center", ncol=2)
    ax[0, 0].legend(fontsize=8, frameon=False, loc="upper left")
    data = [alarm_groups[g] for g in GROUPS]
    bp = ax[0, -1].boxplot(data, showfliers=False, patch_artist=True, widths=0.6,
                           medianprops=dict(color="black"))
    for patch, g in zip(bp["boxes"], GROUPS):
        patch.set_facecolor(COL[g])
        patch.set_alpha(0.7)
    ax[0, -1].axhline(alarm_thr, color="#e0402b", ls="--", lw=1.2)
    ax[0, -1].set_xticks(range(1, 5), [""] * 4)
    ax[0, -1].set_title("score per group")
    rates = [np.mean(alarm_groups[g] > alarm_thr) * 100 for g in GROUPS]
    ax[1, -1].bar(range(1, 5), rates, color=[COL[g] for g in GROUPS], width=0.6)
    for k, v in enumerate(rates):
        ax[1, -1].text(k + 1, v + 2, f"{v:.0f}%", ha="center", fontsize=8)
    ax[1, -1].set_ylim(0, 110)
    ax[1, -1].set_ylabel("alarm on (% frames)")
    ax[1, -1].set_xticks(range(1, 5), [g.replace("bend data: ", "bend:\n") for g in GROUPS], fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig15_alarm.png"), dpi=150)
    plt.close()


def fig_alarm_coverage(results, kinds, out):
    fig, ax = plt.subplots(1, len(kinds), figsize=(5.5 * len(kinds), 4), sharey=True)
    for i, kind in enumerate(kinds):
        res = results[kind]
        before = [summary(*res["groups"][g][:2], res["scale"])["cov2_cal"] * 100 for g in GROUPS[1:]]
        after = [res["wide"][g] * 100 for g in GROUPS[1:]]
        angle = [res["angle_group"][g] * 100 for g in GROUPS[1:]]
        xx = np.arange(3)
        ax[i].bar(xx - 0.27, before, 0.26, color="#9c9c9c", label="calibrated sigma only")
        ax[i].bar(xx, after, 0.26, color="#257de0", label="+ EIT alarm widening")
        ax[i].bar(xx + 0.27, angle, 0.26, color="#00b894", label="+ bend-angle rule")
        for x0, v in zip(np.r_[xx - 0.27, xx, xx + 0.27], before + after + angle):
            ax[i].text(x0, v + 1.5, f"{v:.0f}", ha="center", fontsize=8)
        ax[i].axhline(95, color="black", ls="--", lw=1, label="target 95%")
        ax[i].set_xticks(xx, [g.replace("bend data: ", "") for g in GROUPS[1:]], fontsize=8)
        ax[i].set_ylim(0, 130)
        ax[i].set_title(kind)
    ax[0].set_ylabel("frames inside +-2 sigma (%)")
    ax[0].legend(fontsize=8, frameon=False, loc="upper center", ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig16_alarm_coverage.png"), dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Ensemble error bars, calibration and the unfamiliar-input alarm.")
    parser.add_argument("--data", default=DATA)
    parser.add_argument("--bend", default=BEND)
    parser.add_argument("--out", default="results")
    parser.add_argument("--keep-cycle1", action="store_true",
                        help="keep cycle 1 of the 6 cm run (pump-blocked warnings)")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    x, y, rep, _ = load_inflation(args.data)
    useful = x.std(axis=0) > 0
    x = x[:, useful]
    print(f"Training data: {len(y)} frames, {x.shape[1]} values, pressures {sorted(set(y))} kPa")

    recs = load_recordings(args.bend, x, y, rep, useful, args.keep_cycle1)
    alarm_thr, alarm_groups = run_alarm(x, y, rep, recs)

    rows, results = [], {}
    levels = np.linspace(0.05, 0.99, 30)
    for kind in ["Neural-net ensemble", "Ridge ensemble (bootstrap)"]:
        results[kind] = run_ensemble(kind, x, y, rep, recs, alarm_thr, rows)

    write_table(rows, args.out)
    kinds = list(results)
    fig_timeseries(recs, results, kinds[0], args.out)
    fig_spread(results, kinds, args.out)
    fig_calibration(results, kinds, levels, args.out)
    fig_error_vs_sigma(results, kinds, args.out)
    fig_alarm(recs, alarm_thr, alarm_groups, args.out)
    fig_alarm_coverage(results, kinds, args.out)

    print(f"\nSaved table_confidence.csv and fig11-fig16 in {args.out}/ ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
