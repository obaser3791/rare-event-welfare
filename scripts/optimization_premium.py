"""
Valuation of the estimated rule (Theorem 4(ii) of the paper).

For a plug-in rule d_bar(x) = 1{x'b_bar >= theta_n} and plug-in valuation
W_hat(d_bar) = E_X[d_bar(X){m_bar(X) - tau}], the theory gives

    E W_hat(d_bar) - W(d*) = E[d* m B] + R(d_bar){1 + o(1)},

a calibration term (linear in the bias of the fit) plus an optimization
premium equal to the targeting regret.  This script reports both pieces
for maximum likelihood, the penalized fit and the welfare-calibrated fit.
"""
import json, sys
import numpy as np
import final_mc as F


def run(lam_target, reps, n=F.N_COHORT, b2=(0.30, 0.60, 0.85), theta_q=0.85, seed=77):
    rng = np.random.default_rng(seed + int(lam_target))
    X, w = F.cells()
    b2 = np.asarray(b2, float)
    beta = np.concatenate([[F.solve_intercept(X, w, b2, lam_target / n)], b2])
    p = 1 / (1 + np.exp(-(X @ beta))); q = p @ w; lam = n * q; m = p / q
    Om = (X * (w * m)[:, None]).T @ X; Omi = np.linalg.inv(Om)
    quad = np.einsum("ij,jk,ik->i", X, Omi, X)
    om = ((w * m * quad)[:, None] * X).sum(0); lin = X @ (Omi @ om)
    eta = X @ beta; o = np.argsort(eta); cw = np.cumsum(w[o])
    theta = eta[o][np.searchsorted(cw, theta_q)]
    t = 1 / (1 + np.exp(-theta)); tau = t / q
    dstar = (eta >= theta).astype(float)
    W = w @ (dstar * (m - tau))
    bw = 1.5 * np.std(eta) / np.sqrt(lam)
    ker = np.exp(-0.5 * ((eta - theta) / bw) ** 2) / (bw * np.sqrt(2 * np.pi))
    M = (X * (w * ker)[:, None]).T @ X
    reg_th = tau * 0.5 * np.trace(M @ Omi) / lam
    cal_th = dict(ml=w @ (dstar * m * (quad - lin)) / (2 * lam),
                  pl=w @ (dstar * m * quad) / (2 * lam), wc=0.0)
    nc = np.round(n * w).astype(np.int64); nc[0] += n - nc.sum()
    acc = {k: {"fixed": [], "est": [], "reg": []} for k in ("ml", "pl", "wc")}
    for _ in range(reps):
        yc = rng.binomial(nc, p)
        bh = F.fit(X, nc, yc); bf = F.fit(X, nc, yc, firth=True)
        if bh is None or bf is None or np.max(np.abs(bh - beta)) > 25:
            continue
        pm = 1 / (1 + np.exp(-(X @ bh))); pf = 1 / (1 + np.exp(-(X @ bf)))
        qs = pf @ w; ls = n * qs
        Os = (X * (w * (pf / qs))[:, None]).T @ X
        qd = np.einsum("ij,jk,ik->i", X, np.linalg.inv(Os), X)
        pw = pf * np.exp(-qd / (2 * ls))
        for k, bb, ph in (("ml", bh, pm), ("pl", bf, pf), ("wc", bf, pw)):
            d = (X @ bb >= theta).astype(float)
            mh = ph / q
            acc[k]["fixed"].append(w @ (dstar * (mh - tau)) - W)
            acc[k]["est"].append(w @ (d * (mh - tau)) - W)
            acc[k]["reg"].append(W - w @ (d * (m - tau)))
    out = dict(lam=float(lam), tau=float(tau), W=float(W), reps=len(acc["ml"]["est"]),
               regret_theory_pct=float(100 * reg_th / W))
    for k in acc:
        A = {a: 100 * np.asarray(v) / W for a, v in acc[k].items()}
        ms = lambda v: [float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))]
        out[k] = dict(fixed_rule=ms(A["fixed"]), estimated_rule=ms(A["est"]),
                      regret=ms(A["reg"]), premium=ms(A["est"] - A["fixed"]),
                      calibration_theory=float(100 * cal_th[k] / W),
                      total_theory=float(100 * (cal_th[k] + reg_th) / W))
    return out


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    res = [run(224, reps), run(1122, reps)]
    json.dump(res, open("optimization_premium.json", "w"), indent=1)
    for r in res:
        print(f"lam={r['lam']:.0f} tau={r['tau']:.3f} W={r['W']:.4f} reps={r['reps']} regret theory {r['regret_theory_pct']:.3f}%")
        for k in ("ml", "pl", "wc"):
            a = r[k]
            print(f"  {k}: fixed {a['fixed_rule'][0]:+.3f}({a['fixed_rule'][1]:.3f}) th {a['calibration_theory']:+.3f} | "
                  f"estimated {a['estimated_rule'][0]:+.3f}({a['estimated_rule'][1]:.3f}) th {a['total_theory']:+.3f} | "
                  f"premium {a['premium'][0]:+.3f}({a['premium'][1]:.3f}) regret {a['regret'][0]:.3f}({a['regret'][1]:.3f})")
