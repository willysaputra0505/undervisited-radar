"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot (/input/<id>.in) and writes a ranked list of at most 10
eligible game ids (< 25,000 visits) to /output/<id>.out.

Method (fitted offline on the 12 public practice snapshots; weights in
weights.json):
  1. Week-type classification from the median 7-day platform ratio
     (median over games of last-7-days / first-7-days visits). Below 0.92
     the week is a no-breakout week and the answer is an empty list.
  2. Ranking by blending two models by rank average:
     - a logistic regression on breakout,
     - a regression on log10(30-day gain + 1), turned into
       P(gain >= 100,000 - visits) with the fitted residual sigma.
     Features are spike-robust and computed over each game's post-launch
     window (days since its first non-zero day), so a one-day spike cannot
     fake a high level and a brand-new game's launch rate is judged on its
     own few days, with favorites share and session length as staying-power
     signals.
  3. List length adapts to the predicted week kind (quiet 3, normal 6,
     viral 10).

Standard library only. Deterministic: no randomness, no network, no clock.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return float(s[m])
    return (s[m - 1] + s[m]) / 2.0


def logslope(ys):
    """Slope of log(y+1) against day index (least squares)."""
    n = len(ys)
    if n < 2:
        return 0.0
    xs = list(range(n))
    mx = (n - 1) / 2.0
    my = sum(math.log(y + 1.0) for y in ys) / n
    num = sum((x - mx) * (math.log(y + 1.0) - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0


def features(g):
    d = [float(v) for v in g["daily_visits"]]
    n = len(d)
    v = g["visits"]
    fav = g["favorites"] / v if v > 0 else 0.0
    sess = g["avg_session_min"]
    age = g["days_since_release"]
    nz_idx = [i for i, x in enumerate(d) if x > 0]
    nz = len(nz_idx)
    w = d[nz_idx[0]:] if nz > 0 else d
    k = len(w)
    medw = median(w) if k > 0 else 0.0
    cap = 3.0 * medw if medw > 0 else 0.0
    ww = [min(x, cap) if cap > 0 else x for x in w]
    last7w = ww[-7:]
    lvl = median(last7w) if k > 0 else 0.0
    lvl3 = median(ww[-3:]) if k > 0 else 0.0
    slope_all = logslope(ww)
    slope7 = logslope(ww[-7:])
    slope3 = logslope(ww[-3:]) if k >= 3 else slope7
    if k > 1:
        ld = [math.log(ww[i + 1] + 1.0) - math.log(ww[i] + 1.0)
              for i in range(k - 1)]
        ldiff_std = (sum((x - sum(ld) / len(ld)) ** 2 for x in ld) / len(ld)) ** 0.5
    else:
        ldiff_std = 0.0
    spike = (max(w) / medw) if k > 0 and medw > 0 else 1.0
    prev = median(ww[:-1]) if k > 1 else (ww[-1] if k == 1 else 0.0)
    jump = (w[-1] / prev) if k > 0 and prev > 0 else 1.0
    launch = sum(w[:3]) / min(3, k) if k > 0 else 0.0
    first7 = sum(d[:7]) / min(7, n)
    last7full = sum(d[-7:]) / min(7, n)
    r7 = last7full / max(first7, 1.0)
    meanw = sum(ww) / k if k > 0 else 0.0
    cv = ((sum((x - meanw) ** 2 for x in ww) / k) ** 0.5 / meanw) if k > 0 and meanw > 0 else 0.0
    new = 1.0 if nz <= 5 else 0.0
    loglvl = math.log10(lvl + 1)
    return [
        loglvl,                                    # 0
        math.log10(lvl3 + 1),                     # 1
        slope_all,                                 # 2
        slope7,                                    # 3
        slope3,                                    # 4
        slope7 - slope_all,                        # 5
        math.log10(max(r7, 0.01)),                 # 6
        fav,                                       # 7
        sess / 10.0,                               # 8
        math.log10(max(age, 1)),                   # 9
        math.log10(max(spike, 1.0)),               # 10
        math.log10(max(jump, 0.01)),               # 11
        cv,                                        # 12
        math.log10(max(v, 1)),                     # 13
        nz / max(n, 1),                            # 14
        math.log10(launch + 1),                    # 15
        new,                                       # 16
        loglvl * slope7,                           # 17
        fav * (sess / 10.0),                       # 18
        new * math.log10(launch + 1),              # 19
        new * fav,                                 # 20
        new * (sess / 10.0),                       # 21
        ldiff_std,                                 # 22
        slope7 * (1.0 if k >= 7 else 0.5),         # 23
    ]


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def apply_linear(x, model):
    w = model["weights"]
    mu = model["mu"]
    sd = model["sd"]
    z = w[0]
    for i, xi in enumerate(x):
        s = sd[i] if sd[i] != 0 else 1.0
        z += w[i + 1] * (xi - mu[i]) / s
    return z


def week_ratio(games):
    ratios = []
    for g in games:
        d = g["daily_visits"]
        s1 = sum(d[:7])
        s2 = sum(d[-7:])
        if s1 > 0:
            ratios.append(s2 / s1)
    return median(ratios) if ratios else 1.0


def predict_kind(ratio, th):
    if ratio < th["none_max"]:
        return "none"
    if ratio < th["quiet_max"]:
        return "quiet"
    if ratio < th["normal_max"]:
        return "normal"
    return "viral"


def rank_games(games, weights):
    xs = [features(g) for g in games]
    p_log = [sigmoid(apply_linear(x, weights["logistic"])) for x in xs]
    sigma = weights["gain"].get("sigma", 0.5)
    p_gain = []
    for g, x in zip(games, xs):
        pred = apply_linear(x, weights["gain"])
        need = 100000 - g["visits"]
        z = (pred - math.log10(need + 1.0)) / sigma if sigma > 0 else 0.0
        p_gain.append(norm_cdf(z))

    def ranks(scores):
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        r = [0] * len(scores)
        for pos, i in enumerate(order):
            r[i] = pos
        return r

    r1 = ranks(p_log)
    r2 = ranks(p_gain)
    blended = [a + b for a, b in zip(r1, r2)]
    order = sorted(range(len(games)), key=lambda i: (blended[i], games[i]["id"]))
    return order


def main():
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        # The harness exposes the mounts via env vars (process driver) or
        # as /input and /output (docker sandbox on the server).
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if not ins:
            return
        in_path = os.path.join(in_dir, ins[0])
        out_path = os.path.join(out_dir, ins[0][:-3] + ".out")
        os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(HERE, "weights.json")) as f:
        weights = json.load(f)
    with open(in_path) as f:
        snap = json.load(f)
    games = snap["games"]
    kind = predict_kind(week_ratio(games), weights["thresholds"])
    length = weights["lengths"][kind]
    ranked = []
    if length > 0:
        elig = [g for g in games if g["visits"] < 25000]
        if elig:
            order = rank_games(elig, weights)
            ranked = [elig[i]["id"] for i in order[:length]]
    with open(out_path, "w") as f:
        json.dump({"ranked": ranked}, f)


if __name__ == "__main__":
    main()
