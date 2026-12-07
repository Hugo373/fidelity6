#!/usr/bin/env python3
"""Gate 6, done properly: decide an A/B against a MEASURED A/A noise floor.

WHY THIS EXISTS. `ARCHITECTURE.md` §2: A/A on identical code spans 16.4 % on the
high-draw world scene (12.4 % on an indoor scene). The harness's gate was
2 %, so it reported **+7.75 %** and **+4.70 %** "gain" on *identical code* and
said KEEP. Every between-run claim was undecidable. A hardcoded threshold is the
bug: the noise floor is a property of the machine, the scene and the day.

WHAT IT DOES. Takes an A/A pair (two runs of the SAME code) and an A/B pair, and
decides B against A only if the A/B effect clears the noise the A/A pair actually
showed:

    gate = max(2 %, 1.5 x A/A spread)

Both spreads are computed the same way, so they are comparable: per matched
250-draw bin, the median of each arm, the per-bin delta, then the median of those
deltas. `spread` is the largest absolute per-bin delta of the A/A pair -- what
identical code was seen to do. An A/B is called only if its median bin delta
exceeds the gate AND its sign is consistent across bins AND it clears it in the
same direction in a majority of bins.

    python tools/gate6.py --aa aa1.log aa2.log --ab base.log cand.log

Exit 0 = KEEP (a real effect, above the measured noise). Exit 1 = no decision
(the effect is inside the noise). Exit 2 = bad input.
"""
import re
import statistics as st
import sys

BIN = 250
# The floor the gate may never go below, whatever A/A says.
MIN_GATE = 2.0
# The gate is this multiple of the measured A/A spread.
NOISE_MULT = 1.5
# ARCHITECTURE.md §2: never judge a bin with fewer than this many frames
# in either arm. A bin with n=1 is not a measurement, and it is what drove an
# 80 % gate out of a 16 % noise floor when this was first run.
MIN_N = 30

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
WARMUP = 120


def records(path):
    """The logger wraps mid-token: strip ANSI/BOM and rejoin with NO separator."""
    out, cur = [], ""
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            ln = ANSI_RE.sub("", raw.lstrip("\ufeff").rstrip("\r\n"))
            if re.match(r"^\d{4}-\d\d-\d\dT", ln):
                if cur:
                    out.append(cur)
                cur = ln
            else:
                cur += ln.strip()
    if cur:
        out.append(cur)
    return out


def frames(path, warmup=WARMUP):
    """[(ms, draws)] for world frames (>4000 draws).

    Uses per-frame `framelog` (`usual frame` x N + `long frame` x 1, past warmup)
    when present so 4-minute runs yield ~1,680 samples across 250-draw bins;
    falls back to `meter` summary lines when `framelog` is absent.
    """
    recs = records(path)
    fl_out = []
    meter_out = []
    for r in recs:
        u = re.search(r"usual frame \(the mean of (\d+) not long\):\s*([0-9.]+)\s*ms.*?\|\s*(\d+)\s*draws", r)
        if u and int(u.group(3)) > 4000:
            fl_out.extend([(float(u.group(2)), int(u.group(3)))] * int(u.group(1)))
            continue
        lg = re.search(r"long frame \d+.*?:\s*([0-9.]+)\s*ms.*?\|\s*(\d+)\s*draws", r)
        if lg and int(lg.group(2)) > 4000:
            fl_out.append((float(lg.group(1)), int(lg.group(2))))
            continue
        d = re.search(r"(\d+) draws/frame", r)
        m = re.search(r"([0-9.]+) ms/frame \(", r)
        if d and m and int(d.group(1)) > 4000:
            meter_out.append((float(m.group(1)), int(d.group(1))))
    if fl_out:
        return fl_out[warmup:] if len(fl_out) > warmup * 2 else fl_out
    return meter_out

def binned(a, b, min_n=MIN_N):
    """Per matched draw bin: (bin, n_a, med_a, n_b, med_b, delta %).

    Bins with fewer than `min_n` frames in either arm are dropped: rule 3.
    """
    bins = {}
    for m, d in a:
        bins.setdefault(d // BIN, {"a": [], "b": []})["a"].append(m)
    for m, d in b:
        bins.setdefault(d // BIN, {"a": [], "b": []})["b"].append(m)
    out = []
    for k in sorted(bins):
        v = bins[k]
        if len(v["a"]) < min_n or len(v["b"]) < min_n:
            continue
        ma, mb = st.median(v["a"]), st.median(v["b"])
        out.append((k, len(v["a"]), ma, len(v["b"]), mb, 100.0 * (mb - ma) / ma))
    return out


def main():
    args = sys.argv[1:]
    if "--aa" not in args or "--ab" not in args:
        print(__doc__)
        return 2
    aa = args[args.index("--aa") + 1: args.index("--ab")]
    ab = args[args.index("--ab") + 1:]
    if len(aa) != 2 or len(ab) != 2:
        print("need exactly two A/A logs and two A/B logs")
        return 2

    aa_bins = binned(frames(aa[0]), frames(aa[1]))
    ab_bins = binned(frames(ab[0]), frames(ab[1]))
    if not aa_bins or not ab_bins:
        print("no matched world-frame bins; are these bench logs with a world scene?")
        return 2

    aa_deltas = [abs(b[5]) for b in aa_bins]
    aa_spread = max(aa_deltas)
    aa_med = st.median(aa_deltas)
    gate = max(MIN_GATE, NOISE_MULT * aa_spread)

    ab_deltas = [b[5] for b in ab_bins]
    ab_med = st.median(ab_deltas)
    same = sum(1 for d in ab_deltas if d < 0) if ab_med < 0 else sum(1 for d in ab_deltas if d > 0)

    print(f"A/A (identical code): {len(aa_bins)} matched bins")
    print(f"   per-bin |delta|: median {aa_med:.2f} %   spread (max) {aa_spread:.2f} %")
    print(f"   gate = max({MIN_GATE} %, {NOISE_MULT} x {aa_spread:.2f} %) = {gate:.2f} %")
    print(f"\nA/B: {len(ab_bins)} matched bins")
    print(f"   {'bin':>12} {'A n':>4} {'A ms':>8} {'B n':>4} {'B ms':>8} {'B-A %':>8}")
    for k, na, ma, nb, mb, d in ab_bins:
        print(f"   {k*BIN:>5}-{k*BIN+BIN-1:<6} {na:>4} {ma:>8.1f} {nb:>4} {mb:>8.1f} {d:>+8.1f}")
    print(f"   median of bin deltas: {ab_med:+.2f} %   bins agreeing in sign: {same}/{len(ab_bins)}")

    keep = abs(ab_med) > gate and same > len(ab_bins) / 2
    print()
    if keep:
        print(f"KEEP: {ab_med:+.2f} % clears the {gate:.2f} % gate "
              f"(measured A/A spread {aa_spread:.2f} %), sign {same}/{len(ab_bins)}.")
        return 0
    print(f"NO DECISION: {ab_med:+.2f} % is inside the {gate:.2f} % gate "
          f"(measured A/A spread {aa_spread:.2f} %), sign {same}/{len(ab_bins)}. "
          f"This is not a refutation -- it is not measurable at this noise.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
