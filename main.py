#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file from MAKEFUN_INPUT_DIR (default /input):
    {"timestamps": [...elapsed days...], "values": [...amplitudes...]}
and writes one JSON line per .out file to MAKEFUN_OUTPUT_DIR (default
/output) with the same stem:
    {"label": "<one of five labels>", "onset_time": <days or null>}

Labels
------
sustained_rise    baseline keeps rising until the end of the series
step_stable       baseline moves to a lasting higher plateau
spike_recovery    a real multi-reading, multi-day lift that returns to baseline
no_change         baseline is essentially flat (drift and transients included)
insufficient_data too few active readings, too short an active span, or the
                  only elevation sits in the last few readings (rules A/B/C)

Method (log10 amplitudes, per-series relative levels -- the rules give no
absolute active/floor threshold):
  1. split active readings from low floor readings at the largest log gap
     below the series median (needs a >= 0.18 gap and a low cluster);
  2. drop isolated single-point glitches for shape work (they still count
     for rules A/B);
  3. baseline = median of active logs, corrected by the first-ten median
     when the change starts early and would otherwise pollute it;
  4. runs of readings above baseline + 0.06; skip short low transients;
  5. rule C for tail-only elevation, then the confirmed-change counts and
     spans; finally tell step / rise / spike / recurring apart from how the
     series behaves after the first real run.

Python 3.13 standard library only. No clock, no unseeded randomness, no
hash-order dependence: two runs on the same input write identical bytes.
"""

import json
import math
import os

# Thresholds.  Amplitudes are compared in log10 units; times in days.
ELEV = 0.06            # reading counts as elevated above the baseline
GAP_CUT = 0.18         # log gap that can split floor readings from active ones
FLOOR_MEDIAN = -0.523  # log10(0.3): lower cluster must sit below this to split
GLITCH_DEV = 0.30      # isolated point deviating this much from both neighbours
GLITCH_NEAR = 0.15     # ... while those neighbours agree within this much
EARLY_SHIFT = 0.05     # first-ten median this far below the median resets base
MIN_ACTIVE = 15        # rule A: active readings
MIN_SPAN = 14.0        # rule B: active span in days
MIN_PRE = 6            # confirmed change: readings before onset
MIN_PRE_SPAN = 10.0    # confirmed change: days before onset
MIN_POST = 7           # confirmed change: readings at/after onset
MIN_POST_SPAN = 14.0   # confirmed change: days at/after onset
TAIL_AMP = 0.15        # tail-run amplitude below this is drift, not a step
JUMP = 0.04            # onset jump at/above this is abrupt, not drift
TRANSIENT_AMP = 0.22   # bump below this median lift is a transient
TRANSIENT_LEN = 3      # transient: at most this many readings
TRANSIENT_SPAN = 2.0   # transient: at most this many days
SAME_LEVEL = 0.2       # runs this close in level count as the same regime
RISE_SPLIT = 0.15      # second-half minus first-half median above this = rising
RETURN_TOL = 0.10      # level within this of baseline counts as returned
SPIKE_LEN = 3          # spike: at least this many readings
SPIKE_SPAN = 1.0       # spike: at least this many days
TAIL_MAX = 5           # rule C: at most this many elevated tail readings
TAIL_DAYS = 7.0        # rule C: tail elevation younger than this many days


def median_of(values):
    """Median of a non-empty list, computed from a sorted copy."""
    ordered = sorted(values)
    count = len(ordered)
    mid = count // 2
    if count % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def split_active(logs):
    """Return indices of active readings, dropping a low floor cluster.

    Looks for the largest gap between sorted log values that sits below
    the series median.  The split only happens when that gap is at least
    GAP_CUT wide and the median of the lower cluster is below
    FLOOR_MEDIAN: without both conditions a genuinely low-level series
    would be cut apart by mistake.
    """
    count = len(logs)
    order = sorted(range(count), key=lambda i: logs[i])
    vals = [logs[i] for i in order]
    med = median_of(logs)
    best_gap = 0.0
    best_at = -1
    for j in range(count - 1):
        if vals[j + 1] > med:
            break
        gap = vals[j + 1] - vals[j]
        if gap > best_gap:
            best_gap = gap
            best_at = j
    if best_at >= 0 and best_gap >= GAP_CUT:
        lower = vals[:best_at + 1]
        if median_of(lower) < FLOOR_MEDIAN:
            cut = vals[best_at]
            return [i for i in range(count) if logs[i] > cut]
    return list(range(count))


def drop_glitches(times, logs):
    """Remove isolated single-point glitches from an active series.

    A reading is a glitch when it deviates from both immediate neighbours
    by at least GLITCH_DEV while the neighbours agree within GLITCH_NEAR.
    Only interior singles are removed: a real step or spike has a
    neighbour on its own level, and a dense burst of readings is not
    isolated, so neither is touched.
    """
    keep = [True] * len(logs)
    for i in range(1, len(logs) - 1):
        if (abs(logs[i] - logs[i - 1]) >= GLITCH_DEV
                and abs(logs[i] - logs[i + 1]) >= GLITCH_DEV
                and abs(logs[i + 1] - logs[i - 1]) <= GLITCH_NEAR):
            keep[i] = False
    kept_times = [t for t, k in zip(times, keep) if k]
    kept_logs = [v for v, k in zip(logs, keep) if k]
    return kept_times, kept_logs


def baseline_of(logs):
    """Baseline log level of the active series.

    Starts from the median of all active logs.  When the change starts
    early, most readings sit after the change and the plain median is
    polluted upwards; if the median of the first ten readings sits more
    than EARLY_SHIFT below it, the first-ten median is the baseline.
    """
    base = median_of(logs)
    head = median_of(logs[:10])
    if head < base - EARLY_SHIFT:
        return head
    return base


def merge_runs(logs, runs):
    """Join runs split by readings that only dip just under the run
    threshold: neighbouring runs merge when the gap is short and every
    gap reading already sits at their level. A genuine return to
    baseline between blips has gap readings at baseline, so it stays
    split."""
    if len(runs) < 2:
        return runs
    merged = [list(runs[0])]
    for run in runs[1:]:
        prev = merged[-1]
        gap = logs[prev[1]:run[0]]
        if (run[0] - prev[1] <= 3 and gap
                and all(abs(g - prev[2]) <= 0.08 and abs(g - run[2]) <= 0.08 for g in gap)):
            prev[1] = run[1]
            prev[2] = median_of(logs[prev[0]:prev[1]])
        else:
            merged.append(list(run))
    return [tuple(r) for r in merged]


def find_runs(logs, base):
    """Maximal runs of consecutive readings above base + ELEV.

    Returns a list of (start, end, median) with end exclusive.  A run's
    median is taken over its own readings, all of which are elevated.
    """
    runs = []
    i = 0
    total = len(logs)
    while i < total:
        if logs[i] > base + ELEV:
            j = i + 1
            while j < total and logs[j] > base + ELEV:
                j += 1
            runs.append((i, j, median_of(logs[i:j])))
            i = j
        else:
            i += 1
    return merge_runs(logs, runs)


def is_substantial(times, run):
    """A run that lasts long enough to be a real operating level."""
    start, end, _med = run
    return end - start >= 5 and times[end - 1] - times[start] >= 2.0


def step_or_rise(logs, start):
    """Tell a lasting plateau from a rise that is still going.

    Splits the post-onset segment into halves: if the second half sits
    clearly above the first, the series is still rising; otherwise it
    settled on a plateau (whether it jumped there or ramped up to it).
    """
    segment = logs[start:]
    half = len(segment) // 2
    if half == 0:
        return "step_stable"
    first = median_of(segment[:half])
    second = median_of(segment[half:])
    if second - first > RISE_SPLIT:
        return "sustained_rise"
    return "step_stable"


def rise_onset(times, logs, base, start, end, med):
    """Onset of a rising run.

    A run only starts once readings clear base + 0.06, so for a slow
    ramp the run start lags the true takeoff by days. Take the level
    the run departed from (median of its first five readings) and
    extrapolate the early climb back to it with a least-squares line
    through the clearly rising readings; never report later than the
    first sustained departure from that level.
    """
    plain = (times[start - 1] + times[start]) / 2 if start > 0 else times[start]
    if step_or_rise(logs, start) != "sustained_rise":
        return plain
    first = logs[start:start + 5]
    if len(first) < 3:
        return plain
    level = median_of(first)
    thr = None
    for j in range(start, end):
        if logs[j] > level + 0.05:
            nxt = logs[j + 1:j + 4]
            if len(nxt) == 3 and median_of(nxt) > level + 0.03:
                thr = (times[j - 1] + times[j]) / 2 if j > 0 else times[j]
                break
    xs = []
    ys = []
    for j in range(start, end):
        if level + 0.10 <= logs[j] <= level + 0.50:
            xs.append(times[j])
            ys.append(logs[j])
    fit = None
    if len(xs) >= 3:
        n = len(xs)
        mx = sum(xs) / n
        my = sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        if sxx > 0:
            slope = sxy / sxx
            if slope > 0:
                fit = (level - (my - slope * mx)) / slope
    if fit is not None and fit >= times[start] - 30.0:
        if thr is None or fit <= thr:
            return fit
    if thr is not None:
        return thr
    return plain


def describe_change(times, logs, base, runs, pos):
    """Classify the run at runs[pos]; (None, None) means look further.

    The run starts at index start and ends at end (exclusive).  Onset is
    the midpoint between the last pre-run reading and the first run
    reading, so it can fall inside a sampling gap.

    The key question is what the series does right after the run: the
    median of the next few readings is compared with the halfway point
    between the baseline and the run's own level.  Above halfway the
    level persisted (a step or a rise); below it the run fell back
    (a spike, a recurring level, or a mere bump).
    """
    start, end, med = runs[pos]
    if med - base < 0.10 and end < len(logs) and times[end - 1] - times[start] < 5.0:
        return (None, None)
    if not is_substantial(times, runs[pos]):
        after = logs[end:end + 5]
        after_med = median_of(after) if after else None
        before = logs[max(0, start - 5):start]
        before_med = median_of(before) if before else base
        if after_med is not None and len(after) >= 5 and after_med < before_med + 0.06:
            return (None, None)
        if after_med is not None and after_med < base + 0.10 and med - base < 0.10:
            return (None, None)
    # The run threshold only catches readings clearly above base, so a
    # small step's leading readings can sit below it and the run starts
    # late. Walk the start back over readings that already sit at the
    # run's level, so the onset lands on the first departed reading.
    while start > 0 and abs(logs[start - 1] - med) <= 0.08 and logs[start - 1] > base + 0.04:
        start -= 1
    jump = logs[start] - logs[start - 1]
    onset = rise_onset(times, logs, base, start, end, med)
    if end == len(logs):
        # Elevation runs to the end of the series: a step, a rise, or
        # just a slow drift that never really left the baseline.
        if med - base < TAIL_AMP and jump < JUMP:
            return "no_change", None
        return step_or_rise(logs, start), onset
    after = logs[end:end + 5]
    after_med = median_of(after) if after else base
    halfway = base + (med - base) / 2.0
    if after_med > halfway:
        # The level stayed up after the run: a step or a rise.
        return step_or_rise(logs, start), onset
    # The run fell back toward baseline right after it ended.
    final_med = median_of(logs[-5:])
    if abs(final_med - med) <= max(0.05, (med - base) / 4.0) and not any(q != pos and is_substantial(times, runs[q]) and abs(runs[q][2] - med) <= 0.2 for q in range(len(runs))):
        # ...but the run's level is back by the end of the series, so
        # the level persisted overall (a dip in the middle, or a return
        # to an earlier high regime).
        return step_or_rise(logs, start), onset
    if is_substantial(times, runs[pos]):
        for other in runs[pos + 1:]:
            if (is_substantial(times, other)
                    and abs(other[2] - med) <= SAME_LEVEL):
                return "no_change", None
    span = times[end - 1] - times[start]
    if (med - base >= TRANSIENT_AMP and end - start >= SPIKE_LEN
            and span >= SPIKE_SPAN):
        return "spike_recovery", onset
    return None, None


def classify(active_times, times, logs):
    """Classify one de-glitched active series.  Returns (label, onset)."""
    if len(active_times) < MIN_ACTIVE:
        return "insufficient_data", None
    if active_times[-1] - active_times[0] < MIN_SPAN:
        return "insufficient_data", None
    base = baseline_of(logs)
    runs = [r for r in find_runs(logs, base) if r[1] - r[0] >= 2]
    if not runs:
        return "no_change", None
    pos = 0
    while pos < len(runs):
        start, end, _med = runs[pos]
        label, onset = describe_change(times, logs, base, runs, pos)
        if label is None:
            pos += 1
            continue
        # First real candidate.  Rule C: the only elevation is a short
        # run at the very tail of the series.
        if end == len(logs) and 2 <= end - start <= TAIL_MAX:
            first_tail = times[start]
            earlier = [t for t in active_times if t < first_tail]
            before = earlier[-1] if earlier else first_tail
            middle = (before + first_tail) / 2.0
            if active_times[-1] - middle < TAIL_DAYS:
                return "insufficient_data", None
        # Confirmed-change counts and spans (rule 1.5).  The grey zone
        # between rule C and a confirmed change defaults to
        # insufficient_data, as the rules leave it unassigned.
        onset_t = times[start]
        pre = [t for t in active_times if t < onset_t]
        post = [t for t in active_times if t >= onset_t]
        if len(pre) < MIN_PRE or (pre[-1] - pre[0]) < MIN_PRE_SPAN:
            return "insufficient_data", None
        if len(post) < MIN_POST or active_times[-1] - onset_t < MIN_POST_SPAN:
            return "insufficient_data", None
        label, onset = describe_change(times, logs, base, runs, pos)
        if label is None:
            pos += 1
            continue
        return label, onset
    return "no_change", None


def solve_one(payload):
    """Classify one input payload; returns the output dict."""
    stamps = payload["timestamps"]
    values = payload["values"]
    logs = [math.log10(v) if v > 0 else math.log10(1e-12) for v in values]
    active = split_active(logs)
    active_times = [stamps[i] for i in active]
    active_logs = [logs[i] for i in active]
    times, clean = drop_glitches(active_times, active_logs)
    label, onset = classify(active_times, times, clean)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = times[0]
        onset = min(max(onset, stamps[0]), stamps[-1])
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        result = solve_one(payload)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
