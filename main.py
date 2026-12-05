import json
import sys
import os


def load_input(path):
    with open(path, 'r') as f:
        data = json.load(f)
    return data['timestamps'], data['values']


def write_output(path, label, onset_time):
    out = {'label': label, 'onset_time': onset_time}
    with open(path, 'w') as f:
        json.dump(out, f)


def moving_median(arr, w):
    result = []
    for i in range(len(arr)):
        lo = max(0, i - w // 2)
        hi = min(len(arr), i + w // 2 + 1)
        window = sorted(arr[lo:hi])
        result.append(window[len(window) // 2])
    return result


def segment_slope(times, values):
    if len(values) < 2:
        return 0.0
    t_span = times[-1] - times[0]
    if t_span == 0:
        return 0.0
    return (values[-1] - values[0]) / t_span


def classify(ts, vals):
    n = len(ts)
    if n == 0:
        return 'insufficient_data', None

    t0, t1 = ts[0], ts[-1]
    span = t1 - t0

    min_v = min(vals)
    max_v = max(vals)

    # Active threshold: values clearly above the floor
    gap = max_v - min_v
    active_threshold = min_v + max(0.01, gap * 0.01)

    active_idx = [i for i in range(n) if vals[i] > active_threshold]
    active_count = len(active_idx)

    # Rule A: fewer than 15 active readings
    if active_count < 15:
        return 'insufficient_data', None

    # Rule B: span < 14 days
    if span < 14.0:
        return 'insufficient_data', None

    active_ts = [ts[i] for i in active_idx]
    active_vals = [vals[i] for i in active_idx]
    act_t0, act_t1 = active_ts[0], active_ts[-1]
    active_span = act_t1 - act_t0

    # Rule C: upward departure only at very end, 2-5 elevated readings, < 7 days from midpoint
    if active_count >= 5:
        last_five = active_vals[-5:]
        prev_vals = active_vals[:-5]
        if prev_vals:
            prev_max = max(prev_vals)
            elevated = [v for v in last_five if v > prev_max * 1.5]
            if 2 <= len(elevated) <= 5:
                mid = (act_t0 + act_t1) / 2
                if act_t1 - mid < 7.0:
                    return 'insufficient_data', None

    # Smooth with moving median
    w = max(3, len(active_vals) // 10)
    smooth = moving_median(active_vals, w)
    m = len(smooth)

    # Slopes of first and second halves
    mid = m // 2
    slope_first = segment_slope(active_ts[:mid], smooth[:mid]) if mid >= 2 else 0.0
    slope_second = segment_slope(active_ts[mid:], smooth[mid:]) if m - mid >= 2 else 0.0

    # Overall trend
    first_third = smooth[:max(1, m // 3)]
    last_third = smooth[-max(1, m // 3):]
    fq_avg = sum(first_third) / len(first_third)
    lq_avg = sum(last_third) / len(last_third)

    # Spike detection: peak much higher, then drops back
    max_val = max(active_vals)
    max_idx = active_vals.index(max_val)
    before_vals = active_vals[:max_idx] if max_idx > 0 else []
    after_vals = active_vals[max_idx + 1:] if max_idx < len(active_vals) - 1 else []
    before_avg = sum(before_vals) / len(before_vals) if before_vals else max_val
    after_avg = sum(after_vals) / len(after_vals) if after_vals else max_val

    is_spike = max_val > before_avg * 2.0 and after_avg < max_val * 0.6 and after_avg < before_avg * 1.3

    # Step detection: find best sustained level shift via split point
    best_jump_idx = -1
    best_score = 0
    for i in range(6, len(smooth) - 7):
        lb = sum(smooth[:i]) / i
        la = sum(smooth[i:]) / (len(smooth) - i)
        if lb > 0:
            pre_spread = max(smooth[:i]) - min(smooth[:i]) if i > 1 else 0
            post_spread = max(smooth[i:]) - min(smooth[i:]) if len(smooth) - i > 1 else 0
            noise = max(pre_spread, post_spread, 0.01)
            score = abs(la - lb) / noise
            if score > best_score:
                best_score = score
                best_jump_idx = i

    jump_idx = best_jump_idx
    level_before = sum(smooth[:max(1, jump_idx)]) / max(1, jump_idx) if jump_idx > 0 else smooth[0]
    level_after = sum(smooth[max(1, jump_idx):]) / max(1, len(smooth) - max(1, jump_idx)) if jump_idx < len(smooth) else smooth[-1]

    level_shift = abs(level_after - level_before)
    rel_jump = level_after / level_before if level_before > 0 else float('inf')
    significant_jump = rel_jump > 1.08 or level_shift > max(level_before * 0.1, 0.1)

    # Both sides relatively flat (low slope)
    slope_pre = segment_slope(active_ts[:max(2, jump_idx)], smooth[:max(2, jump_idx)]) if jump_idx >= 2 else 0.0
    slope_post = segment_slope(active_ts[jump_idx:], smooth[jump_idx:]) if len(smooth) - jump_idx >= 2 else 0.0

    # Pre/post spread must be small relative to level shift (stable plateaus on both sides)
    pre_spread = max(smooth[:jump_idx]) - min(smooth[:jump_idx]) if jump_idx > 1 else 0
    post_spread = max(smooth[jump_idx:]) - min(smooth[jump_idx:]) if len(smooth) - jump_idx > 1 else 0
    # Post-drift over the after-period must be small relative to level shift
    post_time_span = active_ts[-1] - active_ts[jump_idx] if jump_idx < len(active_ts) else 0
    post_drift_total = abs(slope_post) * post_time_span if post_time_span > 0 else 0
    drift_ok = (post_spread < level_shift * 0.6 or level_shift < 0.05) and (post_drift_total < level_shift * 0.4 or level_shift < 0.05)

    both_flat = abs(slope_pre) < max(level_before * 0.05, 0.05) and abs(slope_post) < max(level_after * 0.05, 0.05)

    is_step = significant_jump and drift_ok and both_flat and active_span >= 14

    # Sustained rise: consistent upward trend, still rising at end (not plateau)
    is_rise = lq_avg > fq_avg * 1.20 and lq_avg > fq_avg + 0.02 and not is_step and not is_spike

    # Confirmed change requirements
    min_before_readings = 6
    min_before_span = 10.0
    min_after_readings = 7
    min_after_span = 14.0

    def check_confirmed(onset_idx):
        before_count = onset_idx
        before_span = active_ts[onset_idx] - act_t0 if onset_idx > 0 else 0
        after_count = len(active_vals) - onset_idx
        after_span = act_t1 - active_ts[onset_idx] if onset_idx < len(active_ts) else 0
        return (before_count >= min_before_readings and before_span >= min_before_span
                and after_count >= min_after_readings and after_span >= min_after_span)

    def find_rise_onset():
        base = fq_avg
        threshold = base * 1.3
        for i in range(len(smooth)):
            if smooth[i] > threshold:
                stays_elevated = all(s >= base * 1.1 for s in smooth[i:])
                if stays_elevated:
                    return i
        for i in range(len(smooth)):
            if smooth[i] > base * 1.5:
                return i
        return len(smooth) - 1

    if is_spike:
        onset_idx = 0
        for i in range(len(active_vals)):
            if active_vals[i] > fq_avg * 1.5:
                onset_idx = i
                break
        onset_time = active_ts[onset_idx] if onset_idx < len(active_ts) else None
        if check_confirmed(onset_idx):
            return 'spike_recovery', onset_time
        return 'insufficient_data', None

    if is_step:
        onset_time = active_ts[jump_idx] if jump_idx >= 0 and jump_idx < len(active_ts) else None
        if check_confirmed(jump_idx):
            return 'step_stable', onset_time
        return 'insufficient_data', None

    if is_rise:
        onset_idx = find_rise_onset()
        onset_time = active_ts[onset_idx] if onset_idx < len(active_ts) else None
        if check_confirmed(onset_idx):
            return 'sustained_rise', onset_time
        return 'insufficient_data', None

    return 'no_change', None


def main():
    input_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    output_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')

    os.makedirs(output_dir, exist_ok=True)

    files = sorted(os.listdir(input_dir))
    for fname in files:
        if not fname.endswith('.in'):
            continue
        in_path = os.path.join(input_dir, fname)
        out_name = fname[:-3] + '.out'
        out_path = os.path.join(output_dir, out_name)

        ts, vals = load_input(in_path)
        label, onset = classify(ts, vals)
        write_output(out_path, label, onset)


if __name__ == '__main__':
    main()
