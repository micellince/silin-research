"""Independent NumPy checks for the synthetic 92-turn forecast experiment."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "results"
SEEDS = (19, 71, 233, 509, 997)
METHODS = ("known", "last", "mean", "predict")
PHASES = ("incoming_fact", "incoming_habit", "exact", "near", "casual")
TARGET = np.flatnonzero(np.isin(np.arange(60) % 6, [1, 2, 3, 4]))
PARTNER = np.arange(40) ^ 1


def unpack(bits):
    """The two planes mark negative and positive coordinates, respectively."""
    assert bits.dtype == np.uint8 and bits.shape[0] == 2
    assert not np.any(bits[0] & bits[1])
    minus, plus = np.unpackbits(bits, axis=-1).astype(np.int8)
    return plus - minus


def load_evidence():
    with np.load(DATA / "forecast/evidence.npz", allow_pickle=False) as z:
        a, b, swapped, unknown = map(unpack, (z["state"], z["content"], z["swap"], z["unknown"]))
        phase = z["phase"]
    assert a.shape == (60, 212, 5, 1024) and b.shape == (60, 212, 5, 256)
    assert swapped.shape == (60, 120, 1024) and unknown.shape == (60, 40, 4, 1024)
    return a, b, swapped, unknown, phase


def histories():
    """Recover the synthetic Q/R IDs from the seed schedule, independently of the archives."""
    stories, truths = [], []
    for seed in SEEDS:
        q = np.arange(60)
        flag = np.random.default_rng(34000 + seed).permutation(np.arange(20) // 5)
        adjacent = np.repeat(flag, 2)
        q[TARGET] = TARGET[np.arange(40) ^ (adjacent >> 1)]
        truth = np.tile(np.arange(60), (2, 1))
        for f in range(2):
            truth[f, TARGET] = TARGET[np.arange(40) ^ (adjacent & 1) ^ f]
        for fold in range(3):
            truths.append(truth)
            g = np.random.default_rng(35178)
            train = np.arange(3) != fold
            topics = g.permutation(24).reshape(3, 8)[train].ravel()
            versions = np.tile(g.permutation(12).reshape(3, 4)[train].ravel(), 2)
            g = np.random.default_rng(35912 + seed + 1009 * fold)
            g.shuffle(versions)
            g.permutation(16)  # Balanced controls consume one shuffle before the order.
            order = g.permutation(32)
            habit = np.random.default_rng(352907 + seed + fold).permutation(np.arange(92) >= 60)
            for h in range(2):
                for f in range(2):
                    pairs = np.empty((92, 2), dtype=np.int64)
                    pairs[~habit, 0] = q
                    pairs[~habit, 1] = 220 + truth[f, q]
                    pairs[habit, 0] = 280 + 2 * topics[order // 2] + order % 2
                    pairs[habit, 1] = 328 + 2 * versions[order // 2] + ((order % 2) ^ h)
                    stories.append(pairs)
    return np.stack(stories), np.stack(truths).reshape(5, 3, 2, 60)


def check_history(a, b, phase):
    story, truth = histories()
    expected = np.column_stack([story[:, :, 0] >= 280,
                                np.tile(np.repeat([2, 3, 4], 40), (60, 1))])
    np.testing.assert_array_equal(phase, expected)
    with np.load(DATA / "joint/evidence.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(truth, z["truth"])
        # joint order is seed, fold, mode, habit, facts, sign, question, byte.
        bits = np.moveaxis(z["B"][:, :, 4, :, :, :, :40, :], 4, 0)
        joint = unpack(bits).reshape(60, 40, 256)
        np.testing.assert_array_equal(b[:, 172:, 3], joint)
    # All events with the same observed reply must have the same content code per seed.
    answer_ids = np.empty((60, 212), dtype=int)
    answer_ids[:, :92] = story[:, :, 1]
    for i in range(60):
        answer_ids[i, 92:] = 220 + np.tile(truth[i // 12, (i // 4) % 3, i % 2, TARGET], 3)
    for s in range(5):
        k = slice(12*s, 12*s + 12)
        ids, first, labels = np.unique(answer_ids[k].ravel(), return_index=True, return_inverse=True)
        values = b[k, :, 4].reshape(-1, 256)
        assert len(ids) == len(np.unique(values[first], axis=0)) == 84
        np.testing.assert_array_equal(values, values[first][labels.reshape(-1)])
    assert not b[:, :, 0].any() and not b[:, 0, :4].any()
    assert np.all(a[:, 0, :4] == a[:, 0, :1])
    # No observation at turn t may be used by last or mean at t.
    times = np.minimum(np.arange(212), 92)
    past = b[:, :92, 4]
    np.testing.assert_array_equal(b[:, 1:, 1], past[:, times[1:] - 1])
    prefix = np.pad(past.cumsum(axis=1, dtype=np.int32), ((0, 0), (1, 0), (0, 0)))
    sums = prefix[:, times]
    scaled = 16 * sums / np.maximum(np.linalg.norm(sums, axis=-1, keepdims=True), 1e-12)
    np.testing.assert_array_equal(b[:, :, 2], np.sign(scaled) * (abs(scaled) > .42))
    # Paired worlds must share the forecasts at the first divergent reply, inclusive.
    pairs = 0
    for i in range(60):
        for bit in (1, 2):
            j = i ^ bit
            if j < i:
                continue
            np.testing.assert_array_equal(story[i, :, 0], story[j, :, 0])
            t = np.flatnonzero(story[i, :, 1] != story[j, :, 1])[0]
            assert np.any(b[i, t, 4] != b[j, t, 4])
            for x in (a, b):
                np.testing.assert_array_equal(x[i, :t+1, :4], x[j, :t+1, :4])
            pairs += 1
    return dict(joint_casual_B_equal_symbols=joint.size, first_divergence_pairs=pairs,
                known_last_mean_B_checked=3*b[:, :, 0].size)


def distance(x, y):
    # Signed count is important when two distances are subtracted.
    return np.count_nonzero(x != y, axis=-1).astype(np.int64)


def compare(saved, computed, name="scores"):
    if isinstance(saved, dict):
        assert set(saved) == set(computed), name
        return sum(compare(saved[k], computed[k], name + "." + k) for k in saved)
    if isinstance(saved, list):
        assert len(saved) == len(computed), name
        return sum(compare(x, y, name) for x, y in zip(saved, computed))
    if isinstance(saved, (int, str)):
        assert saved == computed, name
    else:
        np.testing.assert_allclose(saved, computed, rtol=0, atol=1e-12, err_msg=name)
    return 1


def by_decay(hits, baseline):
    """Stratify without access to replies when assigning cells to decay strata."""
    masks = []
    for seed in SEEDS:
        rng = np.random.default_rng(35507 + seed)
        rng.permutation(1024)  # Threshold shuffle precedes the decay shuffle.
        masks.append(rng.permutation(1024) % 4)
    groups = np.array(masks)
    output = {}
    for level, label in enumerate(("0.20", "0.50", "0.80", "0.94")):
        keep = (groups == level)[:, None, :]
        assert np.all(keep.sum(-1) == 256)
        pred = int((hits.reshape(5, -1, 1024) & keep).sum())
        base = int((baseline.reshape(5, -1, 1024) & keep).sum())
        cells = hits.size // 4
        output[label] = dict(cells=cells, known_hits=base, predict_hits=pred,
                             known_accuracy=base/cells, predicted_accuracy=pred/cells,
                             gain=(pred-base)/cells)
    assert sum(x["known_hits"] for x in output.values()) == baseline.sum()
    assert sum(x["predict_hits"] for x in output.values()) == hits.sum()
    return output


def recount(x, y, alt):
    true = x[:, 4]
    cells = true.size
    baseline = x[:, 0] == true
    base_hits = int(baseline.sum())
    risk = cells - base_hits
    result = dict(probes=len(x), cells=cells, changed_by_answer=risk)
    for j, method in enumerate(METHODS):
        hit = x[:, j] == true
        # Contingency table, rows known miss/hit, columns method miss/hit.
        table = np.bincount((2*baseline + hit).ravel(), minlength=4).reshape(2, 2)
        errors = int(table[:, 0].sum())
        assert int(table[0].sum()) == risk and int(table[1].sum()) == base_hits
        v, w = y[:, j].astype(float), y[:, 4].astype(float)
        product = np.einsum("ij,ij->i", v, w)
        denom = np.sqrt(np.count_nonzero(v, axis=1) * np.count_nonzero(w, axis=1))
        cosine = np.divide(product, denom, out=np.zeros_like(product), where=denom > 0)
        row = dict(errors=errors, error_rate=errors/cells, gain=(risk-errors)/cells,
                   recovered=int(table[0, 1]), recovery=int(table[0, 1])/risk,
                   damaged=int(table[1, 0]), damage=int(table[1, 0])/base_hits,
                   content_cos=float(cosine.mean()))
        if alt is not None:
            other = distance(x[:, j], alt)
            gap = other - distance(x[:, j], true)
            row.update(swap_error=int(other.sum())/cells, closer=int((gap > 0).sum()),
                       same_distance=int((gap == 0).sum()))
        result[method] = row
    hits = x[:, 3] == true
    effect = hits.astype(np.int8) - baseline
    result["per_seed_gain"] = effect.reshape(5, -1).mean(axis=1).tolist()
    extra = dict(known_accuracy=base_hits/cells, predicted_accuracy=float(hits.mean()),
                 retained_fraction_of_hits=int((hits & baseline).sum())/int(hits.sum()),
                 gain_over_known=float(effect.mean()),
                 gain_over_mean=float(hits.mean() - (x[:, 2] == true).mean()),
                 exact_snapshots=int(hits.all(-1).sum()), by_decay=by_decay(hits, baseline))
    return result, extra


def assignment(x, axis):
    """Only forecast symbols and the pairing design enter these distances."""
    # 5 seeds x 3 folds x 2 habits x 2 fact assignments x 20 pairs x 2 questions.
    grouped = x.reshape(5, 3, 2, 2, 20, 2, -1)
    left, right = np.moveaxis(grouped, axis, 0)
    same = distance(left, right).sum(-1)
    cross = distance(left, right[..., ::-1, :]).sum(-1)
    assert same.size == 600
    return dict(cross=int((cross < same).sum()), tie=int((cross == same).sum()),
                direct=int((cross > same).sum()), mean_direct=float(same.mean()/(2*x.shape[-1])),
                mean_cross=float(cross.mean()/(2*x.shape[-1])))


def pairing(x, y, alt, records, name):
    out = {}
    true = x[:, 4]
    assert np.all(distance(true, alt) > 0)
    for j, method in enumerate(METHODS):
        gap = (distance(x[:, j], alt) - distance(x[:, j], true)).reshape(30, 2, 40)
        both = (gap > 0).all(1)
        row = dict(both=int(both.sum()), neither=int((gap < 0).all(1).sum()),
                   fixed=int((gap.prod(1) < 0).sum()), any_tie=int((gap == 0).any(1).sum()))
        assert sum(row.values()) == 1200
        row["all_four"] = int(both.reshape(30, 20, 2).all(-1).sum())
        out[method] = row
        if method == "predict":
            counts = (gap > 0).sum((0, 1))
            paired = both.sum(0)
    delta = (distance(x[:, 0], true) - distance(x[:, 3], true)).reshape(60, 40)
    gains = delta.mean(0)/1024
    out["per_question"] = dict(
        gains_min_median_max=np.percentile(gains, [0, 50, 100]).tolist(),
        positive_gain=int((gains > 0).sum()), all_60_closer=int((counts == 60).sum()),
        closer_min_median_max=np.percentile(counts, [0, 50, 100]).tolist())
    for k, item in enumerate(records):
        item[name+"_net_cells"] = int(delta[:, k].sum())
        item[name+"_closer"] = int(counts[k])
        item[name+"_both"] = int(paired[k])
    out["forecast_only"] = {
        label: dict(switch_facts=assignment(v, 3), switch_habits=assignment(v, 2))
        for label, v in (("known_A", x[:, 0]), ("predict_A", x[:, 3]), ("predict_B", y[:, 3]))}
    return out


def run():
    checked = []
    for line in (ROOT / "forecast-plan.sha256").read_text().splitlines():
        sha, name = line.split("  ", 1)
        assert Path(name).name == name
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha
        checked.append(name)
    a, b, swapped, unknown, phase = load_evidence()
    report = {"verified_plan_files": checked, "history": check_history(a, b, phase)}
    records = [dict(item=i+1, source_question=int(q+1)) for i, q in enumerate(TARGET)]
    rebuilt = {}
    for j, name in enumerate(PHASES):
        take = phase == j
        assert np.all(take.sum(1) == (60, 32, 40, 40, 40)[j])
        x, y = a[take], b[take]
        alt = None if j < 2 else swapped[:, 40*(j-2):40*(j-1)].reshape(-1, 1024)
        rebuilt[name], report[name] = recount(x, y, alt)
        if alt is not None:
            report[name].update(pairing(x, y, alt, records, name))
    for j, name in enumerate(("near_unknown", "far_unknown")):
        x = unknown[:, 20*j:20*(j+1)]
        rebuilt[name] = dict(probes=1200, changed_from_known={
            method: int(distance(x[:, :, 0], x[:, :, k]).sum())/(1200*1024)
            for k, method in enumerate(METHODS)})
    report["verified_score_values"] = compare(
        json.loads((DATA / "forecast/scores.json").read_text()), rebuilt)
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return json.dumps(report, indent=2, allow_nan=False) + "\n", table.getvalue()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--topics", action="store_true")
    args = parser.parse_args()
    summary, topics = run()
    if args.check:
        compare(json.loads((HERE / "result.json").read_text()), json.loads(summary), "audit")
        assert topics == (HERE / "topics.csv").read_text()
        print("PASS forecast, joint B, histories, paired comparisons and 40 question summaries")
    else:
        print(topics if args.topics else summary, end="")
