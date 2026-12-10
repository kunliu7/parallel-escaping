"""Summarize hard-postselected variants from receiver samples paired to Clifft source cohorts."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t


def summarize(files):
    records = [json.loads(Path(path).read_text()) for path in files]
    samples = []
    for record in records:
        herald = record["herald"] ** 12
        weight = herald * record["zero_visible"] / record["draws"]
        accept = weight * record["accept"]
        clean = (record["herald"] * record["zero_sector"]) ** 12
        error = record["reference"]
        samples.append([herald, accept, clean, clean * error, accept * error,
                        *np.multiply(weight, record["lane_excess"])])
    samples = np.asarray(samples)

    def estimate(matrix):
        herald, accept, clean, clean_mass, matched_mass, *extras = matrix.mean(axis=0)
        delta = 1e6 * ((matched_mass + np.asarray(extras)) / accept - clean_mass / clean)
        return np.r_[accept, accept / herald, 1e6 * clean_mass / clean, delta.mean(), delta]

    n = len(samples)
    estimate_full = estimate(samples)
    leave_one_out = np.array([estimate(np.delete(samples, i, axis=0)) for i in range(n)])
    se = np.sqrt((n - 1) / n * np.sum((leave_one_out - leave_one_out.mean(axis=0)) ** 2, axis=0))
    ci = np.column_stack((estimate_full - t.ppf(.975, n-1) * se,
                          estimate_full + t.ppf(.975, n-1) * se))
    upper = estimate_full[4:] + t.ppf(1 - .05 / 12, n-1) * se[4:]
    return dict(cohorts=n, receiver_proposals=sum(r["draws"] for r in records),
                batch_acceptance=estimate_full[0], given_herald=estimate_full[1],
                clean_ppm=estimate_full[2], mean_delta_ppm=estimate_full[3], mean_delta_95=ci[3].tolist(),
                slot_deltas=estimate_full[4:].tolist(), slot_upper_95_simultaneous=upper.tolist(),
                worst_point_ppm=max(estimate_full[4:]), worst_upper_ppm=max(upper))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()
    print(json.dumps(summarize(args.files), indent=2))
