"""Fit on a synthetic source cohort and route a separate synthetic target cohort."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from calibration_and_review_functions import apply, exam_route, fit, route, routing_metrics


def cohort(group, raw, reference_distance, contact):
    raw = np.asarray(raw, dtype=float)
    distance = np.asarray(reference_distance, dtype=float)
    count = len(raw)
    return {
        "cohort": np.full(count, group, dtype=int),
        "raw": raw,
        "valid": np.isfinite(raw),
        "ref": np.ones(count, dtype=bool),
        "y": np.asarray(contact, dtype=float),
        "rd": distance,
        "distvalid": np.isfinite(distance),
        "pid": np.arange(count) // 2,
        "order": np.arange(count),
    }


def main():
    source = cohort(0, [0.12, 0.29, 1.14, 1.96, 2.74],
                    [0.0, 0.0, 0.94, 1.76, 2.54], [1, 1, 0, 0, 0])
    target = cohort(1, [0.15, 0.33, 1.25, np.nan],
                    [0.0, 0.11, 1.07, 0.53], [1, 0, 0, 0])

    # fit reserves a slot for each cohort. Only slot zero receives observations here.
    parameters = fit(source)
    assert parameters[0]["source_units"] == 5 and parameters[1]["source_units"] == 0
    transferred = apply(target, parameters)
    np.testing.assert_allclose(transferred["threshold"], 0.29)
    np.testing.assert_allclose(transferred["offset"], 0.20)
    np.testing.assert_allclose(transferred["cal"][:3], [0.0, 0.13, 1.05])
    np.testing.assert_array_equal(transferred["pred"][:3], [True, False, False])
    np.testing.assert_array_equal(transferred["mandatory"], [False, False, False, True])

    reviewed = route(transferred, 0)
    np.testing.assert_array_equal(reviewed, [True, True, False, True])
    np.testing.assert_array_equal(exam_route(transferred, 0, "MARGIN"), [True] * 4)
    counts = routing_metrics(transferred, reviewed, np.ones(4, dtype=bool))
    assert counts["mandatory_teeth"] == 1 and counts["review_teeth"] == 3
    print("Synthetic target: 3 of 4 units routed for review, including 1 mandatory review.")


if __name__ == "__main__":
    main()

