"""Check the voxel-centre surface distance on two synthetic, axis-aligned blocks."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from ROI_LOCATOR_CODE import ScanContext


def main():
    labels = json.loads((ROOT / "configs/model_configuration.json").read_bytes())["labels"]
    policy = json.loads((ROOT / "configs/roi_policy.json").read_bytes())
    prediction = np.zeros((48, 48, 48), dtype=np.uint8)
    tooth = labels["Lower Left Third Molar (Wisdom Tooth)"]
    canal = labels["Left Inferior Alveolar Canal"]
    prediction[12:17, 18:23, 18:23] = tooth
    prediction[23:28, 18:23, 18:23] = canal
    spacing = 0.3
    affine = np.diag([spacing, spacing, spacing, 1.0])
    affine[:3, 3] = [4.0, -3.0, 7.0]

    # Supply the target and bounds directly so no jaw or anchor simulation is needed.
    context = ScanContext(prediction, affine, labels, policy)
    target, = context.get(tooth)
    row = {"roi_bounds": [[0, 0, 0], list(prediction.shape)]}
    context.measure(row, target)

    # Facing voxel centres are at indices 16 and 23 along the first axis.
    expected_mm = (23 - 16) * spacing
    assert row["measurement_available"] and not row["mandatory_review_required"]
    np.testing.assert_allclose(row["raw_distance_mm"], expected_mm, rtol=0, atol=1e-10)
    print(f"Surface distance: {row['raw_distance_mm']:.3f} mm (expected {expected_mm:.3f} mm)")


if __name__ == "__main__":
    main()

