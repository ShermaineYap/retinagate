import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from retinagate.metrics import (binary_stats, ece, threshold_for_sensitivity,  # noqa: E402
                                threshold_for_specificity)
from retinagate.model import LinearHead, Platt  # noqa: E402
from retinagate.policy import (NO_REFER, REFER, RETAKE, UNCERTAIN, Thresholds,  # noqa: E402
                               decide, policy_stats)
from retinagate.preprocess import preprocess  # noqa: E402


def test_preprocess_crops_black_border_and_squares():
    img = Image.new("RGB", (600, 400), (0, 0, 0))
    img.paste(Image.new("RGB", (300, 300), (180, 90, 40)), (150, 50))
    out = preprocess(img, size=128)
    arr = np.asarray(out)
    assert out.size == (128, 128)
    assert arr[..., 0].mean() > 150  # border removed, retina fills the frame


def test_preprocess_keeps_very_dark_image():
    out = preprocess(Image.new("RGB", (300, 200), (3, 3, 3)), size=64)
    assert out.size == (64, 64)


def test_threshold_for_sensitivity_meets_target():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1)
    t = threshold_for_sensitivity(y, p, 0.9)
    assert (p[y == 1] >= t).mean() >= 0.9


def test_threshold_for_specificity_meets_target():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1)
    t = threshold_for_specificity(y, p, 0.95)
    assert (p[y == 0] < t).mean() >= 0.95


def test_binary_stats_counts():
    y = np.array([1, 1, 0, 0, 1])
    pred = np.array([1, 0, 0, 1, 1])
    s = binary_stats(y, pred)
    assert (s["tp"], s["fn"], s["tn"], s["fp"]) == (2, 1, 1, 1)
    assert abs(s["missed_per_1000"] - 200) < 1e-9


def test_decide_priority_and_bands():
    th = Thresholds(gate=0.5, t_lo=0.2, t_hi=0.7, t_bin=0.4)
    pu = np.array([0.9, 0.1, 0.1, 0.1])
    pr = np.array([0.9, 0.1, 0.5, 0.8])
    assert decide(pu, pr, th).tolist() == [RETAKE, NO_REFER, UNCERTAIN, REFER]


def test_policy_counts_misses_only_auto_cleared_positives():
    y = np.array([1, 1, 0, 0])
    d = np.array([NO_REFER, UNCERTAIN, REFER, NO_REFER], dtype=object)
    s = policy_stats(y, d)
    assert s["missed_per_1000"] == 250
    assert s["unnecessary_referrals_per_1000"] == 250


def test_token_scores_decompose_logit_exactly():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 8))
    y = (X[:, 0] > 0).astype(int)
    h = LinearHead.fit(X, y, C=1.0)
    tokens = rng.normal(size=(49, 8))
    logit = h.logit(tokens.mean(0, keepdims=True))[0]
    assert abs(h.token_scores(tokens).mean() + h.intercept - logit) < 1e-9


def test_platt_is_monotone():
    z = np.linspace(-3, 3, 200)
    y = (z + np.random.default_rng(0).normal(size=200) > 0).astype(int)
    p = Platt.fit(z, y)(z)
    assert np.all(np.diff(p) >= 0)


def test_ece_zero_for_perfect_calibration():
    p = np.repeat([0.1, 0.9], 1000)
    y = np.concatenate([np.r_[np.ones(100), np.zeros(900)], np.r_[np.ones(900), np.zeros(100)]])
    assert ece(y, p) < 1e-9


def test_standardize_matches_dataset_pipeline():
    """Inference must see exactly what training saw: preprocess -> JPEG q93 -> decode."""
    import io
    from retinagate.preprocess import standardize
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (300, 400, 3), dtype=np.uint8))
    buf = io.BytesIO()
    preprocess(img).save(buf, format="JPEG", quality=93)
    buf.seek(0)
    expected = np.asarray(Image.open(buf).convert("RGB"))
    assert np.array_equal(np.asarray(standardize(img)), expected)


def test_v2_training_pool_never_includes_eyepacs():
    src = (Path(__file__).resolve().parents[1] / "scripts" / "train_v2.py").read_text()
    assert 'df.dataset.isin(["ddr", "aptos", "idrid"])' in src
