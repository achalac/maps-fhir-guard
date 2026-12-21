"""Layer 5: severity-weighted risk controller.

score():             layer signals -> one risk score per record (logistic regression)
choose_threshold():  Learn-then-Test. Finds the largest threshold t such that
                     P( E[loss | score <= t] <= target ) >= 1 - delta
on exchangeable calibration records. Loss is the severity weight, in [0, 1].
"""
import math

import numpy as np
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression

BLOCKED = 2.0      # records that fail Layer 1 can never be accepted


def features(signals, use=("l2", "l3", "l4")):
    """One column per signal, higher = riskier. 'doubt' and 'judge' are the prior-art signals."""
    read = {"l2": lambda s: min(len(s["l2"]), 3), "l3": lambda s: min(len(s["l3"]), 3), "l4": lambda s: s["l4"],
            "doubt": lambda s: s["doubt"], "judge": lambda s: s["judge"]}
    return np.array([[read[k](s) for k in use] for s in signals], float).reshape(len(signals), len(use))


class RiskScore:
    """Probability of a moderate or severe error. Severe errors get more weight in training."""

    def __init__(self, use=("l2", "l3", "l4")):
        self.use, self.model = use, None

    def fit(self, signals, losses):
        ok = [i for i, s in enumerate(signals) if not s["blocked"]]
        x, loss = features([signals[i] for i in ok], self.use), np.asarray(losses)[ok]
        y = loss > 0.05
        if len(set(y)) == 2:
            self.model = LogisticRegression().fit(x, y, sample_weight=np.where(y, 1 + loss, 1.0))
        return self

    def score(self, signals):
        x = features(signals, self.use)
        p = self.model.predict_proba(x)[:, 1] if self.model else 1 - np.exp(-x.sum(axis=1))
        return np.where([s["blocked"] for s in signals], BLOCKED, p)


def hb_pvalue(mean_loss, n, target):
    """Hoeffding-Bentkus p-value for H0: true mean loss > target (loss in [0, 1])."""
    if n == 0 or mean_loss >= target:
        return 1.0
    kl = (mean_loss * math.log(mean_loss / target) if mean_loss > 0 else 0.0) \
        + (1 - mean_loss) * math.log((1 - mean_loss) / (1 - target))
    return min(1.0, math.exp(-n * kl), math.e * binom.cdf(math.ceil(n * mean_loss), n, target))


def min_records(target, delta):
    """Fewest error-free accepted records that can certify the target."""
    return math.ceil(math.log(delta) / math.log(1 - target))


def choose_threshold(train_scores, cal_scores, cal_losses, target, delta):
    """Test thresholds from strict to loose and stop at the first failure.

    The grid comes from the training split, so it does not depend on calibration losses
    and fixed-sequence testing needs no multiplicity correction. Returns None if the
    target cannot be certified, in which case every record goes to review.
    """
    train_scores = np.sort(train_scores[train_scores < BLOCKED])
    # Start where about half of the records are accepted. A start with very few records can fail on one
    # unlucky error, which ends the sequence early and treats weaker signals unfairly.
    needed = max(min_records(target, delta), len(cal_scores) / 2)
    best = None
    for q in np.unique(train_scores):
        if (train_scores <= q).sum() / max(len(train_scores), 1) * len(cal_scores) < needed:
            continue                                  # too few accepted records to ever pass
        accepted = cal_scores <= q
        if hb_pvalue(cal_losses[accepted].mean() if accepted.any() else 1.0, accepted.sum(), target) > delta:
            break
        best = float(q)
    return best


def evaluate(scores, losses, severe, threshold):
    """Observed loss in accepted records and the share sent to review."""
    accepted = scores <= threshold if threshold is not None else np.zeros(len(scores), bool)
    n = int(accepted.sum())
    return {"threshold": threshold, "n": len(scores), "accepted": n, "review_share": 1 - n / len(scores),
            "accepted_loss": float(losses[accepted].mean()) if n else 0.0,
            "accepted_severe_rate": float(severe[accepted].mean()) if n else 0.0}
