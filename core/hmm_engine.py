"""HMM regime detection engine — a **volatility classifier**.

The engine fits a Gaussian Hidden Markov Model to the engineered feature matrix
and classifies the market into distinct regimes. It answers *"what kind of
volatility environment are we in?"* — it does **not** predict price direction.
The strategy layer consumes the classification (sorted by volatility) to set
portfolio allocation; the human-readable regime *labels* here (BEAR/BULL/etc.,
sorted by mean return) are for interpretability only and do not drive strategy.

Key design guarantees:

* **Automatic model selection.** Candidate state counts (default 3..7) are each
  fit with several random restarts; the model with the lowest BIC wins.
* **No look-ahead bias.** Regime inference uses a manual **forward algorithm**
  (filtered inference, ``P(state_t | obs_1:t)``) — never ``model.predict()``,
  whose Viterbi pass revises past states using future observations.
* **Stability filtering.** A regime change is only *confirmed* after it persists
  ``stability_bars``; during transitions the previous regime is held. A flicker
  rate above threshold forces an "uncertainty" state.
"""

from __future__ import annotations

import logging
import pickle
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

logger = logging.getLogger("regime_trader.hmm")

# Regime label sets, ordered by ascending mean return (index 0 = lowest return).
REGIME_LABELS: dict[int, list[str]] = {
    3: ["BEAR", "NEUTRAL", "BULL"],
    4: ["CRASH", "BEAR", "BULL", "EUPHORIA"],
    5: ["CRASH", "BEAR", "NEUTRAL", "BULL", "EUPHORIA"],
    6: ["CRASH", "STRONG_BEAR", "WEAK_BEAR", "WEAK_BULL", "STRONG_BULL", "EUPHORIA"],
    7: ["CRASH", "STRONG_BEAR", "WEAK_BEAR", "NEUTRAL", "WEAK_BULL", "STRONG_BULL", "EUPHORIA"],
}

UNCERTAINTY_LABEL = "UNCERTAIN"


# --------------------------------------------------------------------------- #
# Metadata dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class RegimeInfo:
    """Static, per-regime metadata derived at fit time.

    ``expected_return`` and ``expected_volatility`` are the state's mean of the
    (standardized) return and realized-vol features respectively, so they are in
    z-score units and comparable across regimes rather than raw percentages.
    """

    regime_id: int
    regime_name: str
    expected_return: float
    expected_volatility: float
    recommended_strategy_type: str
    max_leverage_allowed: float
    max_position_size_pct: float
    min_confidence_to_act: float


@dataclass
class RegimeState:
    """Point-in-time regime classification produced by the stability filter.

    Attributes:
        label: Human-readable label of the confirmed regime.
        state_id: Raw HMM hidden-state id of the confirmed regime.
        probability: Filtered posterior of the confirmed regime this bar.
        state_probabilities: Full filtered distribution, keyed by label.
        timestamp: Bar timestamp.
        is_confirmed: False while a regime change is pending confirmation
            (transition) — strategy should reduce size during transitions.
        consecutive_bars: Bars the confirmed regime has persisted.
    """

    label: str
    state_id: int
    probability: float
    state_probabilities: dict[str, float]
    timestamp: Optional[pd.Timestamp]
    is_confirmed: bool
    consecutive_bars: int


@dataclass
class ModelSelectionReport:
    """Diagnostics from the BIC-based model selection sweep."""

    candidates: list[int]
    bic_scores: dict[int, float]
    log_likelihoods: dict[int, float]
    selected_n: int
    selected_bic: float


class HMMEngine:
    """Gaussian-HMM volatility classifier with filtered (causal) inference."""

    def __init__(self, config: dict) -> None:
        """Initialize from the ``hmm`` config section.

        Args:
            config: Parsed ``hmm`` settings. Recognized keys (with defaults):
                ``n_candidates`` [3,4,5,6,7], ``n_init`` 10,
                ``covariance_type`` 'full', ``min_train_bars`` 504,
                ``stability_bars`` 3, ``flicker_window`` 20,
                ``flicker_threshold`` 4, ``min_confidence`` 0.55,
                ``n_iter`` 100, ``tol`` 1e-3, ``random_state`` 42,
                ``low_vol_leverage`` 1.25.
        """
        self.config = config or {}
        self.n_candidates: list[int] = list(self.config.get("n_candidates", [3, 4, 5, 6, 7]))
        self.n_init: int = int(self.config.get("n_init", 10))
        self.covariance_type: str = str(self.config.get("covariance_type", "full"))
        self.min_train_bars: int = int(self.config.get("min_train_bars", 504))
        self.stability_bars: int = int(self.config.get("stability_bars", 3))
        self.flicker_window: int = int(self.config.get("flicker_window", 20))
        self.flicker_threshold: int = int(self.config.get("flicker_threshold", 4))
        self.min_confidence: float = float(self.config.get("min_confidence", 0.55))
        self.n_iter: int = int(self.config.get("n_iter", 100))
        self.tol: float = float(self.config.get("tol", 1e-3))
        self.random_state: int = int(self.config.get("random_state", 42))
        self.max_leverage: float = float(self.config.get("low_vol_leverage", 1.25))

        # Fitted artifacts (populated by fit()).
        self.model: Optional[GaussianHMM] = None
        self.n_regimes: Optional[int] = None
        self.feature_names: list[str] = []
        self.labels: dict[int, str] = {}
        self.regime_info: dict[int, RegimeInfo] = {}
        self.selection_report: Optional[ModelSelectionReport] = None
        self._return_idx: int = 0
        self._vol_idx: int = 0

        # Precomputed log parameters for the forward pass (set after fit).
        self._log_startprob: Optional[np.ndarray] = None
        self._log_transmat: Optional[np.ndarray] = None

        self._reset_stability_state()

    # ===================================================================== #
    # Training / model selection
    # ===================================================================== #
    def fit(self, features: pd.DataFrame) -> "HMMEngine":
        """Fit and BIC-select an HMM on the feature matrix.

        Runs ``n_init`` random restarts per candidate state count, keeps the
        best log-likelihood per candidate, scores each with BIC, and selects the
        lowest-BIC (simplest sufficient) model. Regimes are then labelled by
        ascending mean return and annotated with :class:`RegimeInfo`.

        Args:
            features: Standardized feature matrix indexed by timestamp. Rows with
                NaNs (indicator warm-up) are dropped before fitting.

        Returns:
            self (fitted).
        """
        X, index = self._prepare(features)
        if X.shape[0] < self.min_train_bars:
            raise ValueError(
                f"Need at least {self.min_train_bars} training bars, got {X.shape[0]}. "
                "HMM regime detection requires ~2 years of daily data."
            )
        if X.shape[0] < 504:
            logger.warning("Training on %d bars (< 504 ≈ 2y); regimes may be unstable.", X.shape[0])

        n_samples, n_features = X.shape
        bic_scores: dict[int, float] = {}
        loglik_scores: dict[int, float] = {}
        best_models: dict[int, GaussianHMM] = {}

        for n in self.n_candidates:
            model, loglik = self._fit_best_of_n_init(X, n)
            if model is None:
                logger.warning("All %d restarts failed for n_components=%d; skipping.", self.n_init, n)
                continue
            n_params = self._count_parameters(n, n_features)
            bic = -2.0 * loglik + n_params * np.log(n_samples)
            bic_scores[n] = bic
            loglik_scores[n] = loglik
            best_models[n] = model
            logger.info(
                "candidate n=%d | loglik=%.2f | params=%d | BIC=%.2f | converged=%s | iters=%d",
                n, loglik, n_params, bic, model.monitor_.converged, model.monitor_.iter,
            )

        if not bic_scores:
            raise RuntimeError("HMM fitting failed for every candidate state count.")

        selected_n = min(bic_scores, key=bic_scores.get)
        self.model = best_models[selected_n]
        self.n_regimes = selected_n
        self.feature_names = list(features.columns) if isinstance(features, pd.DataFrame) else [
            f"f{i}" for i in range(n_features)
        ]
        self.selection_report = ModelSelectionReport(
            candidates=list(self.n_candidates),
            bic_scores=bic_scores,
            log_likelihoods=loglik_scores,
            selected_n=selected_n,
            selected_bic=bic_scores[selected_n],
        )
        logger.info(
            "Selected n_components=%d (BIC=%.2f). All BICs: %s",
            selected_n, bic_scores[selected_n],
            {k: round(v, 1) for k, v in sorted(bic_scores.items())},
        )

        self._locate_feature_indices()
        self._label_and_annotate(X)
        self._cache_log_params()
        self._reset_stability_state()
        return self

    def select_model(self, features: pd.DataFrame) -> GaussianHMM:
        """Fit + select and return only the chosen :class:`GaussianHMM`."""
        return self.fit(features).model  # type: ignore[return-value]

    def _fit_best_of_n_init(self, X: np.ndarray, n: int) -> tuple[Optional[GaussianHMM], float]:
        """Fit ``n_init`` restarts for one candidate; return the best by loglik.

        ``hmmlearn.GaussianHMM`` has no built-in multi-restart, so we loop over
        random seeds and keep the highest-scoring converged model.
        """
        best_model: Optional[GaussianHMM] = None
        best_loglik = -np.inf
        for i in range(self.n_init):
            model = GaussianHMM(
                n_components=n,
                covariance_type=self.covariance_type,
                n_iter=self.n_iter,
                tol=self.tol,
                random_state=self.random_state + i,
                init_params="stmc",
                params="stmc",
            )
            try:
                model.fit(X)
                loglik = model.score(X)
            except Exception as exc:  # noqa: BLE001 - restarts can fail on singular covars
                logger.debug("restart %d for n=%d failed: %s", i, n, exc)
                continue
            if np.isfinite(loglik) and loglik > best_loglik:
                best_loglik = loglik
                best_model = model
        return best_model, best_loglik

    @staticmethod
    def _count_parameters(n_components: int, n_features: int) -> int:
        """Free-parameter count for a full-covariance Gaussian HMM (for BIC).

        startprob: n-1, transmat: n*(n-1), means: n*d,
        full covariances: n * d*(d+1)/2 (symmetric).
        """
        startprob = n_components - 1
        transmat = n_components * (n_components - 1)
        means = n_components * n_features
        covars = n_components * n_features * (n_features + 1) // 2
        return startprob + transmat + means + covars

    # ===================================================================== #
    # Labelling & metadata
    # ===================================================================== #
    def _locate_feature_indices(self) -> None:
        """Find the return and volatility feature columns for sorting/metadata."""
        names_lower = [c.lower() for c in self.feature_names]
        self._return_idx = self._find_first(names_lower, ("ret_1", "ret", "return"))
        self._vol_idx = self._find_first(names_lower, ("rvol_20", "rvol", "vol", "atr"))
        if self._vol_idx == self._return_idx and self.model is not None:
            # Fall back to the highest-variance state dimension as a vol proxy.
            self._vol_idx = int(np.argmax(np.var(self.model.means_, axis=0)))

    @staticmethod
    def _find_first(names_lower: list[str], keys: tuple[str, ...]) -> int:
        for key in keys:
            for i, name in enumerate(names_lower):
                if key in name:
                    return i
        return 0

    def map_states_to_regimes(self, model: Optional[GaussianHMM] = None) -> dict[int, str]:
        """Map raw hidden-state ids to return-sorted labels.

        Args:
            model: Fitted model (defaults to the engine's selected model).

        Returns:
            Mapping ``{state_id: label}``.
        """
        model = model or self.model
        if model is None:
            raise RuntimeError("Model is not fitted.")
        n = model.n_components
        label_set = REGIME_LABELS.get(n)
        if label_set is None:
            label_set = [f"REGIME_{i}" for i in range(n)]
        # Ascending mean return -> assign labels in order.
        order = np.argsort(model.means_[:, self._return_idx])
        return {int(state_id): label_set[rank] for rank, state_id in enumerate(order)}

    def _label_and_annotate(self, X: np.ndarray) -> None:
        """Populate ``self.labels`` and ``self.regime_info`` after fitting."""
        assert self.model is not None
        self.labels = self.map_states_to_regimes(self.model)

        means = self.model.means_
        n = self.model.n_components
        # Volatility ranking drives the (strategy-facing) risk metadata.
        vol_order = list(np.argsort(means[:, self._vol_idx]))  # low -> high vol

        self.regime_info = {}
        for vol_rank, state_id in enumerate(vol_order):
            frac = vol_rank / max(n - 1, 1)  # 0 = calmest, 1 = most turbulent
            self.regime_info[int(state_id)] = RegimeInfo(
                regime_id=int(state_id),
                regime_name=self.labels[int(state_id)],
                expected_return=float(means[state_id, self._return_idx]),
                expected_volatility=float(means[state_id, self._vol_idx]),
                recommended_strategy_type=self._strategy_type(frac),
                max_leverage_allowed=self._lerp(self.max_leverage, 1.0, frac),
                max_position_size_pct=self._lerp(0.15, 0.05, frac),
                min_confidence_to_act=self._lerp(self.min_confidence, 0.70, frac),
            )

    @staticmethod
    def _lerp(lo: float, hi: float, frac: float) -> float:
        """Linear interpolation from ``lo`` (frac=0) to ``hi`` (frac=1)."""
        return round(lo + (hi - lo) * frac, 4)

    @staticmethod
    def _strategy_type(frac: float) -> str:
        """Bucket a volatility fraction into a recommended strategy style."""
        if frac <= 0.25:
            return "trend_following"
        if frac <= 0.50:
            return "balanced"
        if frac <= 0.75:
            return "defensive"
        return "risk_off"

    # ===================================================================== #
    # Filtered inference — FORWARD ALGORITHM ONLY (no look-ahead)
    # ===================================================================== #
    def _emission_logprob(self, X: np.ndarray) -> np.ndarray:
        """Per-state Gaussian emission log-probabilities, shape ``(T, n)``."""
        assert self.model is not None
        n = self.model.n_components
        T = X.shape[0]
        flp = np.empty((T, n))
        covars = self.model.covars_  # (n, d, d) for full covariance
        for k in range(n):
            flp[:, k] = multivariate_normal.logpdf(
                X, mean=self.model.means_[k], cov=covars[k], allow_singular=True
            )
        return flp

    def _cache_log_params(self) -> None:
        assert self.model is not None
        self._log_startprob = np.log(self.model.startprob_ + 1e-300)
        self._log_transmat = np.log(self.model.transmat_ + 1e-300)

    def _forward_filter(self, X: np.ndarray) -> np.ndarray:
        """Normalized forward pass in log space.

        Returns log filtered posteriors ``log P(state_t | obs_1:t)`` of shape
        ``(T, n)``. Each row is normalized (log-sum-exp = 0). Crucially, row ``t``
        depends only on observations ``0..t`` — never the future.
        """
        if self.model is None:
            raise RuntimeError("Model is not fitted.")
        flp = self._emission_logprob(X)
        log_startprob = self._log_startprob
        log_transmat = self._log_transmat
        T, n = flp.shape

        log_alpha = np.empty((T, n))
        work = log_startprob + flp[0]
        log_alpha[0] = work - logsumexp(work)
        for t in range(1, T):
            # temp[j] = log sum_i alpha[t-1, i] * transmat[i, j]
            temp = logsumexp(log_alpha[t - 1][:, None] + log_transmat, axis=0)
            work = temp + flp[t]
            log_alpha[t] = work - logsumexp(work)
        return log_alpha

    def predict_regime_filtered(
        self, features: Union[pd.DataFrame, np.ndarray]
    ) -> np.ndarray:
        """Filtered most-likely state per bar using ONLY past/present data.

        This is the causal alternative to ``model.predict()`` (Viterbi), which
        would revise past states with future data and leak look-ahead bias.

        Args:
            features: Standardized feature matrix up to "now".

        Returns:
            Array of raw hidden-state ids, one per input bar.
        """
        X = self._as_array(features)
        log_alpha = self._forward_filter(X)
        return np.argmax(log_alpha, axis=1)

    def predict_regime_proba(
        self, features: Union[pd.DataFrame, np.ndarray]
    ) -> np.ndarray:
        """Filtered probability distribution ``P(state_t | obs_1:t)`` per bar.

        Returns:
            Array of shape ``(T, n_regimes)`` of filtered posteriors.
        """
        X = self._as_array(features)
        return np.exp(self._forward_filter(X))

    def filtered_step(self, observation: np.ndarray) -> np.ndarray:
        """Advance the live filter by ONE new observation (cached recursion).

        Uses the cached previous alpha so a live/backtest loop is O(n^2) per bar
        instead of re-running the whole sequence. Call :meth:`reset_live_filter`
        to start a fresh sequence.

        Args:
            observation: 1-D feature vector for the current bar.

        Returns:
            Filtered posterior over states for the current bar.
        """
        if self.model is None:
            raise RuntimeError("Model is not fitted.")
        x = np.asarray(observation, dtype=float).reshape(1, -1)
        flp_t = self._emission_logprob(x)[0]
        if self._live_log_alpha is None:
            work = self._log_startprob + flp_t
        else:
            temp = logsumexp(self._live_log_alpha[:, None] + self._log_transmat, axis=0)
            work = temp + flp_t
        log_alpha_t = work - logsumexp(work)
        self._live_log_alpha = log_alpha_t
        return np.exp(log_alpha_t)

    def reset_live_filter(self) -> None:
        """Clear the cached live-filter alpha (start a new sequence)."""
        self._live_log_alpha: Optional[np.ndarray] = None

    # ===================================================================== #
    # Stability filter + high-level classification
    # ===================================================================== #
    def _reset_stability_state(self) -> None:
        """Reset all live stability/flicker trackers."""
        self._confirmed_state: Optional[int] = None
        self._consecutive_bars: int = 0
        self._pending_state: Optional[int] = None
        self._pending_count: int = 0
        self._last_change_confirmed: bool = False
        self._confirmed_history: deque[int] = deque(maxlen=self.flicker_window)
        self.reset_live_filter()

    def observe(
        self,
        raw_state_id: int,
        state_probs: np.ndarray,
        timestamp: Optional[pd.Timestamp] = None,
    ) -> RegimeState:
        """Feed one filtered classification through the stability filter.

        Implements the confirm-after-N-bars logic: a differing regime is only
        adopted once it has persisted ``stability_bars`` consecutive bars; until
        then the previous confirmed regime is held (a "transition"). Regime
        changes are logged at WARNING, confirmations at INFO.

        Args:
            raw_state_id: Filtered most-likely state for this bar.
            state_probs: Filtered posterior distribution for this bar.
            timestamp: Bar timestamp.

        Returns:
            The resolved :class:`RegimeState`.
        """
        raw_state_id = int(raw_state_id)
        self._last_change_confirmed = False

        if self._confirmed_state is None:
            # First observation bootstraps the confirmed regime.
            self._confirmed_state = raw_state_id
            self._consecutive_bars = 1
            self._pending_state, self._pending_count = None, 0
        elif raw_state_id == self._confirmed_state:
            # Reinforces the current regime; clear any pending transition.
            self._consecutive_bars += 1
            self._pending_state, self._pending_count = None, 0
        else:
            # Differs from confirmed -> accumulate toward confirmation.
            if raw_state_id == self._pending_state:
                self._pending_count += 1
            else:
                self._pending_state, self._pending_count = raw_state_id, 1
                logger.warning(
                    "Regime change pending: %s -> %s (need %d bars to confirm)",
                    self.labels.get(self._confirmed_state, "?"),
                    self.labels.get(raw_state_id, "?"),
                    self.stability_bars,
                )
            if self._pending_count >= self.stability_bars:
                old = self._confirmed_state
                self._confirmed_state = raw_state_id
                self._consecutive_bars = self._pending_count
                self._pending_state, self._pending_count = None, 0
                self._last_change_confirmed = True
                logger.info(
                    "Regime change CONFIRMED: %s -> %s",
                    self.labels.get(old, "?"), self.labels.get(raw_state_id, "?"),
                )
            else:
                # Hold previous regime through the (unconfirmed) transition.
                self._consecutive_bars += 1

        self._confirmed_history.append(self._confirmed_state)

        label = self.labels.get(self._confirmed_state, str(self._confirmed_state))
        prob_map = {
            self.labels.get(i, str(i)): float(p) for i, p in enumerate(state_probs)
        }
        is_confirmed = self._pending_count == 0 and not self.is_flickering()
        return RegimeState(
            label=label,
            state_id=int(self._confirmed_state),
            probability=float(state_probs[self._confirmed_state]),
            state_probabilities=prob_map,
            timestamp=timestamp,
            is_confirmed=is_confirmed,
            consecutive_bars=self._consecutive_bars,
        )

    def classify(self, features: pd.DataFrame) -> list[RegimeState]:
        """Classify a full feature sequence through filter + stability logic.

        Resets stability state, runs the forward filter over ``features``, and
        feeds each bar through :meth:`observe`, returning one
        :class:`RegimeState` per (non-NaN) bar.
        """
        X, index = self._prepare(features)
        self._reset_stability_state()
        proba = self.predict_regime_proba(X)
        states = np.argmax(proba, axis=1)
        out: list[RegimeState] = []
        for t in range(len(states)):
            ts = index[t] if index is not None else None
            out.append(self.observe(states[t], proba[t], ts))
        return out

    # -- Public stability accessors ------------------------------------------
    def get_regime_stability(self) -> int:
        """Consecutive bars the current confirmed regime has persisted."""
        return self._consecutive_bars

    def detect_regime_change(self) -> bool:
        """True only if the most recent :meth:`observe` confirmed a change."""
        return self._last_change_confirmed

    def get_regime_flicker_rate(self) -> int:
        """Number of confirmed-regime switches within the flicker window."""
        hist = list(self._confirmed_history)
        return sum(1 for a, b in zip(hist, hist[1:]) if a != b)

    def is_flickering(self) -> bool:
        """True if the flicker rate exceeds ``flicker_threshold``."""
        return self.get_regime_flicker_rate() > self.flicker_threshold

    def get_transition_matrix(self) -> np.ndarray:
        """Learned state transition probability matrix."""
        if self.model is None:
            raise RuntimeError("Model is not fitted.")
        return self.model.transmat_

    def get_regime_info(self, state_id: int) -> RegimeInfo:
        """Return :class:`RegimeInfo` metadata for a state id."""
        return self.regime_info[int(state_id)]

    # ===================================================================== #
    # Persistence
    # ===================================================================== #
    def save_model(self, path: Union[str, Path]) -> None:
        """Pickle the fitted model plus metadata (labels, BIC, feature names)."""
        if self.model is None:
            raise RuntimeError("Nothing to save: model is not fitted.")
        payload = {
            "model": self.model,
            "n_regimes": self.n_regimes,
            "feature_names": self.feature_names,
            "labels": self.labels,
            "regime_info": self.regime_info,
            "selection_report": self.selection_report,
            "return_idx": self._return_idx,
            "vol_idx": self._vol_idx,
            "config": self.config,
        }
        with open(path, "wb") as fh:
            pickle.dump(payload, fh)
        logger.info("Saved HMM model (n=%s) to %s", self.n_regimes, path)

    def load_model(self, path: Union[str, Path]) -> "HMMEngine":
        """Load a pickled model + metadata produced by :meth:`save_model`."""
        with open(path, "rb") as fh:
            payload = pickle.load(fh)
        self.model = payload["model"]
        self.n_regimes = payload["n_regimes"]
        self.feature_names = payload["feature_names"]
        self.labels = payload["labels"]
        self.regime_info = payload["regime_info"]
        self.selection_report = payload["selection_report"]
        self._return_idx = payload["return_idx"]
        self._vol_idx = payload["vol_idx"]
        self._cache_log_params()
        self._reset_stability_state()
        logger.info("Loaded HMM model (n=%s) from %s", self.n_regimes, path)
        return self

    # ===================================================================== #
    # Helpers
    # ===================================================================== #
    @staticmethod
    def _as_array(features: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        if isinstance(features, pd.DataFrame):
            return features.to_numpy(dtype=float)
        return np.asarray(features, dtype=float)

    def _prepare(
        self, features: Union[pd.DataFrame, np.ndarray]
    ) -> tuple[np.ndarray, Optional[pd.Index]]:
        """Coerce input to a clean float array, dropping NaN rows.

        Returns the array and the aligned index (or None for ndarray input).
        """
        if isinstance(features, pd.DataFrame):
            clean = features.dropna()
            return clean.to_numpy(dtype=float), clean.index
        arr = np.asarray(features, dtype=float)
        mask = ~np.isnan(arr).any(axis=1)
        return arr[mask], None
