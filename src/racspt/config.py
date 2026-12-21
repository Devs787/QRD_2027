"""Typed configuration loaded from ``configs/*.yaml``.

Spec rule 4: *no hidden magic numbers* — every setting, including ``seed``, comes from
a YAML file. This module turns that YAML into frozen dataclasses.

Why dataclasses and not the raw dict PyYAML hands back?

* A dict says ``cfg["trade"]["z_entry"]`` — a typo (``z_enrty``) raises ``KeyError`` only
  on the line that reads it, possibly hours into a backtest. A dataclass validates the
  whole file the moment it is loaded, so a typo in ``india.yaml`` fails in the first
  second of the run.
* ``frozen=True`` makes each config object immutable (hashable, and it raises on
  assignment). The spec says every parameter is *frozen inside a walk-forward window*;
  making that a language-level guarantee means no function can quietly mutate
  ``cfg.trade.z_entry`` halfway through and leave an unexplainable results file.
* Attribute access (``cfg.trade.z_entry``) is also what editors autocomplete, which
  matters when the project ends up with ~40 parameters.

The one place a plain ``dict`` is still the right structure is
``RegimeCfg.risk_multiplier``: its keys are *data* (regime names that the state-naming
step produces at runtime), not a fixed set of fields known when the code is written.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple, Type, TypeVar

import yaml


# ----------------------------------------------------------------------------------
# Section groups. One dataclass per top-level YAML key (Section 9 of the spec).
# ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class DataCfg:
    """Where the price history comes from and where it is cached."""

    start: str                 # ISO date, inclusive
    end: str                   # ISO date, inclusive
    index: str                 # Yahoo symbol of the market index, e.g. "^NSEI"
    cache: str                 # CSV path for the stock panel
    tickers: Tuple[str, ...] = ()   # tuple, not list: frozen config must be immutable
    index_cache: str = ""      # defaults to <cache stem>_index.csv in __post_init__
    max_missing_frac: float = 0.02  # drop a ticker missing > 2% of days in a window
    ffill_limit: int = 3       # forward-fill gaps of at most 3 days, never back-fill

    def __post_init__(self) -> None:
        if not self.index_cache:
            p = Path(self.cache)
            # object.__setattr__ is the standard escape hatch for computing a derived
            # field on a frozen dataclass; normal assignment would raise.
            object.__setattr__(self, "index_cache", str(p.with_name(p.stem + "_index.csv")))


@dataclass(frozen=True)
class WindowsCfg:
    """Walk-forward geometry (spec 5.1)."""

    formation_days: int = 504
    trading_days: int = 126
    step_days: int = 126
    holdout_windows: int = 2


@dataclass(frozen=True)
class PairsCfg:
    """Pair-selection filters (spec 5.2)."""

    K: int = 10
    min_corr: float = 0.5
    pvalue_max: float = 0.05
    use_bh: bool = False
    half_life_range: Tuple[float, float] = (2.0, 60.0)
    beta_cv_max: float = 0.30
    beta_blocks: int = 4


@dataclass(frozen=True)
class FeaturesCfg:
    """Spread/z-score/target settings (spec 5.3)."""

    z_window: int = 20
    horizon: int = 5


@dataclass(frozen=True)
class ModelCfg:
    """Forecaster hyper-parameters (spec 5.4).

    ``type`` is "rf" (spec default), "ridge" (the RQ4 alternative) or "ols_z" (a
    two-parameter mean-reversion forecaster; see forecast.OlsZ for why).

    ``shrink`` rescales the forecast by a factor estimated on the **calibration block**
    -- formation data the model has not been fitted on. A forecast with correlation rho
    to the target but a standard deviation larger than ``rho * sd(y)`` has negative R2
    purely from excess variance; the rescale fixes that without needing any trading-window
    data. It costs one scalar estimated from 126 points, which is a small in-sample
    optimism that the paper must state.
    """

    type: str = "rf"
    shrink: bool = False
    n_estimators: int = 250
    max_depth: int = 6
    min_samples_leaf: int = 5
    max_features: float = 0.8
    alpha: float = 1.0          # Ridge only (RQ4 robustness)


@dataclass(frozen=True)
class ConformalCfg:
    """Conformal calibration settings (spec 5.5).

    Two distinct levels, separated on 2026-12-02 after measurement:

    * ``alpha`` = 0.10 is the **calibration** level. RQ1 and RQ3 ask whether the 90%
      intervals are calibrated, and that question is unchanged.
    * ``alpha_gate`` is the **decision** level used by the trading rule. At 0.10 the gate
      requires the forecast to exceed the model's own 90% uncertainty band: the half-width
      q is ~0.070 in log-spread units against a cost buffer of ~0.004 and a largest-ever
      forecast of ~0.052, so the gate accepted 0% of India's signals and 1.1% of the US's.
      The decision-relevant confidence level is an economic choice, not a statistical
      convention -- Lekeufack et al.'s conformal decision theory calibrates its threshold
      to a loss target for the same reason -- so it is a separate, swept parameter.
    """

    alpha: float = 0.10
    alpha_gate: float = 0.50
    cal_window: int = 126
    gamma: float = 0.01
    alpha_min: float = 0.02
    alpha_max: float = 0.40
    n_min_regime: int = 30
    #: Nonconformity score. "abs" = |y - y_hat| (spec 5.5; the frozen default).
    #: "vol_norm" = |y - y_hat| / sigma_t with sigma_t the trailing spread volatility at
    #: the forecast origin, and intervals y_hat +- q * sigma_t (normalised / locally
    #: weighted conformal). Added 2026-12-06 for the exploratory 30-year branch only
    #: (docs/research_30y/PREREG_phases10-16.md); no frozen config sets it.
    score: str = "abs"


@dataclass(frozen=True)
class RegimeCfg:
    """HMM regime detection (spec 5.6)."""

    n_states: int = 3
    vol_window: int = 20
    n_iter: int = 200
    #: Dirichlet concentration added to the DIAGONAL of the transition-matrix prior.
    #: Spec 5.6 leaves the prior unspecified, which means hmmlearn's uniform default, and
    #: that produces labels switching on 43-46% of trading days (self-transition
    #: 0.47-0.65) because the daily log return in the observation vector is near-i.i.d.
    #: and the HMM spends a dimension classifying each day's sign. A sticky prior gives
    #: self-transition 0.98 and regimes lasting ~35 days. The prior is fitted on the
    #: formation window only, so it introduces no look-ahead. 0.0 reproduces the spec.
    sticky_prior: float = 100.0
    risk_multiplier: Dict[str, float] = field(
        default_factory=lambda: {"bull": 1.0, "sideways": 1.0, "bear": 0.5}
    )


@dataclass(frozen=True)
class TradeCfg:
    """Entry/exit thresholds and costs (spec 5.9, 6.2)."""

    z_entry: float = 2.0
    z_exit: float = 0.5
    z_stop: float = 4.0
    max_hold: int = 5
    c_leg: float = 0.0010
    c_slip: float = 0.0002


@dataclass(frozen=True)
class ExecutionCfg:
    """Explicit execution-cost model (Step 5, research/30y branch). OFF by default.

    When ``enabled`` is False (every frozen config), the backtest runs the frozen code path
    with ``trade.c_leg`` exactly as before. When True, ``trade.c_leg`` and
    ``trade.c_slip`` are IGNORED by the backtest and replaced by the components below,
    so nothing is counted twice:

    * per LEG, per SIDE (entry or exit), as a fraction of that leg's notional:
      ``commission_bp + half_spread_bp + slippage_bp`` (basis points);
    * with hedge weights ``|w_a| + |w_b| = 1``, one side of a pair trade of weight w
      costs ``w * (commission + half_spread + slippage) * 1e-4`` and a round trip twice
      that;
    * borrow: ``borrow_fee_annual / days_per_year`` per trading day held, on the short
      leg's notional only;
    * ``delay_days``: a decision at close t is executed at close t + delay_days, and the
      price paid is that later close.
    """

    enabled: bool = False
    delay_days: int = 1
    commission_bp: float = 0.5
    half_spread_bp: float = 2.0
    slippage_bp: float = 1.0
    borrow_fee_annual: float = 0.005
    days_per_year: int = 252


@dataclass(frozen=True)
class PlaceboCfg:
    """Random-abstention placebo (spec Section 7)."""

    n_seeds: int = 200


@dataclass(frozen=True)
class Config:
    """The whole config file.

    ``strategies`` is a tuple because it is an *ordered* collection that must not change
    during a run — the ablation ladder A0 → A5 is reported in this order. A set would
    lose the order; a list would be mutable.
    """

    name: str
    seed: int
    data: DataCfg
    holdout: bool = True
    windows: WindowsCfg = field(default_factory=WindowsCfg)
    pairs: PairsCfg = field(default_factory=PairsCfg)
    features: FeaturesCfg = field(default_factory=FeaturesCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    conformal: ConformalCfg = field(default_factory=ConformalCfg)
    regime: RegimeCfg = field(default_factory=RegimeCfg)
    trade: TradeCfg = field(default_factory=TradeCfg)
    strategies: Tuple[str, ...] = ()
    placebo: PlaceboCfg = field(default_factory=PlaceboCfg)
    execution: ExecutionCfg = field(default_factory=ExecutionCfg)
    source_path: str = ""      # filled by load_config, copied into results/ for audit


# ----------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------

T = TypeVar("T")

_TUPLE_FIELDS = {"tickers", "strategies", "half_life_range"}


def _build(cls: Type[T], raw: Mapping[str, Any], where: str) -> T:
    """Instantiate dataclass ``cls`` from mapping ``raw``, rejecting unknown keys.

    ``dataclasses.fields`` is reflection: it reports the declared fields at runtime, so
    this one function validates every section instead of nine hand-written validators.
    ``where`` is only for the error message ("trade.z_enrty" beats "unexpected key").
    """
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(
            f"{where}: unknown key(s) {sorted(unknown)}; allowed: {sorted(known)}"
        )
    kwargs: Dict[str, Any] = {}
    for key, value in raw.items():
        # YAML gives lists; frozen dataclasses need immutable values for the fields the
        # spec treats as fixed sequences.
        kwargs[key] = tuple(value) if key in _TUPLE_FIELDS and isinstance(value, list) else value
    return cls(**kwargs)  # type: ignore[arg-type]


_SECTIONS: Dict[str, type] = {
    "data": DataCfg,
    "windows": WindowsCfg,
    "pairs": PairsCfg,
    "features": FeaturesCfg,
    "model": ModelCfg,
    "conformal": ConformalCfg,
    "regime": RegimeCfg,
    "trade": TradeCfg,
    "placebo": PlaceboCfg,
    "execution": ExecutionCfg,
}


def load_config(path: str | Path) -> Config:
    """Read a YAML config file and return a validated, immutable :class:`Config`.

    ``yaml.safe_load`` (never ``yaml.load``) is used because the full loader can
    construct arbitrary Python objects from a crafted file.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping, got {type(raw).__name__}")

    raw = dict(raw)  # shallow copy: do not mutate the caller's/loader's object
    built: Dict[str, Any] = {}
    for key, cls in _SECTIONS.items():
        if key in raw:
            section = raw.pop(key)
            if not isinstance(section, dict):
                raise ValueError(f"{path}: '{key}' must be a mapping")
            built[key] = _build(cls, section, f"{path.name}:{key}")

    scalars = {k: raw.pop(k) for k in list(raw) if k in {"name", "seed", "holdout"}}
    if "strategies" in raw:
        built["strategies"] = tuple(raw.pop("strategies"))
    if raw:
        raise ValueError(f"{path}: unknown top-level key(s) {sorted(raw)}")

    if "data" not in built:
        raise ValueError(f"{path}: a 'data' section is required")

    cfg = Config(**scalars, **built, source_path=str(path))
    _validate(cfg, path.name)
    return cfg


def _validate(cfg: Config, where: str) -> None:
    """Cheap sanity checks that catch config mistakes before a multi-hour run."""
    problems: List[str] = []
    if cfg.features.horizon < 1:
        problems.append("features.horizon must be >= 1")
    if cfg.trade.max_hold < cfg.features.horizon:
        problems.append("trade.max_hold must be >= features.horizon (spec 5.9: max_hold = h)")
    if not 0.0 < cfg.conformal.alpha < 1.0:
        problems.append("conformal.alpha must be in (0, 1)")
    if not 0.0 < cfg.conformal.alpha_gate < 1.0:
        problems.append("conformal.alpha_gate must be in (0, 1)")
    if not cfg.conformal.alpha_min < cfg.conformal.alpha_max:
        problems.append("conformal.alpha_min must be < alpha_max")
    if cfg.trade.z_exit >= cfg.trade.z_entry:
        problems.append("trade.z_exit must be < z_entry")
    if cfg.trade.z_stop <= cfg.trade.z_entry:
        problems.append("trade.z_stop must be > z_entry")
    if cfg.windows.formation_days <= cfg.windows.trading_days + cfg.features.horizon:
        problems.append("windows.formation_days must exceed trading_days + horizon")
    # cal_window may exceed trading_days (spec RQ4 sweeps 252): the rolling set then
    # starts with the 126 block residuals and grows as trading residuals mature.
    if cfg.conformal.cal_window < 1:
        problems.append("conformal.cal_window must be >= 1")
    if cfg.pairs.K < 1:
        problems.append("pairs.K must be >= 1")
    if problems:
        raise ValueError(f"{where}: " + "; ".join(problems))
