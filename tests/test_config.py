"""Config loading: the three shipped YAMLs parse, and bad files fail loudly."""

import textwrap

import pytest

from racspt.config import load_config


def test_shipped_configs_load():
    for name, index, c_leg in [("india", "^NSEI", 0.0010), ("us", "^GSPC", 0.0005),
                               ("synthetic", "SYN_INDEX", 0.0010)]:
        cfg = load_config(f"configs/{name}.yaml")
        assert cfg.name == name
        assert cfg.seed == 42                      # spec rule 4: seed comes from config
        assert cfg.data.index == index
        assert cfg.trade.c_leg == c_leg
        assert cfg.features.horizon == 5    # spec default; h=21 is an RQ4 arm
        assert cfg.conformal.cal_window == 126


def test_market_configs_have_verified_universes():
    """build_universe.py must have written real tickers back into the YAML."""
    for name, suffix, lo in [("india", ".NS", 50), ("us", "", 80)]:
        cfg = load_config(f"configs/{name}.yaml")
        assert len(cfg.data.tickers) >= lo, f"{name}: universe looks empty"
        assert len(set(cfg.data.tickers)) == len(cfg.data.tickers), "duplicate tickers"
        if suffix:
            assert all(t.endswith(suffix) for t in cfg.data.tickers)


def test_config_is_immutable():
    cfg = load_config("configs/synthetic.yaml")
    with pytest.raises(Exception):
        cfg.trade.z_entry = 3.0        # frozen: a window's parameters cannot drift


def _write(tmp_path, body):
    p = tmp_path / "bad.yaml"
    p.write_text(textwrap.dedent(body))
    return p


_MINIMAL = """
    name: t
    seed: 1
    data: {start: "2014-01-01", end: "2020-01-01", index: "X", cache: /tmp/x.csv}
"""


def test_unknown_key_rejected(tmp_path):
    p = _write(tmp_path, _MINIMAL + "    trade: {z_enrty: 2.0}\n")
    with pytest.raises(ValueError, match="unknown key"):
        load_config(p)


def test_inconsistent_thresholds_rejected(tmp_path):
    p = _write(tmp_path, _MINIMAL + "    trade: {z_entry: 2.0, z_exit: 2.5}\n")
    with pytest.raises(ValueError, match="z_exit"):
        load_config(p)


def test_max_hold_below_horizon_rejected(tmp_path):
    p = _write(tmp_path, _MINIMAL + "    features: {horizon: 10}\n    trade: {max_hold: 5}\n")
    with pytest.raises(ValueError, match="max_hold"):
        load_config(p)
