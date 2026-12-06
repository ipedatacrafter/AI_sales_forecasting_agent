"""Walk-forward backtesting engine (Phase 6).

For every target month T and horizon h, the forecast is made from origin O = T - h using only data <= O.
  expanding window (default): all history up to O            Train Jan24..Dec25 -> forecast Jan26
                                                             Train Jan24..Jan26 -> forecast Feb26 ...
  sliding window (window=N) : only the last N months before O
Every run is saved in its own folder (never overwritten) so results can be audited and compared later.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.analysis import eda
from src.config import DataConfig
from src.features.feature_engineering import build_supervised
from src.forecasting import registry
from src.forecasting.baseline_eval import rolling_horizon
from src.forecasting.ml_eval import walk_forward_ml
from src.forecasting.seasonality import SegmentSeasonality
from src.forecasting.significance import combine

log = logging.getLogger(__name__)
COLUMNS = ["run_id", "Code", "origin", "target", "h", "method", "kind", "forecast", "actual"]


@dataclass(frozen=True)
class BacktestConfig:
    targets_start: str = "2025-01-01"
    targets_end: str = "2026-09-01"          # Oct 2026 excluded: its sales equal ROFO1 on every SKU
    horizons: tuple[int, ...] = (1, 2, 3, 6)
    window: int | None = None                # None = expanding; N = sliding window of N months
    local_models: tuple[str, ...] = tuple(registry.LOCAL_MODELS)
    global_models: tuple[str, ...] = tuple(registry.GLOBAL_MODELS)
    include_plans: bool = True
    blends: tuple[tuple[str, str], ...] = registry.BLENDS

    def targets(self) -> list[pd.Timestamp]:
        return list(pd.date_range(self.targets_start, self.targets_end, freq="MS"))


@dataclass
class BacktestResult:
    run_id: str
    config: BacktestConfig
    long: pd.DataFrame
    failures: pd.DataFrame
    meta: dict = field(default_factory=dict)


def _kind(method: str) -> str:
    if method.startswith("avg("):
        return "blend"
    if method in registry.PLAN_HORIZON:
        return "plan"
    return "global" if method in registry.GLOBAL_MODELS else "local"


def run_backtest(panel: pd.DataFrame, cfg: DataConfig, bt: BacktestConfig | None = None, run_id: str | None = None) -> BacktestResult:
    bt = bt or BacktestConfig()
    run_id = run_id or datetime.now(timezone.utc).strftime("bt_%Y%m%dT%H%M%SZ")
    real = eda.real_view(panel, cfg); targets = bt.targets()
    seas = SegmentSeasonality(real, cfg)
    local = {m: registry.LOCAL_MODELS[m] for m in bt.local_models}
    glob = {m: registry.GLOBAL_MODELS[m] for m in bt.global_models}
    failures: list[dict] = []; parts = []
    for h in bt.horizons:
        plans = {p: p for p, ph in registry.PLAN_HORIZON.items() if ph == h} if bt.include_plans else {}
        r = rolling_horizon(panel, cfg, targets, h=h, methods=local, plan_cols=plans, seasonality=seas, window=bt.window, failures=failures)
        if glob:
            sup = build_supervised(real, cfg, h)
            r = pd.concat([r, walk_forward_ml(sup, targets, h, glob, cfg.sku_col, window=bt.window, failures=failures)], ignore_index=True)
        plan = registry.PRIMARY_PLAN.get(h)
        for a, b in bt.blends:                                   # "plan" = the company plan made for this horizon
            a2, b2 = (plan if a == "plan" else a), (plan if b == "plan" else b)
            if a2 is None or b2 is None or not {a2, b2} <= set(r["method"]):
                continue
            r = pd.concat([r, combine(r, a2, b2, f"avg({a},{b})")], ignore_index=True)
        r["h"] = h
        parts.append(r)
        log.info("h=%d: %d forecasts, %d methods", h, len(r), r["method"].nunique())
    long = pd.concat(parts, ignore_index=True)
    long["origin"] = [t - pd.DateOffset(months=int(h)) for t, h in zip(long["target"], long["h"])]
    long["kind"] = long["method"].map(_kind); long["run_id"] = run_id
    long = long[COLUMNS].sort_values(["h", "target", "Code", "method"]).reset_index(drop=True)
    meta = {"run_id": run_id, "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "config": asdict(bt), "window_type": "expanding" if bt.window is None else f"sliding_{bt.window}",
            "data_last_month": str(real[cfg.date_col].max().date()), "n_skus": int(real[cfg.sku_col].nunique()),
            "n_forecasts": int(len(long)), "n_failures": len(failures), "methods": sorted(long["method"].unique())}
    return BacktestResult(run_id, bt, long, pd.DataFrame(failures, columns=["Code", "target", "h", "method", "error"]), meta)


def save_backtest(res: BacktestResult, store: Path) -> Path:
    """Write the run to store/<run_id>/ and append it to store/runs.jsonl. Refuses to overwrite an existing run."""
    d = Path(store) / res.run_id
    if d.exists():
        raise FileExistsError(f"Backtest run {res.run_id} already exists; results are never overwritten")
    d.mkdir(parents=True)
    res.long.to_csv(d / "results.csv", index=False)
    res.failures.to_csv(d / "failures.csv", index=False)
    (d / "meta.json").write_text(json.dumps(res.meta, indent=2, default=str))
    with open(Path(store) / "runs.jsonl", "a") as f:
        f.write(json.dumps(res.meta, default=str) + "\n")
    return d


def load_backtest(store: Path, run_id: str | None = None) -> pd.DataFrame:
    """Load one run (default: the most recent one in runs.jsonl)."""
    store = Path(store)
    if run_id is None:
        lines = (store / "runs.jsonl").read_text().strip().splitlines()
        run_id = json.loads(lines[-1])["run_id"]
    return pd.read_csv(store / run_id / "results.csv", parse_dates=["origin", "target"], dtype={"Code": str})


def coverage(long: pd.DataFrame, reference: str = "naive") -> pd.DataFrame:
    """Share of the reference method's SKU-months that each method could forecast (per horizon)."""
    n = long.groupby(["h", "method"]).size().unstack(0)
    return (n / n.loc[reference]).round(3)


def skill_vs(long: pd.DataFrame, reference: str = "naive") -> pd.DataFrame:
    """Fair comparison without shrinking everything to one common sample: for each method, WAPE on the SKU-months
    it shares with the reference, the reference's WAPE on those same rows, and skill = 1 - ratio (positive = better)."""
    out = []
    for h, g in long.groupby("h"):
        ref = g[g.method == reference].set_index(["Code", "target"])[["forecast", "actual"]]
        for m, x in g.groupby("method"):
            x = x.set_index(["Code", "target"]).join(ref, rsuffix="_ref", how="inner")
            den = x["actual"].sum()
            if den <= 0:
                continue
            w, wr = (x.forecast - x.actual).abs().sum() / den, (x.forecast_ref - x.actual).abs().sum() / den
            out.append({"h": h, "method": m, "n": len(x), "WAPE": w, "WAPE_ref": wr, "skill": 1 - w / wr if wr > 0 else float("nan"),
                        "Bias": (x.forecast - x.actual).sum() / den})
    return pd.DataFrame(out)
