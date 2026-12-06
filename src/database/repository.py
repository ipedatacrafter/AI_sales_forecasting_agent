"""All database reads/writes. Every query is scoped to one tenant (customer) - tenant isolation lives here.
Uses SQLAlchemy Core with bound parameters only (no string-built SQL -> no SQL injection)."""
from __future__ import annotations

import hashlib
import secrets
from datetime import date
from typing import Iterable

import numpy as np
import pandas as pd
from sqlalchemy import and_, create_engine, delete, func, select, update
from sqlalchemy.engine import Engine

from src.database import schema as S

PLAN_TYPES = ("S&OP", "ROFO1", "ROFO2", "ROFO3", "Production")


def make_engine(url: str) -> Engine:
    kw = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {"pool_pre_ping": True}
    return create_engine(url, future=True, **kw)


def create_schema(engine: Engine) -> None:
    S.metadata.create_all(engine)


def hash_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()


def _d(x) -> date | None:
    if x is None or (isinstance(x, float) and np.isnan(x)) or x is pd.NaT:
        return None
    return pd.Timestamp(x).date()


def _f(x) -> float | None:
    return None if x is None or pd.isna(x) else float(x)


def create_tenant(engine: Engine, tenant_id: str, name: str) -> str:
    """Create a tenant and return its API key (shown once; only the hash is stored)."""
    if not tenant_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError("tenant_id may contain letters, digits, '-' and '_' only")
    key = f"sfa_{tenant_id}_{secrets.token_urlsafe(24)}"
    with engine.begin() as c:
        if c.execute(select(S.tenants.c.tenant_id).where(S.tenants.c.tenant_id == tenant_id)).first():
            raise ValueError(f"tenant '{tenant_id}' already exists")
        c.execute(S.tenants.insert().values(tenant_id=tenant_id, name=name, api_key_hash=hash_key(key)))
    return key


def count_tenants(engine: Engine) -> int:
    with engine.connect() as c:
        return int(c.execute(select(func.count()).select_from(S.tenants)).scalar() or 0)


def rotate_api_key(engine: Engine, tenant_id: str) -> str:
    key = f"sfa_{tenant_id}_{secrets.token_urlsafe(24)}"
    with engine.begin() as c:
        n = c.execute(update(S.tenants).where(S.tenants.c.tenant_id == tenant_id).values(api_key_hash=hash_key(key))).rowcount
    if not n:
        raise ValueError(f"unknown tenant '{tenant_id}'")
    return key


def tenant_from_api_key(engine: Engine, api_key: str | None) -> str | None:
    if not api_key:
        return None
    with engine.connect() as c:
        r = c.execute(select(S.tenants.c.tenant_id).where(S.tenants.c.api_key_hash == hash_key(api_key))).first()
    return r[0] if r else None


def list_tenants(engine: Engine) -> list[str]:
    with engine.connect() as c:
        return [r[0] for r in c.execute(select(S.tenants.c.tenant_id))]


class Repository:
    def __init__(self, engine: Engine, tenant_id: str):
        self.engine, self.t = engine, tenant_id
        with engine.connect() as c:
            if not c.execute(select(S.tenants.c.tenant_id).where(S.tenants.c.tenant_id == tenant_id)).first():
                raise PermissionError(f"unknown tenant '{tenant_id}'")

    # ------------------------------------------------------------------ helpers
    def _df(self, stmt) -> pd.DataFrame:
        with self.engine.connect() as c:
            res = c.execute(stmt)
            return pd.DataFrame(res.fetchall(), columns=list(res.keys()))

    def audit(self, event: str, details: dict | None = None) -> None:
        with self.engine.begin() as c:
            c.execute(S.audit_log.insert().values(tenant_id=self.t, event=event, details=_jsonable(details or {})))

    # ------------------------------------------------------------------ products
    def upsert_products(self, df: pd.DataFrame) -> dict:
        """df columns: sku, product_name, category, ah (optional status). Inserts new SKUs, updates names/attributes."""
        cur = self.products().set_index("sku") if True else None
        new, upd = [], 0
        with self.engine.begin() as c:
            for r in df.itertuples(index=False):
                vals = {"product_name": getattr(r, "product_name", None), "category": getattr(r, "category", None), "ah": _f(getattr(r, "ah", None))}
                if r.sku in cur.index:
                    c.execute(update(S.products).where(and_(S.products.c.tenant_id == self.t, S.products.c.sku == r.sku)).values(**vals)); upd += 1
                else:
                    new.append({"tenant_id": self.t, "sku": r.sku, "status": getattr(r, "status", "ACTIVE") or "ACTIVE", **vals})
            if new:
                c.execute(S.products.insert(), new)
        return {"new": len(new), "updated": upd, "new_skus": [x["sku"] for x in new]}

    def set_product_status(self, status: dict[str, tuple[str, str]]) -> None:
        with self.engine.begin() as c:
            for sku, (st, pattern) in status.items():
                c.execute(update(S.products).where(and_(S.products.c.tenant_id == self.t, S.products.c.sku == sku))
                          .values(status=st, demand_pattern=pattern))

    def products(self) -> pd.DataFrame:
        p = S.products.c
        return self._df(select(p.sku, p.product_name, p.category, p.ah, p.status, p.demand_pattern).where(p.tenant_id == self.t).order_by(p.sku))

    # ------------------------------------------------------------------ uploads, actuals, plans
    def record_upload(self, filename: str, kind: str, rows: int, rejected: int, months: list[str], report: dict) -> int:
        with self.engine.begin() as c:
            r = c.execute(S.uploads.insert().values(tenant_id=self.t, filename=filename, kind=kind, rows=rows, rows_rejected=rejected,
                                                    months=",".join(months), report=_jsonable(report)))
            return int(r.inserted_primary_key[0])

    def uploads(self) -> pd.DataFrame:
        u = S.uploads.c
        return self._df(select(u.id, u.filename, u.kind, u.rows, u.rows_rejected, u.months, u.created_at).where(u.tenant_id == self.t).order_by(u.id))

    def months_loaded(self) -> list[date]:
        a = S.sales_actuals.c
        with self.engine.connect() as c:
            return sorted(r[0] for r in c.execute(select(a.month).where(a.tenant_id == self.t).distinct()))

    def last_actual_month(self) -> date | None:
        m = self.months_loaded()
        return m[-1] if m else None

    def load_actuals(self, df: pd.DataFrame, upload_id: int, replace: bool = False) -> dict:
        """df columns: sku, month, sales_quantity (NaN allowed), sales_value. Existing (sku, month) rows are skipped
        unless replace=True, in which case the old value is kept in sales_revisions."""
        a = S.sales_actuals.c
        months = sorted({_d(m) for m in df["month"]})
        existing = self._df(select(a.sku, a.month, a.sales_quantity).where(and_(a.tenant_id == self.t, a.month.in_(months))))
        ex = {(r.sku, r.month): r.sales_quantity for r in existing.itertuples()}
        ins, revs, skipped = [], [], 0
        with self.engine.begin() as c:
            for r in df.itertuples(index=False):
                key = (r.sku, _d(r.month)); q = _f(r.sales_quantity)
                if key in ex:
                    if not replace:
                        skipped += 1; continue
                    if ex[key] != q and not (ex[key] is None and q is None):
                        revs.append({"tenant_id": self.t, "sku": r.sku, "month": key[1], "old_quantity": ex[key], "new_quantity": q, "upload_id": upload_id})
                    c.execute(update(S.sales_actuals).where(and_(a.tenant_id == self.t, a.sku == r.sku, a.month == key[1]))
                              .values(sales_quantity=q, sales_value=_f(getattr(r, "sales_value", None)), upload_id=upload_id))
                else:
                    ins.append({"tenant_id": self.t, "sku": r.sku, "month": key[1], "sales_quantity": q,
                                "sales_value": _f(getattr(r, "sales_value", None)), "upload_id": upload_id})
            if ins:
                c.execute(S.sales_actuals.insert(), ins)
            if revs:
                c.execute(S.sales_revisions.insert(), revs)
        return {"inserted": len(ins), "revised": len(revs), "skipped_existing": skipped}

    def upsert_plans(self, df: pd.DataFrame) -> int:
        """df columns: sku, month, plan_type, value (NaN = not available -> not stored)."""
        p = S.plans.c
        df = df.dropna(subset=["value"])
        if df.empty:
            return 0
        with self.engine.begin() as c:
            for (sku, m, pt), v in df.set_index(["sku", "month", "plan_type"])["value"].items():
                key = and_(p.tenant_id == self.t, p.sku == sku, p.month == _d(m), p.plan_type == pt)
                if c.execute(select(p.id).where(key)).first():
                    c.execute(update(S.plans).where(key).values(value=float(v)))
                else:
                    c.execute(S.plans.insert().values(tenant_id=self.t, sku=sku, month=_d(m), plan_type=pt, value=float(v)))
        return len(df)

    def plans(self, months: Iterable[date] | None = None) -> pd.DataFrame:
        p = S.plans.c
        q = select(p.sku, p.month, p.plan_type, p.value).where(p.tenant_id == self.t)
        if months is not None:
            q = q.where(p.month.in_(list(months)))
        return self._df(q)

    def sales_frame(self, cfg) -> pd.DataFrame:
        """Actuals + product attributes + plan columns, in the same shape as the raw Sales sheet (for the data pipeline)."""
        a, pr = S.sales_actuals.c, S.products.c
        df = self._df(select(a.month, a.sku, pr.product_name, pr.ah, pr.category, a.sales_quantity)
                      .select_from(S.sales_actuals.join(S.products, and_(S.products.c.tenant_id == a.tenant_id, S.products.c.sku == a.sku)))
                      .where(a.tenant_id == self.t))
        df.columns = [cfg.date_col, cfg.sku_col, cfg.name_col, "AH", cfg.segment_col, cfg.target_col]
        df[cfg.date_col] = pd.to_datetime(df[cfg.date_col])
        pl = self.plans()
        if not pl.empty:
            pl["month"] = pd.to_datetime(pl["month"])
            wide = pl.pivot_table(index=["sku", "month"], columns="plan_type", values="value", aggfunc="last").reset_index()
            wide = wide.rename(columns={"sku": cfg.sku_col, "month": cfg.date_col})
            df = df.merge(wide, on=[cfg.sku_col, cfg.date_col], how="left")
        for c in PLAN_TYPES:
            if c not in df.columns:
                df[c] = np.nan
        return df.sort_values([cfg.date_col, cfg.sku_col]).reset_index(drop=True)

    def actuals(self, sku: str | None = None) -> pd.DataFrame:
        a = S.sales_actuals.c
        q = select(a.sku, a.month, a.sales_quantity).where(a.tenant_id == self.t)
        if sku:
            q = q.where(a.sku == sku)
        df = self._df(q.order_by(a.sku, a.month))
        df["sales_quantity"] = df["sales_quantity"].fillna(0.0)
        return df

    def revisions(self) -> pd.DataFrame:
        r = S.sales_revisions.c
        return self._df(select(r.sku, r.month, r.old_quantity, r.new_quantity, r.revised_at).where(r.tenant_id == self.t))

    # ------------------------------------------------------------------ backtests, scores, champions
    def save_backtest_run(self, run_id: str, last_month, config: dict, meta: dict, path: str) -> None:
        with self.engine.begin() as c:
            c.execute(S.backtest_runs.insert().values(run_id=run_id, tenant_id=self.t, data_last_month=_d(last_month),
                                                      config=_jsonable(config), meta=_jsonable(meta), results_path=path))

    def latest_backtest(self) -> dict | None:
        b = S.backtest_runs.c
        df = self._df(select(b.run_id, b.results_path, b.data_last_month, b.meta).where(b.tenant_id == self.t).order_by(b.created_at.desc(), b.run_id.desc()).limit(1))
        return None if df.empty else df.iloc[0].to_dict()

    def next_model_version(self, last_month) -> str:
        m = S.model_runs.c; tag = pd.Timestamp(last_month).strftime("%Y.%m")
        with self.engine.connect() as c:
            n = c.execute(select(func.count(func.distinct(m.selection_id))).where(and_(m.tenant_id == self.t, m.model_version.like(f"{tag}.%")))).scalar()
        return f"{tag}.{int(n or 0) + 1}"

    def save_selection(self, selection_id: str, scores: pd.DataFrame, runs: pd.DataFrame) -> None:
        with self.engine.begin() as c:
            if not scores.empty:
                c.execute(S.model_scores.insert(), [{"tenant_id": self.t, "selection_id": selection_id, "sku": r.sku, "horizon": int(r.h), "model": r.method,
                                                     "n": int(r.n), "mae": _f(r.MAE), "rmse": _f(r.RMSE), "wape": _f(r.WAPE), "bias": _f(r.Bias),
                                                     "rank": int(r.rank)} for r in scores.itertuples()])
            if not runs.empty:
                c.execute(S.model_runs.insert(), [{"tenant_id": self.t, "selection_id": selection_id, "sku": r.sku, "horizon": int(r.h), "model": r.model,
                                                   "model_version": r.model_version, "training_date": _d(r.training_date), "status": r.status,
                                                   "reason": r.reason, "metrics": _jsonable(r.metrics)} for r in runs.itertuples()])

    def latest_selection_id(self) -> str | None:
        m = S.model_runs.c
        df = self._df(select(m.selection_id).where(m.tenant_id == self.t).order_by(m.created_at.desc(), m.id.desc()).limit(1))
        return None if df.empty else df.iloc[0, 0]

    def model_runs(self, selection_id: str | None = None, status: str | None = None, sku: str | None = None) -> pd.DataFrame:
        m = S.model_runs.c; selection_id = selection_id or self.latest_selection_id()
        q = select(m.sku, m.horizon, m.model, m.model_version, m.training_date, m.status, m.reason, m.metrics, m.selection_id).where(
            and_(m.tenant_id == self.t, m.selection_id == selection_id))
        if status:
            q = q.where(m.status == status)
        if sku:
            q = q.where(m.sku == sku)
        return self._df(q.order_by(m.sku, m.horizon))

    def model_scores(self, selection_id: str | None = None, sku: str | None = None) -> pd.DataFrame:
        s = S.model_scores.c; selection_id = selection_id or self.latest_selection_id()
        q = select(s.sku, s.horizon, s.model, s.n, s.mae, s.rmse, s.wape, s.bias, s.rank).where(and_(s.tenant_id == self.t, s.selection_id == selection_id))
        if sku:
            q = q.where(s.sku == sku)
        return self._df(q.order_by(s.sku, s.horizon, s.rank))

    # ------------------------------------------------------------------ forecasts
    def save_forecast_run(self, run: dict, fc: pd.DataFrame) -> None:
        with self.engine.begin() as c:
            c.execute(S.forecast_runs.insert().values(tenant_id=self.t, **{k: (_d(v) if k == "data_last_month" else _jsonable(v) if k == "summary" else v)
                                                                            for k, v in run.items()}))
            c.execute(S.forecasts.insert(), [{"tenant_id": self.t, "run_id": run["run_id"], "sku": r.sku, "forecast_created_at": _d(r.origin),
                                              "target_period": _d(r.target_period), "horizon": int(r.horizon), "forecast_value": float(r.forecast_value),
                                              "lower_bound": _f(r.lower_bound), "upper_bound": _f(r.upper_bound), "model": r.model,
                                              "model_version": run.get("model_version"), "plan_value": _f(r.plan_value), "blended_value": _f(r.blended_value),
                                              "sku_status": r.sku_status, "note": r.note} for r in fc.itertuples()])

    def forecast_runs(self) -> pd.DataFrame:
        f = S.forecast_runs.c
        return self._df(select(f.run_id, f.created_at, f.data_last_month, f.model_version, f.horizon_max, f.trigger, f.selection_id, f.backtest_run_id, f.summary)
                        .where(f.tenant_id == self.t).order_by(f.created_at, f.run_id))

    def latest_run_id(self) -> str | None:
        r = self.forecast_runs()
        return None if r.empty else r.iloc[-1]["run_id"]

    def forecasts(self, run_id: str | None = None, sku: str | None = None, with_overrides: bool = True) -> pd.DataFrame:
        f = S.forecasts.c; run_id = run_id or self.latest_run_id()
        q = select(f.id, f.run_id, f.sku, f.forecast_created_at, f.target_period, f.horizon, f.forecast_value, f.lower_bound, f.upper_bound,
                   f.model, f.model_version, f.plan_value, f.blended_value, f.sku_status, f.note).where(and_(f.tenant_id == self.t, f.run_id == run_id))
        if sku:
            q = q.where(f.sku == sku)
        df = self._df(q.order_by(f.sku, f.target_period))
        return self._apply_overrides(df) if with_overrides else df

    def forecast_history(self, sku: str, target_period=None) -> pd.DataFrame:
        """Every forecast ever made for this SKU (optionally one target month): how the forecast evolved run by run."""
        f = S.forecasts.c
        q = select(f.id, f.run_id, f.sku, f.forecast_created_at, f.target_period, f.horizon, f.forecast_value, f.lower_bound, f.upper_bound,
                   f.model, f.model_version, f.plan_value, f.blended_value).where(and_(f.tenant_id == self.t, f.sku == sku))
        if target_period is not None:
            q = q.where(f.target_period == _d(target_period))
        return self._df(q.order_by(f.target_period, f.forecast_created_at, f.id))

    def forecasts_for_target(self, month) -> pd.DataFrame:
        f = S.forecasts.c
        return self._df(select(f.id, f.run_id, f.sku, f.target_period, f.horizon, f.forecast_value, f.model)
                        .where(and_(f.tenant_id == self.t, f.target_period == _d(month))))

    # ------------------------------------------------------------------ overrides
    def add_override(self, sku: str, target_period, value: float, reason: str, user: str) -> dict:
        if value is None or not np.isfinite(value) or value < 0:
            raise ValueError("override must be a non-negative number")
        if not reason or not reason.strip():
            raise ValueError("an override needs a reason")
        fc = self.forecasts(sku=sku, with_overrides=False)
        row = fc[pd.to_datetime(fc.target_period) == pd.Timestamp(target_period)]
        if row.empty:
            raise ValueError(f"no current forecast for {sku} in {pd.Timestamp(target_period):%Y-%m}")
        row = row.iloc[0]; o = S.planner_overrides.c
        with self.engine.begin() as c:
            c.execute(update(S.planner_overrides).where(and_(o.tenant_id == self.t, o.sku == sku, o.target_period == _d(target_period))).values(active=False))
            c.execute(S.planner_overrides.insert().values(tenant_id=self.t, sku=sku, target_period=_d(target_period), forecast_id=int(row.id),
                                                          system_forecast=float(row.forecast_value), planner_override=float(value),
                                                          override_reason=reason.strip()[:2000], user=user[:120], active=True))
        self.audit("planner_override", {"sku": sku, "target_period": str(target_period), "value": value, "user": user})
        return {"sku": sku, "target_period": str(pd.Timestamp(target_period).date()), "system_forecast": float(row.forecast_value), "planner_override": float(value)}

    def remove_override(self, sku: str, target_period) -> int:
        o = S.planner_overrides.c
        with self.engine.begin() as c:
            return c.execute(update(S.planner_overrides).where(and_(o.tenant_id == self.t, o.sku == sku, o.target_period == _d(target_period), o.active.is_(True)))
                             .values(active=False)).rowcount

    def overrides(self, active_only: bool = True) -> pd.DataFrame:
        o = S.planner_overrides.c
        q = select(o.sku, o.target_period, o.forecast_id, o.system_forecast, o.planner_override, o.override_reason, o.user, o.active, o.created_at).where(o.tenant_id == self.t)
        if active_only:
            q = q.where(o.active.is_(True))
        return self._df(q.order_by(o.created_at))

    def _apply_overrides(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy(); df["planner_override"] = np.nan; df["override_reason"] = None; df["override_user"] = None
        ov = self.overrides()
        if not df.empty and not ov.empty:
            ov["target_period"] = pd.to_datetime(ov["target_period"]); key = pd.to_datetime(df["target_period"])
            m = ov.set_index(["sku", "target_period"])
            for i, (s, t) in enumerate(zip(df["sku"], key)):
                if (s, t) in m.index:
                    r = m.loc[(s, t)]; r = r.iloc[-1] if isinstance(r, pd.DataFrame) else r
                    df.iat[i, df.columns.get_loc("planner_override")] = r.planner_override
                    df.iat[i, df.columns.get_loc("override_reason")] = r.override_reason
                    df.iat[i, df.columns.get_loc("override_user")] = r.user
        if not df.empty:
            df["final_forecast"] = df["planner_override"].fillna(df["forecast_value"])
        else:
            df["final_forecast"] = pd.Series(dtype=float)
        return df

    # ------------------------------------------------------------------ evaluations
    def save_evaluations(self, ev: pd.DataFrame) -> int:
        if ev.empty:
            return 0
        e = S.forecast_evaluations.c
        done = set(self._df(select(e.forecast_id).where(and_(e.tenant_id == self.t, e.forecast_id.in_([int(x) for x in ev.forecast_id])))).get("forecast_id", []))
        rows = [{"tenant_id": self.t, **{k: (_d(v) if k == "target_period" else (bool(v) if k == "excluded_from_scoring" else
                                         (int(v) if k in ("forecast_id", "horizon") else (v if isinstance(v, str) else _f(v)))))
                                         for k, v in r.items()}} for r in ev.to_dict("records") if int(r["forecast_id"]) not in done]
        with self.engine.begin() as c:
            if rows:
                c.execute(S.forecast_evaluations.insert(), rows)
        return len(rows)

    def evaluations(self, sku: str | None = None) -> pd.DataFrame:
        e = S.forecast_evaluations.c
        q = select(e.sku, e.target_period, e.forecast_id, e.run_id, e.horizon, e.model, e.forecast_value, e.final_value, e.actual_value, e.error,
                   e.absolute_error, e.percentage_error, e.bias, e.wape, e.final_error, e.excluded_from_scoring, e.evaluated_at).where(e.tenant_id == self.t)
        if sku:
            q = q.where(e.sku == sku)
        return self._df(q.order_by(e.target_period, e.sku, e.horizon))

    # ------------------------------------------------------------------ alerts
    def save_alerts(self, run_id: str, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        with self.engine.begin() as c:
            c.execute(S.alerts.insert(), [{"tenant_id": self.t, "run_id": run_id, "sku": r.sku, "alert_type": r.alert_type, "severity": r.severity,
                                           "message": r.message, "metric_value": _f(r.metric_value)} for r in df.itertuples()])
        return len(df)

    def alerts(self, run_id: str | None = None) -> pd.DataFrame:
        a = S.alerts.c; run_id = run_id or self.latest_run_id()
        return self._df(select(a.sku, a.alert_type, a.severity, a.message, a.metric_value, a.created_at, a.run_id)
                        .where(and_(a.tenant_id == self.t, a.run_id == run_id)).order_by(a.severity, a.sku))

    # ------------------------------------------------------------------ raw materials: BOM versions
    def save_bom_version(self, version_id: str, map_file: str, bom_file: str, summary: dict, report: list[dict],
                         fg_map: pd.DataFrame, bom: pd.DataFrame, status: pd.DataFrame, rm: pd.DataFrame) -> None:
        """Store one complete BOM upload in a single transaction (all tables or nothing)."""
        n_err = sum(1 for i in report if i.get("severity") == "ERROR")
        with self.engine.begin() as c:
            c.execute(S.bom_versions.insert().values(tenant_id=self.t, version_id=version_id, map_file=map_file, bom_file=bom_file,
                                                     n_errors=n_err, n_warnings=len(report) - n_err,
                                                     summary=_jsonable(summary), report=_jsonable(report)))
            base = {"tenant_id": self.t, "version_id": version_id}
            c.execute(S.fg_sfg_map.insert(), [{**base, "fg_sku": str(r.fg_code), "sfg_code": str(r.sfg_code), "sfg_description": r.sfg_description}
                                              for r in fg_map.itertuples()])
            c.execute(S.bom_lines.insert(), [{**base, "sfg_code": str(r.parent_code), "component_code": str(r.component_code),
                                              "component_type": r.component_type, "qty_per": float(r.qty_per), "unit": r.unit,
                                              "source_sheet": r.source_sheet, "excel_row": int(r.excel_row)} for r in bom.itertuples()])
            if not status.empty:
                c.execute(S.bom_sfg_status.insert(), [{**base, "sfg_code": str(r.sfg_code), "fg_sku": str(r.fg_code),
                                                       "bom_complete": bool(r.bom_complete), "missing_types": r.missing_types} for r in status.itertuples()])
            if not rm.empty:
                c.execute(S.raw_materials.insert(), [{**base, "rm_code": str(r.component_code), "rm_type": r.component_type, "unit": r.unit,
                                                      "description": None if pd.isna(r.description) else r.description,
                                                      "used_in_sfg_count": int(r.used_in_sfg_count)} for r in rm.itertuples()])

    def bom_versions(self) -> pd.DataFrame:
        v = S.bom_versions.c
        return self._df(select(v.version_id, v.created_at, v.map_file, v.bom_file, v.n_errors, v.n_warnings, v.summary)
                        .where(v.tenant_id == self.t).order_by(v.created_at, v.version_id))

    def latest_bom_version_id(self) -> str | None:
        v = self.bom_versions()
        return None if v.empty else v.iloc[-1]["version_id"]

    def bom_report(self, version_id: str | None = None) -> list[dict]:
        v = S.bom_versions.c; version_id = version_id or self.latest_bom_version_id()
        with self.engine.connect() as c:
            r = c.execute(select(v.report).where(and_(v.tenant_id == self.t, v.version_id == version_id))).first()
        return list(r[0] or []) if r else []

    def _versioned(self, table, cols, version_id: str | None) -> pd.DataFrame:
        version_id = version_id or self.latest_bom_version_id()
        tc = table.c
        return self._df(select(*[tc[x] for x in cols]).where(and_(tc.tenant_id == self.t, tc.version_id == version_id)))

    def fg_sfg_map(self, version_id: str | None = None) -> pd.DataFrame:
        return self._versioned(S.fg_sfg_map, ["fg_sku", "sfg_code", "sfg_description"], version_id)

    def bom_lines(self, version_id: str | None = None) -> pd.DataFrame:
        return self._versioned(S.bom_lines, ["sfg_code", "component_code", "component_type", "qty_per", "unit", "source_sheet", "excel_row"], version_id)

    def bom_sfg_status(self, version_id: str | None = None) -> pd.DataFrame:
        return self._versioned(S.bom_sfg_status, ["sfg_code", "fg_sku", "bom_complete", "missing_types"], version_id)

    def raw_materials(self, version_id: str | None = None) -> pd.DataFrame:
        return self._versioned(S.raw_materials, ["rm_code", "rm_type", "unit", "description", "used_in_sfg_count"], version_id)

    # ------------------------------------------------------------------ raw materials: duplicate-code aliases
    def rm_aliases(self, active_only: bool = True) -> pd.DataFrame:
        a = S.rm_code_aliases.c
        q = select(a.old_code, a.new_code, a.reason, a.user, a.active, a.created_at).where(a.tenant_id == self.t)
        if active_only:
            q = q.where(a.active.is_(True))
        return self._df(q.order_by(a.created_at, a.id))

    def alias_map(self) -> dict[str, str]:
        al = self.rm_aliases()
        return dict(zip(al.old_code, al.new_code))

    def add_rm_alias(self, old_code: str, new_code: str, reason: str, user: str) -> dict:
        """Plan old_code as new_code. Rejects self-aliases and chains (A->B->C) so the mapping is always one step."""
        old_code, new_code = str(old_code).strip(), str(new_code).strip()
        if not old_code or not new_code or old_code == new_code:
            raise ValueError("old and new code must be different, non-empty codes")
        if not reason or not reason.strip():
            raise ValueError("an alias needs a reason")
        current = self.alias_map()
        if current.get(new_code) == old_code:
            raise ValueError(f"{new_code} is already planned as {old_code}; mapping back would create a loop")
        if new_code in current:
            raise ValueError(f"{new_code} is itself mapped to {current[new_code]}; map {old_code} directly to {current[new_code]}")
        if old_code in current.values():
            raise ValueError(f"other codes are mapped to {old_code}; it cannot be replaced itself (would create a chain)")
        a = S.rm_code_aliases.c
        with self.engine.begin() as c:
            c.execute(update(S.rm_code_aliases).where(and_(a.tenant_id == self.t, a.old_code == old_code)).values(active=False))
            c.execute(S.rm_code_aliases.insert().values(tenant_id=self.t, old_code=old_code, new_code=new_code, reason=reason.strip()[:2000],
                                                         user=user[:120], active=True))
        self.audit("rm_alias_added", {"old_code": old_code, "new_code": new_code, "user": user})
        return {"old_code": old_code, "new_code": new_code}

    def remove_rm_alias(self, old_code: str) -> int:
        a = S.rm_code_aliases.c
        with self.engine.begin() as c:
            n = c.execute(update(S.rm_code_aliases).where(and_(a.tenant_id == self.t, a.old_code == str(old_code), a.active.is_(True)))
                          .values(active=False)).rowcount
        if n:
            self.audit("rm_alias_removed", {"old_code": str(old_code)})
        return n

    # ------------------------------------------------------------------ raw materials: requirements
    def save_rm_requirements(self, calc_id: str, run_id: str, bom_version_id: str, lines: pd.DataFrame) -> int:
        """lines columns: source + explosion.LINE_COLUMNS. Append-only."""
        if lines.empty:
            return 0
        with self.engine.begin() as c:
            c.execute(S.rm_requirements.insert(), [{"tenant_id": self.t, "calc_id": calc_id, "run_id": run_id, "bom_version_id": bom_version_id,
                                                    "source": r.source, "target_period": _d(r.target_period), "fg_sku": str(r.fg_sku),
                                                    "sfg_code": str(r.sfg_code), "rm_code": str(r.rm_code), "rm_type": r.rm_type, "unit": r.unit,
                                                    "fg_qty": float(r.fg_qty), "qty_per": float(r.qty_per), "rm_qty": float(r.rm_qty)}
                                                   for r in lines.itertuples()])
        return len(lines)

    def latest_rm_calc_id(self, run_id: str | None = None) -> str | None:
        q = S.rm_requirements.c; run_id = run_id or self.latest_run_id()
        df = self._df(select(q.calc_id).where(and_(q.tenant_id == self.t, q.run_id == run_id)).order_by(q.id.desc()).limit(1))
        return None if df.empty else df.iloc[0, 0]

    def rm_requirements(self, calc_id: str | None = None, source: str | None = None, rm_code: str | None = None) -> pd.DataFrame:
        """Requirement lines of one calculation (default: latest calculation of the latest forecast run)."""
        q = S.rm_requirements.c; calc_id = calc_id or self.latest_rm_calc_id()
        stmt = select(q.calc_id, q.run_id, q.bom_version_id, q.source, q.target_period, q.fg_sku, q.sfg_code, q.rm_code, q.rm_type,
                      q.unit, q.fg_qty, q.qty_per, q.rm_qty, q.created_at).where(and_(q.tenant_id == self.t, q.calc_id == calc_id))
        if source:
            stmt = stmt.where(q.source == source)
        if rm_code:
            stmt = stmt.where(q.rm_code == str(rm_code))
        return self._df(stmt.order_by(q.target_period, q.rm_code, q.fg_sku))


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (pd.Timestamp, date)):
        return str(pd.Timestamp(x).date())
    return x
