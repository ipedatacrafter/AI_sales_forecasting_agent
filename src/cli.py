"""Command line entry point.

  python -m src.cli init-db
  python -m src.cli create-tenant --tenant acme --name "Acme Batteries"
  python -m src.cli build  --tenant acme --file data/raw/sales_data_main.xlsx
  python -m src.cli update --tenant acme --file november.xlsx [--replace]
  python -m src.cli forecast --tenant acme          # re-run the cycle on current data
  python -m src.cli status --tenant acme
  python -m src.cli upload-bom --tenant acme --map sfg_fg_map.xlsx --bom bom_rm.xlsx
  python -m src.cli rm-plan --tenant acme [--recalculate]   # raw-material needs of the latest forecast
  python -m src.cli rm-alias --tenant acme --old 201889 --new 201820 --reason "same gauntlet" --user planner
  python -m src.cli rm-alias --tenant acme --remove 201889
"""
from __future__ import annotations

import argparse
import json
import sys

from src.config import Settings, setup_logging
from src.database.repository import Repository, create_schema, create_tenant, make_engine, rotate_api_key
from src.materials.insights import MaterialsInsights
from src.materials.service import MaterialsService
from src.pipeline.service import ForecastService, UploadError


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sfa")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init-db")
    c = sub.add_parser("create-tenant"); c.add_argument("--tenant", required=True); c.add_argument("--name", required=True)
    c = sub.add_parser("rotate-key"); c.add_argument("--tenant", required=True)
    for name in ("build", "update"):
        c = sub.add_parser(name); c.add_argument("--tenant", required=True); c.add_argument("--file", required=True)
        if name == "update":
            c.add_argument("--replace", action="store_true", help="revise months that are already loaded")
    for name in ("forecast", "status"):
        c = sub.add_parser(name); c.add_argument("--tenant", required=True)
    c = sub.add_parser("upload-bom"); c.add_argument("--tenant", required=True); c.add_argument("--map", required=True); c.add_argument("--bom", required=True)
    c = sub.add_parser("rm-plan"); c.add_argument("--tenant", required=True)
    c.add_argument("--recalculate", action="store_true", help="recalculate first (e.g. after planner overrides)")
    c = sub.add_parser("rm-alias", help="plan a duplicate material code as another code"); c.add_argument("--tenant", required=True)
    c.add_argument("--old"); c.add_argument("--new"); c.add_argument("--reason"); c.add_argument("--user", default="cli")
    c.add_argument("--remove", metavar="OLD_CODE")
    a = ap.parse_args(argv)
    setup_logging(); st = Settings(); eng = make_engine(st.database_url); create_schema(eng)
    try:
        if a.cmd == "init-db":
            out = {"database": st.database_url, "status": "ready"}
        elif a.cmd == "create-tenant":
            out = {"tenant": a.tenant, "api_key": create_tenant(eng, a.tenant, a.name), "note": "store this key now; it is not shown again"}
        elif a.cmd == "rotate-key":
            out = {"tenant": a.tenant, "api_key": rotate_api_key(eng, a.tenant)}
        elif a.cmd == "rm-alias":
            ms = MaterialsService(Repository(eng, a.tenant), st)
            if a.remove:
                out = ms.remove_alias(a.remove)
            elif a.old and a.new and a.reason:
                out = ms.add_alias(a.old, a.new, a.reason, a.user)
            else:
                raise ValueError("give --old, --new and --reason (or --remove OLD_CODE)")
            out = {**out, "active_aliases": ms.repo.alias_map()}
        elif a.cmd in ("upload-bom", "rm-plan"):
            r = Repository(eng, a.tenant); ms = MaterialsService(r, st)
            if a.cmd == "upload-bom":
                out = ms.upload_bom(a.map, a.bom)
                out = {**{k: v for k, v in out.items() if k != "report"}, "issues_in_report": len(out["report"]),
                       "rm_requirements": ms.compute_requirements()}
            else:
                calc = ms.compute_requirements() if a.recalculate else None
                mi = MaterialsInsights(r); wide = mi.requirements_wide()
                out = {"status": mi.status(), "recalculated": calc,
                       "requirements": wide.round(1).astype(object).where(wide.notna(), None).to_dict("records") if not wide.empty else []}
        else:
            svc = ForecastService(Repository(eng, a.tenant), st)
            if a.cmd == "build":
                out = svc.build(a.file)
            elif a.cmd == "update":
                out = svc.monthly_update(a.file, replace_existing=a.replace)
            elif a.cmd == "forecast":
                out = svc.run_cycle("manual")
            else:
                r = svc.repo
                out = {"months_loaded": len(r.months_loaded()), "last_month": str(r.last_actual_month()), "forecast_runs": r.forecast_runs()[["run_id", "data_last_month", "model_version", "trigger"]].astype(str).to_dict("records")}
    except (UploadError, ValueError, PermissionError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr); return 2
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
