"""Run one DPsim simulation from a JSON request. Runs in DPsim's OWN Python environment.

    <dpsim venv>/bin/python -I run_dpsim.py run.json

STRUCTURE ONLY (2026-12-28): written against the dpsimpy 1.4.0 API (names checked, no run
made). It has never been run from AgentiGrid; the first run must confirm the log format
that dpsim_parsers/outputs.py reads.

Imports nothing from AgentiGrid. Loads the CIM (CGMES) files of the case, runs the
simulation with no event, and logs every node voltage ("<node>.V") to
<run folder>/logs/dpsim.csv. Writes result.json (status, timings, node names).
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
import traceback


def run(req: dict) -> dict:
    import dpsimpy

    files = sorted(glob.glob(os.path.join(req["case_dir"], "*.xml")))
    if not files:
        raise ValueError(f"no CIM .xml files in {req['case_dir']}")
    domain = getattr(dpsimpy.Domain, req.get("domain", "EMT"))
    phase = dpsimpy.PhaseType.ABC if req.get("domain", "EMT") == "EMT" else dpsimpy.PhaseType.Single
    t0 = time.time()
    reader = dpsimpy.CIMReader("dpsim")
    system = reader.loadCIM(float(req.get("freq_hz", 60.0)), files, domain, phase,
                            dpsimpy.GeneratorType.IdealVoltageSource)
    logger = dpsimpy.Logger("dpsim")
    logger.set_log_dir(os.path.join(os.getcwd(), "logs"))
    names = []
    for node in system.nodes:
        logger.log_attribute(node.name() + ".V", "v", node)
        names.append(node.name())
    sim = dpsimpy.Simulation("dpsim")
    sim.set_system(system)
    sim.set_domain(domain)
    sim.set_time_step(float(req["ts"]))
    sim.set_final_time(float(req["tmax"]))
    sim.add_logger(logger)
    sim.run()
    return {"status": "ok", "domain": req.get("domain", "EMT"), "nodes": names, "files": files,
            "total_s": round(time.time() - t0, 3)}


def main(argv):
    req_path = os.path.abspath(argv[1])
    with open(req_path) as f:
        req = json.load(f)
    out = os.path.join(os.path.dirname(req_path), "result.json")
    try:
        res = run(req)
    except Exception as exc:                # noqa: BLE001
        res = {"status": "error", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        print(res["traceback"], file=sys.stderr)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    return 0 if res["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
