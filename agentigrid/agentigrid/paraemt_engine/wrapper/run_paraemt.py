"""Run one ParaEMT simulation from a JSON request. Runs in ParaEMT's OWN Python environment.

    <paraemt venv>/bin/python -I run_paraemt.py run.json

TEMPORARY PATCH (2026-12-28): this file stands in for a ParaEMT entry point until the
ParaEMT team provides one. Its time loop is a copy of ParaEMT's own script, checked
against the commits in ``paraemt_engine/settings.py`` (VERIFIED_COMMITS); a run on any
other commit carries a warning. What ParaEMT would need so this file can shrink to a
call of its own function:
  1. one entry point, e.g. run_simulation(case, ts, tlen, events) -> results (or a CLI
     taking a JSON file), with events by bus and generator number (or position);
  2. bus fault and line trip on main, not only on the Develop branch;
  3. an error, not a print, when a dynamic model in the case is not supported;
  4. on Develop, a generator trip of position 0 (MergeMacG skips it: ``if i_gentrip:``).

This file imports nothing from AgentiGrid (AgentiGrid's Python and ParaEMT's differ):
only the standard library, numpy and pandas from ParaEMT's environment, and ParaEMT
itself from ``paraemt_dir`` (the main clone or the Develop clone).

ParaEMT has no command line: its case, time step and events are variables in
``main_step1_simulation.py``. This wrapper sets the same variables from ``run.json`` and
runs the same time loop as that script, step for step: the main branch's loop, or the
Develop branch's loop (bus fault, line trip) when ``branch`` is "develop". Results are
kept in ``emt.x`` / ``emt.v`` / ``emt.x_bus`` dicts as the script does (ParaEMT's
predictor reads ``len(emt.x)`` and ``len(emt.v)``: storing them elsewhere makes the run
unstable).

Every index in run.json is a position in ParaEMT's arrays, chosen by AgentiGrid from the
bus and generator numbers; the wrapper checks each one against the number it stands for.

Models: ParaEMT drops a dynamic model it does not have (it prints "model not supported"
for machines, exciters and governors, and nothing for stabilizers) and runs on. The
wrapper stops with an error instead (``check_models``), and a reference step on a
generator without the model it acts on is an error too (``check_step_model``), because
ParaEMT would ignore the step.

Outputs, in the working directory (the run folder; nothing is written into the clone):
  emt_3phaseV.csv   bus voltages a, b, c (columns "<bus>_<name>_Va" ...), as ParaEMT's step 2
  emt_x_bus.csv     bus measurement states (ze, de, we, vt, vtm, dvtm per bus)
  emt_x.csv         machine and control states with a Time column (as ParaEMT's step 2)
  emt_x_load.csv    load states (when the case has loads)
  emt_xibr.csv      inverter states (when the case has inverters)
  result.json       status, timings, what was applied, errors
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback

SYSTEMS = {"2gen": 1, "9": 2, "39": 3, "179": 4, "240": 5, "2area": 6}


def _write_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=1)


def _dict_to_array(d):
    import numpy as np
    return np.transpose([v.tolist() for _, v in sorted(d.items())])


def _save_csvs(pfd, dyd, emt):
    """The CSVs ParaEMT's main_step2_saveresults.py writes, with the same headers."""
    import numpy as np
    import pandas as pd

    t = np.asarray(emt.t)
    v = _dict_to_array(emt.v)
    names = []
    for ph in ("Va", "Vb", "Vc"):
        names += [f"{pfd.bus_num[i]}_{pfd.bus_name[i]}_{ph}" for i in range(len(pfd.bus_num))]
    pd.DataFrame(np.transpose(v)).to_csv("emt_3phaseV.csv", header=names, index=False)

    xb = _dict_to_array(emt.x_bus)
    cb = [f"{pfd.bus_num[i]}_{pfd.bus_name[i]}_{s}" for i in range(len(pfd.bus_num))
          for s in ("ze", "de", "we", "vt", "vtm", "dvtm")]
    pd.DataFrame(np.transpose(xb)).to_csv("emt_x_bus.csv", header=cb, index=False)

    c = ["Time"]
    for i in range(dyd.gen_genrou_n):
        c += [f"{pfd.gen_bus[i]}_{pfd.gen_id[i]}_{s}" for s in
              ("dt", "w", "id", "iq", "ifd", "i1d", "i1q", "i2q", "ed", "eq", "psyd", "psyq", "psyfd",
               "psy1q", "psy1d", "psy2q", "te", "qe")]
    for i in range(dyd.exc_sexs_n):
        c += [f"{pfd.gen_bus[i]}_{pfd.gen_id[i]}_SEXS_{s}" for s in ("v1", "EFD")]
    for name, n_attr, idx_attr, states in (
            ("TGOV1", "gov_tgov1_n", "gov_tgov1_idx", ("P1", "P2", "Pm")),
            ("HYGOV", "gov_hygov_n", "gov_hygov_idx", ("xe", "xc", "xg", "xq", "Pm")),
            ("GAST", "gov_gast_n", "gov_gast_idx", ("P1", "P2", "P3", "Pm")),
            ("IEEEST", "pss_ieeest_n", "pss_ieeest_idx",
             ("y1", "y2", "y3", "y4", "y5", "y6", "y7", "x1", "x2", "vs"))):
        for i in range(getattr(dyd, n_attr)):
            j = int(getattr(dyd, idx_attr)[i])
            c += [f"{pfd.gen_bus[j]}_{pfd.gen_id[j]}_{name}_{s}" for s in states]
    x = _dict_to_array(emt.x)
    x = np.insert(np.transpose(x), 0, t, axis=1)
    if x.shape[1] == len(c):
        pd.DataFrame(x).to_csv("emt_x.csv", header=c, index=False)
    else:                                   # unexpected layout: keep the data, say so
        pd.DataFrame(x).to_csv("emt_x.csv", index=False)

    if len(pfd.load_bus) > 0 and emt.x_load:
        xl = _dict_to_array(emt.x_load)
        cl = [f"{pfd.load_bus[i]}_{pfd.load_id[i]}_{s}" for i in range(len(pfd.load_bus))
              for s in ("ZL_mag", "ZL_ang", "PL", "QL")]
        pd.DataFrame(np.transpose(xl)).to_csv("emt_x_load.csv", header=cl, index=False)
    if len(pfd.ibr_bus) > 0 and emt.x_ibr:
        pd.DataFrame(np.transpose(_dict_to_array(emt.x_ibr))).to_csv("emt_xibr.csv", index=False)
    return len(t)


def _check(cond, msg):
    if not cond:
        raise ValueError(msg)


# Dynamic models ParaEMT has (Lib_BW.py DyData): count read from the input -> counts it keeps.
SUPPORTED = (("machine", "gen_n", ("gen_genrou_n",), "GENROU"),
             ("exciter", "exc_n", ("exc_sexs_n",), "SEXS"),
             ("governor", "gov_n", ("gov_tgov1_n", "gov_hygov_n", "gov_gast_n"), "TGOV1, HYGOV, GAST"),
             ("stabilizer", "pss_n", ("pss_ieeest_n",), "IEEEST"))


def check_models(dyd):
    """Error if the case has a dynamic model ParaEMT does not have (it would drop it)."""
    errors = []
    for what, total_attr, kept_attrs, names in SUPPORTED:
        total = int(getattr(dyd, total_attr, 0) or 0)
        kept = sum(int(getattr(dyd, a, 0) or 0) for a in kept_attrs)
        if kept != total:
            types = getattr(dyd, {"exciter": "exc_type", "stabilizer": "pss_type"}.get(what, ""), None)
            extra = ""
            if types is not None and len(types):
                odd = sorted({str(t) for t in types} - set(n.strip() for n in names.split(",")))
                extra = f" (types in the case: {', '.join(odd)})" if odd else ""
            errors.append(f"{total - kept} of {total} {what} models are not supported by ParaEMT "
                          f"(it has {names}){extra}")
    if errors:
        raise ValueError("the case has dynamic models ParaEMT does not have: " + "; ".join(errors))


def _norm_id(x):
    s = str(x).strip()
    try:
        f = float(s)
        return str(int(f)) if f.is_integer() else s
    except ValueError:
        return s


def check_step_model(pfd, dyd, k, kind):
    """Error if generator position *k* has no model the step acts on (ParaEMT would ignore it)."""
    gen = f"{int(pfd.gen_bus[k])} {_norm_id(pfd.gen_id[k])}"
    if kind == "gov":
        for attr in ("gov_tgov1_idx", "gov_hygov_idx", "gov_gast_idx"):
            if k in [int(i) for i in getattr(dyd, attr, [])]:
                return
        raise ValueError(f"governor step: generator {gen} has no governor model in the case "
                         "(ParaEMT steps TGOV1, HYGOV or GAST)")
    # ParaEMT links exciter and generator by position (lib_numba: exc_sexs_idx == generator i).
    if k in [int(i) for i in getattr(dyd, "exc_sexs_idx", [])]:
        return
    raise ValueError(f"exciter step: generator {gen} has no exciter model in the case (ParaEMT steps SEXS)")


def run(req: dict) -> dict:
    paraemt_dir = os.path.abspath(req["paraemt_dir"])
    develop = req.get("branch") == "develop"
    sys.path.insert(0, paraemt_dir)
    import numpy as np
    from psutils import initialize_emt
    if develop:
        from psutils import initialize_bus_fault

    system_n = SYSTEMS[str(req["case"])]
    ts = float(req["ts"])
    tlen = float(req["tlen"])
    ds_rate = int(req.get("ds_rate", 10))
    net_mod = req.get("net_mode", "lu")
    events = req.get("events") or {}

    t0 = time.time()
    pfd, ini, dyd, emt = initialize_emt(paraemt_dir, system_n, 1, 1, ts, tlen, mode=net_mod,
                                        nparts=int(req.get("nparts", 2)))
    check_models(dyd)
    applied = []

    # --- the variables main_step1_simulation.py sets (all events off unless asked) ----------
    emt.t_sc = 1.0e9
    emt.i_gen_sc = 0
    emt.flag_exc_gov = 1
    emt.dsp = 0.0
    emt.flag_sc = 0
    emt.t_gentrip = 0           # 0: GenTrip does nothing
    emt.i_gentrip = 0
    emt.flag_gentrip = 1
    emt.flag_reinit = 1
    emt.t_release_f = float(req.get("t_release_f", 0.0))
    emt.loadmodel_option = int(req.get("loadmodel_option", 1))

    step = events.get("step")
    if step:
        k = int(step["gen_idx"])
        _check(0 <= k < len(pfd.gen_bus) and int(pfd.gen_bus[k]) == int(step["bus"]),
               f"step: generator position {k} is not bus {step['bus']}")
        check_step_model(pfd, dyd, k, step["kind"])
        emt.t_sc = float(step["t"])
        emt.i_gen_sc = k
        emt.flag_exc_gov = 1 if step["kind"] == "gov" else 0
        emt.dsp = float(step["delta"])
        emt.flag_sc = 1
        applied.append(f"{step['kind']} reference step {emt.dsp:+g} at gen {pfd.gen_bus[k]} "
                       f"{pfd.gen_id[k]} (position {k}), t = {emt.t_sc:g} s")
    trip = events.get("gen_trip")
    if trip:
        k = int(trip["gen_idx"])
        _check(0 <= k < len(pfd.gen_bus) and int(pfd.gen_bus[k]) == int(trip["bus"]),
               f"gen_trip: generator position {k} is not bus {trip['bus']}")
        _check(float(trip["t"]) > 0, "gen_trip: the time must be > 0")
        emt.t_gentrip = float(trip["t"])
        emt.i_gentrip = k
        applied.append(f"generator trip {pfd.gen_bus[k]} {pfd.gen_id[k]} (position {k}), t = {emt.t_gentrip:g} s")

    if develop:
        fault = events.get("bus_fault")
        emt.busfault_t = tlen + 1.0             # beyond the run: no fault
        emt.fault_bus_idx = 0
        emt.busfault_tlen = 0.0
        emt.busfault_type = 11
        emt.busfault_r = [1.0e-5] * 6
        emt.fault_tripline = 0
        emt.fault_line_idx = 0
        emt.bus_del_ind = []
        emt.add_line_num = 0
        if fault:
            k = int(fault["bus_idx"])
            _check(0 <= k < len(pfd.bus_num) and int(pfd.bus_num[k]) == int(fault["bus"]),
                   f"bus_fault: bus position {k} is not bus {fault['bus']}")
            emt.busfault_t = float(fault["t_on"])
            emt.fault_bus_idx = k
            emt.busfault_tlen = float(fault["duration"])
            emt.busfault_type = int(fault["type"])
            emt.busfault_r = [float(r) for r in fault["r_ohm"]]
            _check(len(emt.busfault_r) == 6, "bus_fault: r_ohm needs 6 values (ag, bg, cg, ab, bc, ca)")
            applied.append(f"bus fault type {emt.busfault_type} at bus {pfd.bus_num[k]} (position {k}), "
                           f"{emt.busfault_t:g} s for {emt.busfault_tlen:g} s, R {emt.busfault_r} ohm")
            line = events.get("line_trip")
            if line:
                j = int(line["line_idx"])
                _check(0 <= j < len(pfd.line_from)
                       and {int(pfd.line_from[j]), int(pfd.line_to[j])} == {int(line["from"]), int(line["to"])},
                       f"line_trip: line position {j} is not {line['from']}-{line['to']}")
                emt.fault_tripline = 1
                emt.fault_line_idx = j
                applied.append(f"line {pfd.line_from[j]}-{pfd.line_to[j]} {pfd.line_id[j]} (position {j}) "
                               f"tripped when the fault clears")
        if emt.busfault_t > 0.0 and emt.busfault_t < emt.Tlen:
            initialize_bus_fault(pfd, ini, dyd, emt, net_mod)
        cap_line = 1
    else:
        _check(not events.get("bus_fault") and not events.get("line_trip"),
               "bus_fault / line_trip need the Develop branch")

    t1 = time.time()
    tn = 0
    tsave = 0
    while tn * ts < tlen:
        tn = tn + 1
        emt.StepChange(dyd, ini, tn)
        emt.GenTrip(pfd, dyd, ini, tn, net_mod)
        if develop:          # Develop's network switching, after StepChange/GenTrip as in its script
            if tn * ts < emt.busfault_t:
                emt.net_coe = ini.Init_net_coe0
                if net_mod == 'inv':
                    emt.Ginv = ini.Init_net_G0_inv
                elif net_mod == 'lu':
                    emt.Glu = ini.Init_net_G0_lu
                emt.brch_range = np.array([0, len(emt.net_coe)]).reshape(2, 1)
            elif (tn * ts >= emt.busfault_t) and (tn * ts < emt.busfault_t + emt.busfault_tlen):
                emt.net_coe = ini.Init_net_coe1
                if net_mod == 'inv':
                    emt.Ginv = ini.Init_net_G1_inv
                elif net_mod == 'lu':
                    emt.Glu = ini.Init_net_G1_lu
                emt.brch_range = np.array([0, len(emt.net_coe)]).reshape(2, 1)
                if cap_line == 1:
                    emt.brch_Ipre = np.append(emt.brch_Ipre, np.zeros(emt.add_line_num))
                    emt.brch_Ihis = np.append(emt.brch_Ihis, np.zeros(emt.add_line_num))
                    cap_line = 0
            else:
                emt.net_coe = ini.Init_net_coe2
                if net_mod == 'inv':
                    emt.Ginv = ini.Init_net_G2_inv
                elif net_mod == 'lu':
                    emt.Glu = ini.Init_net_G2_lu
                emt.brch_range = np.array([0, len(emt.net_coe)]).reshape(2, 1)
                if cap_line == 0:
                    emt.brch_Ipre = emt.brch_Ipre[:-emt.add_line_num]
                    emt.brch_Ihis = emt.brch_Ihis[:-emt.add_line_num]
                    if emt.fault_tripline == 1:
                        emt.brch_Ipre = np.delete(emt.brch_Ipre, emt.bus_del_ind, 0)
                        emt.brch_Ihis = np.delete(emt.brch_Ihis, emt.bus_del_ind, 0)
                    cap_line = 1

        emt.predictX(pfd, dyd, emt.ts)
        emt.Igs = emt.Igs * 0
        emt.updateIg(pfd, dyd, ini)
        emt.Igi = emt.Igi * 0
        emt.Iibr = emt.Iibr * 0
        emt.updateIibr(pfd, dyd, ini)
        if emt.loadmodel_option != 1:
            emt.Il = emt.Il * 0
            emt.updateIl(pfd, dyd, tn)
        emt.solveV(ini)
        emt.BusMea(pfd, dyd, tn)
        emt.updateX(pfd, dyd, ini, tn)
        emt.updateXibr(pfd, dyd, ini, ts)
        if emt.loadmodel_option != 1:
            emt.updateXl(pfd, dyd, tn)
        emt.x_pred = {0: emt.x_pred[1], 1: emt.x_pred[2], 2: emt.x_pv_1}

        if np.mod(tn, ds_rate) == 0:
            tsave = tsave + 1
            emt.t.append(tn * ts)
            emt.x[tsave] = emt.x_pv_1.copy()
            if len(pfd.ibr_bus) > 0:
                emt.x_ibr[tsave] = emt.x_ibr_pv_1.copy()
            if len(pfd.bus_num) > 0:
                emt.x_bus[tsave] = emt.x_bus_pv_1.copy()
            if len(pfd.load_bus) > 0:
                emt.x_load[tsave] = emt.x_load_pv_1.copy()
            emt.v[tsave] = emt.Vsol.copy()
            if tsave % max(1, int(round(0.1 / (ts * ds_rate)))) == 0:
                print(f"t = {emt.t[-1]:.4f} s", flush=True)

        reinit = (emt.flag_gentrip == 0) & (emt.flag_reinit == 1)
        if develop:
            reinit = (reinit
                      or (tn * ts >= emt.busfault_t and (tn - 1) * ts < emt.busfault_t)
                      or (tn * ts >= emt.busfault_t + emt.busfault_tlen
                          and (tn - 1) * ts < emt.busfault_t + emt.busfault_tlen))
        if reinit:
            emt.Re_Init(pfd, dyd, ini)
        else:
            emt.updateIhis(ini)
    t2 = time.time()
    n_saved = _save_csvs(pfd, dyd, emt)
    return {"status": "ok", "branch": req.get("branch", "main"), "case": str(req["case"]),
            "n_buses": len(pfd.bus_num), "n_generators": len(pfd.gen_bus), "steps": tn,
            "samples": n_saved, "ts": ts, "tlen": tlen, "ds_rate": ds_rate, "applied": applied,
            "init_s": round(t1 - t0, 3), "loop_s": round(t2 - t1, 3), "total_s": round(time.time() - t0, 3)}


def main(argv):
    if len(argv) != 2:
        print("usage: run_paraemt.py run.json", file=sys.stderr)
        return 2
    req_path = os.path.abspath(argv[1])
    with open(req_path) as f:
        req = json.load(f)
    out = os.path.join(os.path.dirname(req_path), "result.json")
    try:
        res = run(req)
    except Exception as exc:                # noqa: BLE001 - report every failure in result.json
        _write_json(out, {"status": "error", "error": f"{type(exc).__name__}: {exc}",
                          "traceback": traceback.format_exc()})
        print(traceback.format_exc(), file=sys.stderr)
        return 1
    _write_json(out, res)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
