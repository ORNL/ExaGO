"""Open AgentiGrid solutions in a visualization."""

import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode, urlsplit
from uuid import uuid4

import streamlit as st

from agentigrid.exago_parsers import parse_matpower

sys.path.append(str(Path(__file__).resolve().parents[2] / "launcher"))
from viz_files import stage_viz_input
from viz_process import ChatGridPreparationError, start_viz_server, warm_viz_cache


def saved_solutions(session):
    if session.application not in ("opflow", "pflow"):
        return {}
    workdir = Path(session.config.output.workdir).resolve()
    solutions = {}
    for entry in session.journal.entries:
        command = entry.exago_command or {}
        if (
            not entry.convergence_status.upper().startswith("CONVERGED")
            or command.get("mode") != "single"
            or command.get("application") != session.application
            or not command.get("cwd")
        ):
            continue
        path = (Path(command["cwd"]) / f"{session.application}out.m").resolve()
        if path.is_relative_to(workdir) and path.is_file():
            solutions[entry.iteration] = path
    return solutions


def solution_to_case(path, gic_text=None, source_case=None):
    network = parse_matpower(path)
    if not network.buses:
        raise ValueError("The saved solution does not contain buses.")

    features = []
    coordinates = {}
    generators = {bus.bus_i: [] for bus in network.buses}
    voltages = {bus.bus_i: bus.baseKV for bus in network.buses}
    fuel_section = network.extra_sections.get("genfuel", "").partition("{")[2]
    fuels = re.findall(r"""^\s*['"]([^'"]+)['"]""", fuel_section, re.MULTILINE)
    for index, gen in enumerate(network.generators):
        generators[gen.bus].append(
            {
                "GEN_BUS": gen.bus,
                "GEN_FUEL": fuels[index] if index < len(fuels) else "other",
                "GEN_STATUS": gen.status,
                "PG": gen.Pg,
                "QG": gen.Qg,
                "PMAX": gen.Pmax,
            }
        )

    gic_coordinates = {}
    if gic_text:
        gic_by_name = {}
        for line in gic_text.splitlines():
            match = re.match(
                r"\s*\d+\s+'([^']+)'\s+\S+\s+([-+\d.eE]+)\s+([-+\d.eE]+)", line
            )
            if match:
                name, latitude, longitude = match.groups()
                gic_by_name[name.strip().upper()] = [float(longitude), float(latitude)]
        text = Path(source_case or path).read_text(encoding="utf-8", errors="replace")
        section = re.search(r"mpc\.bus_name\s*=\s*\{(.*?)\};", text, re.DOTALL)
        if section:
            names = re.findall(r"'([^']+)'", section.group(1))
            if len(names) == len(network.buses):
                for bus, name in zip(network.buses, names):
                    station = re.sub(r"\s+\d+$", "", name.strip()).upper()
                    if station not in gic_by_name:
                        station = re.sub(r"-\d+$", "", station)
                    if station in gic_by_name:
                        gic_coordinates[bus.bus_i] = gic_by_name[station]
        if any(bus.bus_i not in gic_coordinates for bus in network.buses):
            raise ValueError(
                "Bus names in the case were not able to be matched to the GIC file."
            )

    for index, bus in enumerate(network.buses):
        angle = math.tau * index / len(network.buses)
        coords = gic_coordinates.get(bus.bus_i) or [
            -97.508469 + 0.5 * math.sin(angle),
            35.481918 + 0.5 * math.cos(angle),
        ]
        coordinates[bus.bus_i] = coords
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": coords},
                "properties": {
                    "NAME": str(bus.bus_i),
                    "area": bus.area,
                    "zone": bus.zone,
                    "nbus": 1,
                    "KVlevels": [bus.baseKV],
                    "bus": [
                        {
                            "BUS_I": bus.bus_i,
                            "BUS_TYPE": bus.type,
                            "BASE_KV": bus.baseKV,
                            "VM": bus.Vm,
                            "VA": bus.Va,
                            "PD": bus.Pd,
                            "QD": bus.Qd,
                            "gen": generators[bus.bus_i],
                        }
                    ],
                },
            }
        )

    for branch in network.branches:
        if len(branch.extra) < 4:
            raise ValueError("The saved case lacks necessary extra values.")
        pf, qf, pt, qt = branch.extra[:4]
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [coordinates[branch.fbus], coordinates[branch.tbus]],
                },
                "properties": {
                    "NAME": f"{branch.fbus} -- {branch.tbus}",
                    "F_BUS": branch.fbus,
                    "T_BUS": branch.tbus,
                    "BR_STATUS": branch.status,
                    "KV": max(voltages[branch.fbus], voltages[branch.tbus]),
                    "RATE_A": branch.rateA,
                    "PF": pf,
                    "QF": qf,
                    "PT": pt,
                    "QT": qt,
                },
            }
        )

    return {
        "schematic": not bool(gic_coordinates),
        "areas": sorted({bus.area for bus in network.buses}),
        "zones": sorted({bus.zone for bus in network.buses}),
        "geojsondata": {"type": "FeatureCollection", "features": features},
    }


class VisualizationServer:
    def __init__(self, launcher, hostname, port):
        self.directory = TemporaryDirectory(prefix="agentigrid-viz-")
        self.data_dir = Path(self.directory.name) / "cases"
        self.data_dir.mkdir()
        self.instance = uuid4().hex
        url_host = f"[{hostname}]" if ":" in hostname else hostname
        self.url = f"http://{url_host}:{port}"
        self.ready_file = None
        self.warning = None
        env = {
            **os.environ,
            "EXAGO_VIZ_HOST": hostname,
            "EXAGO_VIZ_PORT": str(port),
            "EXAGO_VIZ_DATA": str(self.data_dir),
            "EXAGO_VIZ_INSTANCE": self.instance,
        }
        try:
            self.process = start_viz_server(
                [str(launcher)], cwd=launcher.parent, env=env
            )
        except OSError:
            self.directory.cleanup()
            raise

    def prepare(self, filename, case):
        self.ready_file = None
        self.warning = None
        source = Path(self.directory.name) / "solution.json"
        source.write_text(json.dumps(case, allow_nan=False), encoding="utf-8")
        stage_viz_input(source, self.data_dir, filename=filename)
        try:
            warm_viz_cache(self.process, self.url, self.instance, filename=filename)
        except ChatGridPreparationError as error:
            self.warning = str(error)
        self.ready_file = filename

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=7)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=7)
        finally:
            self.directory.cleanup()


def stop_visualization():
    server = st.session_state.pop("agentigrid_viz_server", None)
    if server is not None:
        server.close()


def render_visualization(session):
    server = st.session_state.get("agentigrid_viz_server")
    if server is not None and st.button("Stop visualization server"):
        stop_visualization()
        server = None

    solutions = saved_solutions(session)
    if not solutions:
        st.info("No OPFLOW or PFLOW solution is available.")
        return

    command = os.environ.get("AGENTIGRID_VIZ_LAUNCHER") or shutil.which("exago_viz")
    launcher = Path(command).resolve() if command else None
    if launcher is None or not launcher.is_file() or not os.access(launcher, os.X_OK):
        st.info(
            "Install the ExaGO visualization or point AGENTIGRID_VIZ_LAUNCHER "
            "at an executable server.py."
        )
        return

    st.caption(
        "Upload a GIC file for the network to be placed geographically."
    )
    gic_file = st.file_uploader(
        "Optional GIC coordinates (.gic)", type=["gic"],
        key=f"agentigrid_viz_gic_{session.base_case_path}",
    )
    iteration = st.selectbox(
        "Saved solution",
        sorted(solutions, reverse=True),
        format_func=lambda value: (
            "Baseline (iteration 0)" if value == 0 else f"Iteration {value}"
        ),
    )
    filename = f"iteration-{iteration}.json"

    if st.button(
        "Prepare visualization" if server is None else "Prepare or retry visualization",
        key="agentigrid_prepare_viz",
    ):
        with st.spinner("Preparing the saved solution…"):
            try:
                gic_text = gic_file.getvalue().decode("utf-8") if gic_file else None
                case = solution_to_case(
                    solutions[iteration], gic_text, session.base_case_path
                )
                if server is None or server.process.poll() is not None:
                    stop_visualization()
                    url = getattr(getattr(st, "context", None), "url", None)
                    hostname = urlsplit(url or "").hostname or "localhost"
                    port = int(os.environ.get("AGENTIGRID_VIZ_PORT", "8086"))
                    if not 1 <= port <= 65535:
                        raise ValueError(
                            "AGENTIGRID_VIZ_PORT must be between 1 and 65535."
                        )
                    server = VisualizationServer(launcher, hostname, port)
                    st.session_state.agentigrid_viz_server = server
                server.prepare(filename, case)
            except (OSError, RuntimeError, ValueError, KeyError) as error:
                st.error(f"Could not prepare the visualization. {error}")

    if (
        server is not None
        and server.process.poll() is None
        and server.ready_file == filename
    ):
        if server.warning:
            st.warning(server.warning)
        st.link_button(
            "Open visualization", f"{server.url}/?{urlencode({'file': filename})}"
        )
