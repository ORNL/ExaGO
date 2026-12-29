"""Corpus tools: schema exemplars, hold-out / personal-path guard, frozen-corpus identity."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if not (ROOT / "rag" / "tools").is_dir():
    pytest.skip("corpus tools are not installed", allow_module_level=True)
CORPUS = ROOT / "rag" / "corpus"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "rag" / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


schema = _load("rag_schema_exemplars")
guard = _load("corpus_guard")


# --- schema exemplars -----------------------------------------------------------

def test_schema_exemplars_certify_on_case118():
    chunks = schema.build(ROOT.parent / "datafiles" / "case118.m")
    assert len(chunks) == len(schema.EXEMPLARS)
    applied = sum("applied on held-out case118" in c for c in chunks)
    assert applied >= 12
    # the one command without a host branch in any held-out case is labelled honestly
    assert any("set_phase_shift_angle" in c and "schema-validated only" in c for c in chunks)
    for ex in schema.EXEMPLARS:
        assert ex["response"]["action"] in schema.TOP_LEVEL_ACTIONS


def test_schema_analyze_examples_run_through_the_agent_loop():
    """Every analyze example is accepted by the agent loop's own handler, and
    every analyze query the agent offers has an example (SOPFLOW-only
    scenario_voltage_spread aside)."""
    ref = ROOT.parent / "datafiles" / "case118.m"
    chunks = schema.build(ref)
    analyze = [c for c in chunks if '"action": "analyze"' in c]
    assert analyze and all("validated" in c.splitlines()[0] for c in analyze)
    assert sum("query run on held-out case118" in c for c in analyze) >= 5
    covered = {ex["response"]["query_type"] for ex in schema.EXEMPLARS
               if ex["response"]["action"] == "analyze"}
    assert covered == {"incident_branches", "affected_elements", "radial_branches", "reference_check",
                       "load_power", "base_comparison", "solver_verdict", "marginal_cost",
                       "affected_group"}


@pytest.mark.parametrize("query", [
    {"query_type": "nearest_neighbors", "bus": 49, "k": 3},        # no such query type
    {"query_type": "affected_group", "metric": "bogus"},           # bad field
    {"query_type": "load_power", "S": 50.0, "P": 40.0, "pf": 0.9}, # S and P together
])
def test_schema_rejects_analyze_queries_the_agent_refuses(query):
    from agentigrid.exago_parsers.matpower_parser import parse_matpower
    ref_net = parse_matpower(ROOT.parent / "datafiles" / "case118.m")
    bad = {"request": "x", "apps": ["opflow"], "response": {"action": "analyze", **query}}
    with pytest.raises(ValueError, match="refuses"):
        schema.certify(bad, ref_net)


def test_schema_rejects_top_level_command():
    bad = {"request": "x", "apps": ["opflow"],
           "response": {"action": "set_all_bus_vlimits", "Vmin": 0.9, "Vmax": 1.1}}
    with pytest.raises(ValueError):
        schema.certify(bad, None)


# --- guard ------------------------------------------------------------------------

def test_guard_flags():
    hold = {"goals": {guard._norm("Reduce total generation cost by 10%")},
            "networks": {"case_activsg200", "case39"}}
    text = ("Request: Reduce total generation cost by 10%\n\n"
            "Correct specification: application scopflow on case_ACTIVSg200\n\n"
            "Case facts: case_ACTIVSg200 has 200 buses\n\n"
            "Proposal ran /home/someone/x.m\n\n"
            "Correct response on case390 is fine")
    kinds = [f["kind"] for f in guard.audit_text(text, hold)]
    assert kinds.count("goal-leak") == 1
    assert kinds.count("eval-exemplar") == 1        # facts-only chunk and case390 are not flagged
    assert kinds.count("personal-path") == 1


def test_freeze_refuses_on_findings_and_hashes(tmp_path):
    (tmp_path / "a.txt").write_text("clean fact\n")
    assert guard.main([str(tmp_path), "--freeze"]) == 0
    m = json.loads((tmp_path / guard.MANIFEST_NAME).read_text())
    assert len(m["corpus_sha256"]) == 64 and list(m["files"]) == ["a.txt"]
    (tmp_path / "b.txt").write_text("path /home/someone/x\n")
    assert guard.main([str(tmp_path), "--freeze"]) == 1


# --- frozen-corpus identity -----------------------------------------------------

def test_corpus_status_tracks_freeze_and_ingest(tmp_path):
    from agentigrid.rag.corpus_hash import CHUNKING, INGEST_MANIFEST_NAME, corpus_hash, corpus_status
    corpus, store = tmp_path / "corpus", tmp_path / "store"
    corpus.mkdir(); store.mkdir()
    (corpus / "a.txt").write_text("alpha")
    assert "not frozen" in corpus_status(corpus, store)["reason"]
    assert guard.main([str(corpus), "--freeze"]) == 0
    assert "store not built" in corpus_status(corpus, store)["reason"]
    digest, _ = corpus_hash(corpus)
    (store / INGEST_MANIFEST_NAME).write_text(json.dumps({"corpus_sha256": digest, "chunking": dict(CHUNKING)}))
    st = corpus_status(corpus, store)
    assert st["ok"] and st["corpus_sha256"] == digest
    (corpus / "a.txt").write_text("alpha changed")
    assert "changed since it was frozen" in corpus_status(corpus, store)["reason"]



def test_shipped_corpus_matches_its_manifest_and_is_clean():
    """The committed corpus is exactly the frozen one, with no personal paths."""
    from agentigrid.rag.corpus_hash import MANIFEST_NAME, corpus_hash
    manifest = json.loads((CORPUS / MANIFEST_NAME).read_text())
    digest, per_file = corpus_hash(CORPUS)
    assert digest == manifest["corpus_sha256"]
    assert per_file == manifest["files"]
    no_holdout = {"goals": set(), "networks": set()}
    for f in guard.corpus_files(CORPUS):
        assert guard.audit_text(f.read_text(encoding="utf-8"), no_holdout) == [], f.name
