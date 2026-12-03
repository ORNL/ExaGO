# Procedure cards (RAG corpus)

`rag/corpus_procedures/procedure_cards.txt` contains 17 short notes on how to carry out power-system studies with ExaGO: loads with P and Q, feasibility verdicts, islands after an outage, limit checks, contingency selection and similar topics. They are meant for the AgentiGrid RAG corpus.

Format:

- One block per card, blocks separated by a blank line.
- Each block starts with a header line `[source: procedure note | card: <name> | author: ... | based on: ... | licence: ... | date: ...]`, as in the corpus authoring guide, followed by the rule (at most 90 words).
- The rules use AgentiGrid's own terms (slack bus, overload, voltage violation, command names such as set_gen_dispatch), so that the agent's messages retrieve them.
- Where a rule has a tool, the note names it as AgentiGrid's agent uses it: an analyze query type (for example radial_branches or base_comparison) or a contingency sweep field (nearest_buses, relief_measures). These query types and fields come with the tool pull requests in the same branch.
- With the paragraph chunking of `agentigrid.rag.ingest`, each card becomes exactly one chunk with its header.
- The rules are generic: they name no test networks, bus numbers or goals.

The cards are in their own folder, so the frozen corpus in `rag/corpus/` is not changed. They can be indexed separately:

```bash
python -m agentigrid.rag.ingest rag/corpus_procedures --store rag/store_procedures
```

or copied into `rag/corpus/`, after which the corpus manifest has to be frozen again.

| Card | Topic |
|---|---|
| load_p_and_q | load with active and reactive power |
| acopf_transmission_constrained | transmission-constrained AC OPF |
| feasibility_verdict | feasible, marginal, infeasible or undetermined |
| per_unit | per-unit values and units in the case file |
| reference_bus | reference bus |
| generator_status | generator in service, out of service, must-run |
| commitment_dispatch_opf | unit commitment, economic dispatch and OPF |
| islands_after_outage | islands created by an outage |
| limit_checks | voltage and branch limit checks |
| base_case_comparison | comparison with the base case |
| large_results | reporting large results |
| relief_measures | relief measures |
| contingency_screening | choosing which outages to test |
| most_affected_buses | the group of most affected buses |
| cost_curves | generator cost curves and marginal cost |
| nearest_buses | nearest neighbour buses by hop count |
| contingency_count | counting outages before a study |
