"""Verdict on a solver run from its last exit message.

An addition next to ``feasibility_detail`` (which is not changed): it reads
the LAST exit message, because one log can hold more than one solve, and it
says when the run gave no answer at all.

    feasible / marginal / infeasible   as ``feasibility_detail`` for a run that
                                       ended with a solution
    infeasible                         the solver converged to a point of
                                       local infeasibility
    not found                          the iteration limit was reached:
                                       "feasible solution not found after N
                                       iterations"
    undetermined                       no answer: an error in the output, no
                                       exit message, any other stop, or
                                       objective 0 with priced generators
"""

from __future__ import annotations

from dataclasses import dataclass

from agentigrid.exago_parsers.opflow_results import OPFLOWResult

_SOLVED = ("Optimal Solution Found", "Solved To Acceptable Level")
_LOCALLY_INFEASIBLE = ("Converged to a point of local infeasibility",
                       "Infeasible Problem Detected")
_ITERATION_LIMIT = ("Maximum Number of Iterations Exceeded", "Maximum Iterations Exceeded")


@dataclass
class SolverVerdict:
    verdict: str
    reason: str
    exit_message: str


def solver_verdict(result: OPFLOWResult, priced: bool = True) -> SolverVerdict:
    """Verdict for one run; ``priced`` is False when every cost curve is zero."""
    exit_message = result.last_exit_status or result.ipopt_exit_status
    if result.solver_error:
        return SolverVerdict("undetermined",
                             f"the output contains '{result.solver_error}': no answer",
                             exit_message)
    if not exit_message:
        return SolverVerdict("undetermined", "no solver exit message in the output", exit_message)
    if any(s in exit_message for s in _ITERATION_LIMIT):
        return SolverVerdict(
            "not found",
            f"feasible solution not found after "
            f"{result.last_num_iterations or result.num_iterations} iterations",
            exit_message)
    if any(s in exit_message for s in _LOCALLY_INFEASIBLE):
        return SolverVerdict("infeasible", "the solver reports local infeasibility", exit_message)
    if not any(s in exit_message for s in _SOLVED):
        return SolverVerdict("undetermined", "the solver stopped without a solution", exit_message)
    if priced and result.objective_value == 0:
        return SolverVerdict("undetermined", "objective 0 with priced generators", exit_message)
    detail = result.feasibility_detail or "feasible"
    return SolverVerdict(detail, f"solution found; feasibility_detail is {detail}", exit_message)


def format_solver_verdict_view(v: SolverVerdict, label: str) -> str:
    lines = [f"Solver verdict ({label}): {v.verdict.upper()}.",
             f"Reason: {v.reason}.",
             f"Last exit message: {v.exit_message or '(none)'}"]
    if v.verdict in ("undetermined", "not found"):
        lines.append("[No answer about the network: do not report it as feasible or infeasible.]")
    return "\n".join(lines) + "\n"
