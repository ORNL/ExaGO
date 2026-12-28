"""What every EMT backend (ParaEMT, GridKit EMT, DPsim) shares in AgentiGrid.

* ``events``  one way to ask for a study: run length and events by bus and generator
               numbers, never by a tool's own array positions or device names;
* ``results`` one way to hold what came back (bus voltage magnitudes and machine speeds
               over time, in pu) and the metrics computed from it, the same for every tool.

Each backend's engine turns a study into its own input files, and its parser turns its
output files into an ``EmtResult``. A request a backend cannot do is reported as SKIPPED
with the reason; it is never replaced by another event.
"""

from agentigrid.emt.events import EmtEvent, EmtStudy, StudyError, parse_studies
from agentigrid.emt.results import EmtResult, metrics, metrics_text, space_vector_magnitude

__all__ = ["EmtEvent", "EmtStudy", "StudyError", "parse_studies",
           "EmtResult", "metrics", "metrics_text", "space_vector_magnitude"]
