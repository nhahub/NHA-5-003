from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from app.core.config import Settings
from app.core.storage import create_request, request_dir, validate_request_id
from app.graph.builder import build_graph
from app.graph.deps import OrchestratorDeps, default_deps
from app.graph.nodes import GraphNodes
from app.graph.result import failed_result
from app.graph.state import ProcessRequest, initial_state

logger = logging.getLogger(__name__)


class MasterOrchestrator:
    """The single entry point: every input type (image, text, sign_language) runs through the same graph."""

    def __init__(self, deps: OrchestratorDeps, backend: Optional[Any] = None) -> None:
        self.deps = deps
        self.settings: Settings = deps.settings
        self.graph = build_graph(GraphNodes(deps), backend)

    @classmethod
    def from_settings(cls, settings: Settings) -> "MasterOrchestrator":
        return cls(default_deps(settings))

    def run(self, request: ProcessRequest) -> Dict[str, Any]:
        """Execute the workflow; always returns a result dict (status completed / partial / failed)."""
        try:
            rid = validate_request_id(request.request_id) if request.request_id else create_request(self.settings)
            request_dir(self.settings, rid)
        except Exception:
            return failed_result(request.request_id, request.input_type, request.output_mode, "invalid_input",
                                 "validate_input")
        try:
            final = self.graph.invoke(initial_state(request, rid))
            result = final.get("result")
            if result:
                return result
        except Exception as exc:  # the graph itself failed: still return a structured, safe answer
            logger.exception("graph execution failed (%s)", type(exc).__name__)
        return failed_result(rid, request.input_type, request.output_mode, "internal_error", "orchestrator")
