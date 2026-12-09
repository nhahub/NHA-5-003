"""Wires the nodes into a LangGraph StateGraph. Uses only the long-stable core API:
StateGraph(schema), add_node, add_edge, add_conditional_edges, compile().invoke(). LangGraph is imported lazily
so the rest of the project (and the unit tests) work without it installed.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional

from app.core.errors import ConfigurationError
from app.graph.nodes import (GraphNodes, route_after_ocr, route_after_plan, route_after_transcribe,
                             route_after_translate, route_after_validate)
from app.graph.state import GraphState


def load_backend() -> Any:
    """The real LangGraph primitives (raises a clear error when langgraph is not installed)."""
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:
        raise ConfigurationError("langgraph is not installed", code="langgraph_missing") from exc
    return SimpleNamespace(StateGraph=StateGraph, START=START, END=END)


def build_graph(nodes: GraphNodes, backend: Optional[Any] = None):
    b = backend or load_backend()
    g = b.StateGraph(GraphState)
    for name, fn in nodes.registry().items():
        g.add_node(name, fn)

    g.add_edge(b.START, "validate_input")
    g.add_conditional_edges("validate_input", route_after_validate,
                            {"assemble_output": "assemble_output", "run_ocr": "run_ocr",
                             "transcribe_audio": "transcribe_audio", "detect_language": "detect_language"})
    g.add_conditional_edges("transcribe_audio", route_after_transcribe,
                            {"assemble_output": "assemble_output", "detect_language": "detect_language"})
    g.add_conditional_edges("run_ocr", route_after_ocr,
                            {"assemble_output": "assemble_output", "reconstruct": "reconstruct"})
    g.add_edge("reconstruct", "validate_text")
    g.add_edge("validate_text", "detect_language")
    g.add_edge("detect_language", "plan_tasks")
    g.add_conditional_edges("plan_tasks", route_after_plan,
                            {"translate": "translate", "speak": "speak", "assemble_output": "assemble_output"})
    g.add_conditional_edges("translate", route_after_translate,
                            {"speak": "speak", "assemble_output": "assemble_output"})
    g.add_edge("speak", "assemble_output")
    g.add_edge("assemble_output", b.END)
    return g.compile()
