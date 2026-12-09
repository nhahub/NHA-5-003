"""TEST-ONLY stand-in for the small part of the LangGraph API that app/graph/builder.py uses.

NOT LangGraph. It exists because LangGraph cannot be installed in the offline development sandbox. It mimics the
documented semantics that matter for our graph: TypedDict state with Annotated reducers, partial node updates,
rejection of updates to undeclared keys, conditional edges with a path map, graph validation at compile time and
a recursion limit. The identical workflow tests also run against the REAL package when it is installed
(tests/test_graph_workflows.py: RealLangGraphWorkflowTests).
"""
from __future__ import annotations

import typing
from types import SimpleNamespace

START = "__start__"
END = "__end__"
RECURSION_LIMIT = 25


class InvalidUpdateError(Exception):
    pass


class GraphRecursionError(RecursionError):
    pass


class StateGraph:
    def __init__(self, schema):
        hints = typing.get_type_hints(schema, include_extras=True)
        self.keys = set(hints)
        self.reducers = {}
        for key, hint in hints.items():
            for meta in getattr(hint, "__metadata__", ()):
                if callable(meta):
                    self.reducers[key] = meta
        self.nodes, self.edges, self.conditional = {}, {}, {}

    def add_node(self, name, fn):
        if name in self.nodes or name in (START, END):
            raise ValueError(f"invalid or duplicate node name: {name}")
        if name in self.keys:  # LangGraph rejects node names that equal a state key (rule recalled, unverified here)
            raise ValueError(f"'{name}' is already being used as a state key")
        self.nodes[name] = fn

    def add_edge(self, start, end):
        self.edges[start] = end

    def add_conditional_edges(self, source, path, path_map=None):
        self.conditional[source] = (path, path_map)

    def compile(self):
        if START not in self.edges:
            raise ValueError("graph has no entrypoint")
        targets = set(self.edges.values()) | {t for _, m in self.conditional.values() for t in (m or {}).values()}
        for t in targets - {END}:
            if t not in self.nodes:
                raise ValueError(f"edge targets unknown node: {t}")
        for name in self.nodes:
            if name not in self.edges and name not in self.conditional:
                raise ValueError(f"node {name} has no outgoing edge")
        return _Compiled(self)


class _Compiled:
    def __init__(self, graph):
        self.g = graph

    def invoke(self, state, config=None):
        g = self.g
        state = dict(state)
        current = g.edges[START]
        for _ in range(RECURSION_LIMIT):
            if current == END:
                return state
            update = g.nodes[current](dict(state)) or {}
            for key, value in update.items():
                if key not in g.keys:
                    raise InvalidUpdateError(f"node {current} returned undeclared key {key!r}")
                state[key] = g.reducers[key](state.get(key, []), value) if key in g.reducers else value
            if current in g.conditional:
                path, path_map = g.conditional[current]
                chosen = path(dict(state))
                current = path_map[chosen] if path_map is not None else chosen
            else:
                current = g.edges[current]
        raise GraphRecursionError("recursion limit reached")


BACKEND = SimpleNamespace(StateGraph=StateGraph, START=START, END=END)
