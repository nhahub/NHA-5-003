"""Checks the TEST DOUBLE itself (not LangGraph), so that results obtained with it can be trusted."""
import operator
import unittest
from typing import Annotated, List, TypedDict

from tests.fake_langgraph import BACKEND, END, START, GraphRecursionError, InvalidUpdateError


class S(TypedDict, total=False):
    n: int
    log: Annotated[List[str], operator.add]


def build(**extra):
    g = BACKEND.StateGraph(S)
    g.add_node("a", lambda s: {"n": 1, "log": ["a"]})
    g.add_node("b", lambda s: {"n": s["n"] + 1, "log": ["b"]})
    g.add_node("c", lambda s: {"log": ["c"]})
    g.add_edge(START, "a")
    g.add_conditional_edges("a", lambda s: "go_b" if s.get("n") == 1 else "go_c", {"go_b": "b", "go_c": "c"})
    g.add_edge("b", "c")
    g.add_edge("c", END)
    return g


class FakeLangGraphTests(unittest.TestCase):
    def test_reducers_conditional_edges_and_overwrite(self):
        out = build().compile().invoke({"log": ["start"]})
        self.assertEqual((out["n"], out["log"]), (2, ["start", "a", "b", "c"]))

    def test_undeclared_state_key_is_rejected_like_langgraph(self):
        g = BACKEND.StateGraph(S)
        g.add_node("a", lambda s: {"oops": 1})
        g.add_edge(START, "a")
        g.add_edge("a", END)
        with self.assertRaises(InvalidUpdateError):
            g.compile().invoke({})

    def test_compile_validates_structure(self):
        g = BACKEND.StateGraph(S)
        g.add_node("a", lambda s: {})
        with self.assertRaises(ValueError):  # no entrypoint
            g.compile()
        g.add_edge(START, "ghost")
        with self.assertRaises(ValueError):  # unknown target
            g.compile()
        g2 = BACKEND.StateGraph(S)
        g2.add_node("a", lambda s: {})
        g2.add_node("orphan", lambda s: {})
        g2.add_edge(START, "a")
        g2.add_edge("a", END)
        with self.assertRaises(ValueError):  # node without outgoing edge
            g2.compile()

    def test_node_name_equal_to_a_state_key_is_rejected(self):
        g = BACKEND.StateGraph(S)
        with self.assertRaises(ValueError):
            g.add_node("log", lambda s: {})

    def test_project_graph_has_no_node_name_that_collides_with_a_state_key(self):
        from app.graph.nodes import NODE_ORDER
        from app.graph.state import GraphState
        import typing
        self.assertEqual(set(NODE_ORDER) & set(typing.get_type_hints(GraphState, include_extras=True)), set())

    def test_recursion_limit(self):
        g = BACKEND.StateGraph(S)
        g.add_node("a", lambda s: {})
        g.add_edge(START, "a")
        g.add_edge("a", "a")
        with self.assertRaises(GraphRecursionError):
            g.compile().invoke({})


if __name__ == "__main__":
    unittest.main()
