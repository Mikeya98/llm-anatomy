# -*- coding: utf-8 -*-
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_anatomy.profile import _past_zero_shape, parse_ort_profile  # noqa: E402


def test_past_zero_shape_symbolic():
    assert _past_zero_shape(["batch_size", 2, "past_sequence_length", 128]) == [1, 2, 0, 128]


def test_past_zero_shape_static():
    assert _past_zero_shape([1, 2, 7, 64]) == [1, 2, 0, 64]


def test_parse_ort_profile(tmp_path):
    events = [
        {"cat": "Node", "name": "MatMul_1", "dur": 120, "args": {"op_name": "MatMul", "provider": "CPUExecutionProvider"}},
        {"cat": "Node", "name": "MatMul_2", "dur": 80, "args": {"op_name": "MatMul", "provider": "CPUExecutionProvider"}},
        {"cat": "Node", "name": "Cast_1", "dur": 300, "args": {"op_name": "Cast", "provider": "CPUExecutionProvider"}},
        {"cat": "Session", "name": "session", "dur": 999},
    ]
    p = tmp_path / "prof.json"
    p.write_text(json.dumps(events), encoding="utf-8")
    rows = parse_ort_profile(str(p), top_n=5)
    assert rows[0]["op"] == "Cast"
    assert rows[0]["total_us"] == 300
    assert rows[1]["op"] == "MatMul"
    assert rows[1]["count"] == 2
    assert rows[1]["total_us"] == 200
