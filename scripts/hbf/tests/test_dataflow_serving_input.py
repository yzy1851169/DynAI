import json
from pathlib import Path
import shutil
import subprocess

import pytest

from dataflow_serving_input import read_requests


def test_request_order_and_context_filter(tmp_path):
    path = tmp_path / "requests.jsonl"
    requests = [
        dict(arrival_time_ns=tick, input_toks=prompt, output_toks=2)
        for tick, prompt in ((10, 3), (1, 4), (1, 6), (5, 7))
    ]
    path.write_text("\n".join(map(json.dumps, requests)))
    accepted, excluded = read_requests(path, 8)
    assert accepted == [requests[1], requests[2], requests[0]]
    assert excluded == 1


def test_request_validation_identifies_input_line(tmp_path):
    path = tmp_path / "requests.jsonl"
    path.write_text('\n{"arrival_time_ns":0,"input_toks":true,"output_toks":1}\n')
    with pytest.raises(ValueError, match=r"requests.jsonl:2: input_toks"):
        read_requests(path, 8)



@pytest.mark.skipif(shutil.which("g++") is None, reason="native scheduler requires g++")
def test_native_serving_scheduler(tmp_path):
    source = Path(__file__).resolve().parents[1] / "cpp" / "test_dataflow_serving_scheduler.cc"
    astra = source.resolve().parents[3] / "astra-sim-alibabacloud"
    binary = tmp_path / "serving_scheduler"
    subprocess.run(
        ["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(astra),
         str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
