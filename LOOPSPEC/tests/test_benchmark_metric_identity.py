"""Generation responses can beat their metric log; never pair by tail count."""
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest


@pytest.fixture
def benchmark():
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    return importlib.import_module("benchmark_q1_tree_memory")


def emit(row):
    return "[INFO] generation_metrics " + json.dumps(row) + "\n"


def test_request_identity_excludes_warmup_and_preserves_requested_order(benchmark, tmp_path):
    path = tmp_path / "server.log"
    path.write_text(emit(dict(request_id="warmup", decode_tokens=7))
        + emit(dict(request_id="b", decode_tokens=18))
        + emit(dict(request_id="a", decode_tokens=87)))
    assert [row["decode_tokens"] for row in benchmark.metrics_from_log(
        path, 2, request_ids=["a", "b"], timeout=0)] == [87, 18]


def test_missing_last_request_cannot_consume_warmup_even_when_count_is_sufficient(benchmark, tmp_path):
    path = tmp_path / "server.log"
    path.write_text(emit(dict(request_id="warmup", decode_tokens=7))
        + emit(dict(request_id="a", decode_tokens=18)))
    with pytest.raises(RuntimeError, match="missing.*b"):
        benchmark.metrics_from_log(path, 2, request_ids=["a", "b"], timeout=0)


def test_waits_for_matching_final_log_not_merely_http_response(benchmark, monkeypatch, tmp_path):
    path = tmp_path / "server.log"
    path.write_text(emit(dict(request_id="warmup", decode_tokens=7)))
    calls = []
    def publish(_):
        calls.append("wait")
        path.write_text(path.read_text() + emit(dict(request_id="a", decode_tokens=18)))
    monkeypatch.setattr(benchmark.time, "sleep", publish)
    assert benchmark.metrics_from_log(path, 1, request_ids=["a"], timeout=1)[0]["decode_tokens"] == 18
    assert calls == ["wait"]


def test_duplicate_metric_identity_fails_closed(benchmark, tmp_path):
    path = tmp_path / "server.log"
    row = emit(dict(request_id="a", decode_tokens=18))
    path.write_text(row + row)
    with pytest.raises(RuntimeError, match="duplicate"):
        benchmark.metrics_from_log(path, 1, request_ids=["a"], timeout=0)


def test_duplicate_expected_requests_are_not_valid(benchmark, tmp_path):
    with pytest.raises(ValueError, match="unique"):
        benchmark.metrics_from_log(tmp_path / "server.log", 2, request_ids=["a", "a"], timeout=0)


def test_partial_log_record_is_not_parsed_as_complete_metrics(benchmark, monkeypatch, tmp_path):
    path = tmp_path / "server.log"
    path.write_text('[INFO] generation_metrics {"request_id":"a","nested":{"x":1}')
    def finish(_):
        path.write_text(emit(dict(request_id="a", decode_tokens=18)))
    monkeypatch.setattr(benchmark.time, "sleep", finish)
    assert benchmark.metrics_from_log(path, 1, request_ids=["a"], timeout=1)[0]["decode_tokens"] == 18


def test_token_accounting_rejects_shifted_metrics(benchmark):
    records = [dict(request_id="a", completion_tokens=19, output_ids=list(range(19)))]
    with pytest.raises(RuntimeError, match="decode.*token"):
        benchmark.attach_metrics(records, [dict(request_id="a", decode_tokens=7)])
    benchmark.attach_metrics(records, [dict(request_id="a", decode_tokens=18)])
    assert records[0]["metrics"]["decode_tokens"] == 18


def test_attach_requires_matching_request_id_even_with_equal_token_counts(benchmark):
    with pytest.raises(RuntimeError, match="request.*identity"):
        benchmark.attach_metrics([dict(request_id="a", completion_tokens=19)],
            [dict(request_id="b", decode_tokens=18)])


def test_one_prefill_token_has_zero_decode_tokens(benchmark):
    records = [dict(request_id="a", completion_tokens=1, output_ids=[5])]
    benchmark.attach_metrics(records, [dict(request_id="a", decode_tokens=0)])
    assert records[0]["metrics"]["decode_tokens"] == 0


def test_logger_exports_optional_request_id_without_changing_old_contract():
    from sglang_recurrent.server.metrics import log_decode_metrics
    logs = []
    logger = NS(info=lambda fmt, *args: logs.append(fmt % args))
    log_decode_metrics(logger, 18, 1., request_id="abc")
    log_decode_metrics(logger, 18, 1.)
    first, legacy = [json.loads(line.split("generation_metrics ", 1)[1]) for line in logs]
    assert first["request_id"] == "abc" and "request_id" not in legacy
    assert {k:v for k,v in first.items() if k != "request_id"} == legacy
