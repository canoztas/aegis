"""Tests for disagreement analytics (aegis.consensus.agreement)."""
from aegis.consensus.agreement import annotate_consensus, compute_agreement
from aegis.consensus.engine import ConsensusEngine
from aegis.data_models import Finding, ModelResponse, ScanResult
from aegis.exports import export_sarif


def _f(cwe, file, start, end=None, sev="high", conf=0.8, name="issue"):
    return Finding(
        name=name, severity=sev, cwe=cwe, file=file, start_line=start,
        end_line=end or start, message=f"{name} at {file}:{start}",
        confidence=conf, fingerprint=f"{cwe}-{file}-{start}",
    )


def _panel():
    # a, b, c all report the SQLi; a+b report the SSRF; only c reports the XSS.
    # d ran and reported nothing at all.
    return {
        "a": [_f("CWE-89", "app.py", 10), _f("CWE-918", "net.py", 40)],
        "b": [_f("CWE-089", "app.py", 12), _f("CWE-918", "net.py", 42, sev="critical")],
        "c": [_f("CWE-89", "app.py", 11), _f("CWE-79", "view.py", 5, sev="low")],
    }


def test_silent_model_counts_as_dissent():
    report = compute_agreement(_panel(), panel=["a", "b", "c", "d"])
    assert report["panel"] == ["a", "b", "c", "d"]
    assert report["panel_size"] == 4
    sqli = next(c for c in report["clusters"] if c["file"] == "app.py")
    assert sqli["supporters"] == ["a", "b", "c"]
    assert sqli["dissenters"] == ["d"]
    assert sqli["agreement"] == 0.75
    assert sqli["status"] == "contested"


def test_statuses_and_summary():
    report = compute_agreement(_panel())
    by_file = {c["file"]: c for c in report["clusters"]}
    assert by_file["app.py"]["status"] == "unanimous"
    assert by_file["net.py"]["status"] == "contested"
    assert by_file["net.py"]["severity"] == "critical"  # highest any model gave
    assert by_file["view.py"]["status"] == "single_source"
    assert report["summary"] == {
        "total": 3, "unanimous": 1, "contested": 1, "single_source": 1,
        "dropped_by_strategy": 3, "mean_agreement": round((1 + 2 / 3 + 1 / 3) / 3, 4),
    }
    # Most contested cluster is listed first.
    assert report["clusters"][0]["file"] in ("net.py", "view.py")


def test_in_consensus_tracks_strategy_output():
    per_model = _panel()
    responses = [ModelResponse(model_id=m, findings=f) for m, f in per_model.items()]
    kept = ConsensusEngine().merge(responses, strategy="majority_vote")
    report = compute_agreement(per_model, kept)
    by_file = {c["file"]: c for c in report["clusters"]}
    assert by_file["app.py"]["in_consensus"] is True
    assert by_file["net.py"]["in_consensus"] is True
    assert by_file["view.py"]["in_consensus"] is False  # voted away, still surfaced
    assert report["summary"]["dropped_by_strategy"] == 1


def test_pairwise_overlap():
    report = compute_agreement(_panel())
    assert report["pairwise"]["a"]["b"] == 1.0
    assert report["pairwise"]["a"]["c"] == round(1 / 3, 4)


def test_annotate_backfills_models_for_judge_output():
    per_model = _panel()
    # A judge returns a fresh finding with no attribution and a relabelled CWE.
    judged = [_f("CWE-564", "app.py", 11)]
    report = compute_agreement(per_model, judged, panel=["a", "b", "c", "d"])
    data = annotate_consensus(judged, report)[0]
    assert data["contributing_models"] == ["a", "b", "c"]
    assert data["agreement"]["score"] == 0.75
    assert data["agreement"]["dissenters"] == ["d"]


def test_empty_scan():
    report = compute_agreement({}, [], panel=["a", "b"])
    assert report["clusters"] == []
    assert report["summary"]["total"] == 0
    assert report["summary"]["mean_agreement"] == 0.0


def test_sarif_carries_agreement():
    per_model = _panel()
    responses = [ModelResponse(model_id=m, findings=f) for m, f in per_model.items()]
    kept = ConsensusEngine().merge(responses, strategy="union")
    scan = ScanResult(scan_id="s", consensus_findings=kept,
                      per_model_findings=per_model, scan_metadata={})
    sarif = export_sarif(scan, agreement=compute_agreement(per_model, kept))
    results = sarif["runs"][0]["results"]
    sqli = next(r for r in results if "app.py" in r["locations"][0]["physicalLocation"]["artifactLocation"]["uri"])
    assert sqli["properties"]["agreementScore"] == 1.0
    assert sqli["properties"]["contributingModels"] == ["a", "b", "c"]
    # Plain export (no report) still works.
    assert export_sarif(scan)["runs"][0]["results"]


def test_what_if_matches_engine_strategies():
    """The replayed vote strategies must agree with the real consensus engine."""
    per_model = _panel()
    per_model["d"] = []
    responses = [ModelResponse(model_id=m, findings=f) for m, f in per_model.items()]
    report = compute_agreement(per_model, panel=["a", "b", "c", "d"])
    engine = ConsensusEngine()
    for strategy in ("union", "majority_vote", "weighted_vote"):
        assert report["what_if"][strategy] == len(engine.merge(responses, strategy=strategy)), strategy
    # 4-model panel: SQLi 3/4 clears a strict majority, SSRF 2/4 does not.
    by_file = {c["file"]: c["kept_by"] for c in report["clusters"]}
    assert by_file["app.py"] == {"union": True, "majority_vote": True, "weighted_vote": True}
    assert by_file["net.py"] == {"union": True, "majority_vote": True, "weighted_vote": False}
    assert by_file["view.py"] == {"union": True, "majority_vote": False, "weighted_vote": False}


def test_what_if_honours_weights():
    per_model = _panel()
    responses = [ModelResponse(model_id=m, findings=f) for m, f in per_model.items()]
    weights = {"a": 0.2, "b": 0.2, "c": 3.0}
    report = compute_agreement(per_model, weights=weights)
    kept = ConsensusEngine().merge(responses, strategy="weighted_vote", weights=weights)
    assert report["what_if"]["weighted_vote"] == len(kept)
    by_file = {c["file"]: c["kept_by"]["weighted_vote"] for c in report["clusters"]}
    assert by_file == {"app.py": True, "net.py": False, "view.py": True}
