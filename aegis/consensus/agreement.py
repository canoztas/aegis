"""Disagreement analytics: how much of the panel stands behind each finding.

Consensus strategies answer "what do we keep?". This module answers the
question that comes before it: "where did the models split?". It clusters the
raw per-model findings (same clustering the consensus engine uses) and reports,
for each cluster, which models reported it, which stayed silent, and whether
the active strategy kept or dropped it — so a contested finding gets a human's
attention instead of being silently voted away.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from aegis.consensus.engine import ConsensusEngine
from aegis.data_models import Finding

# Agreement at or above this is "unanimous" only when every panel model agrees;
# everything strictly between single-source and unanimous is "contested".
STATUS_UNANIMOUS = "unanimous"
STATUS_CONTESTED = "contested"
STATUS_SINGLE = "single_source"

_SEVERITY_RANK = {"critical": 4, "high": 3, "medium": 2, "low": 1, "info": 0}


def _ordered_panel(
    per_model_findings: Dict[str, List[Finding]], panel: Optional[Sequence[str]]
) -> List[str]:
    """Panel = every model that ran, including ones that reported nothing.

    A model that scanned the code and stayed silent is a dissenting vote, so it
    must be counted; ``per_model_findings`` alone can miss it (rows are only
    stored for models that produced findings).
    """
    ordered: List[str] = []
    for model_id in list(panel or []) + list(per_model_findings.keys()):
        if model_id and model_id not in ordered:
            ordered.append(model_id)
    return ordered


def _kept_by_consensus(
    engine: ConsensusEngine, cluster_finding: Finding, consensus: List[Finding]
) -> bool:
    """Whether the active strategy's output still contains this cluster.

    Matched on file + overlapping lines. CWE is deliberately not required: a
    judge model may relabel the weakness while keeping the same location.
    """
    for kept in consensus:
        if kept.file != cluster_finding.file:
            continue
        if engine._line_ranges_overlap(
            kept.start_line, kept.end_line,
            cluster_finding.start_line, cluster_finding.end_line,
        ):
            return True
    return False


def compute_agreement(
    per_model_findings: Dict[str, List[Finding]],
    consensus_findings: Optional[List[Finding]] = None,
    panel: Optional[Sequence[str]] = None,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Build the disagreement report for one scan.

    Returns a JSON-serialisable dict::

        {
          "panel": [model ids],
          "panel_size": n,
          "clusters": [ {finding fields, supporters, dissenters, agreement,
                         status, in_consensus, kept_by}, ... ],
          "summary": {total, unanimous, contested, single_source,
                      dropped_by_strategy, mean_agreement},
          "pairwise": {model_a: {model_b: jaccard}},
          "what_if": {"union": n, "majority_vote": n, "weighted_vote": n},
        }

    ``kept_by`` / ``what_if`` replay the vote-based strategies over the same
    raw findings, so one scan shows what each strategy would have kept without
    re-running any model. (Judge and cascade call models, so they are not
    replayed here.)
    """
    consensus_findings = consensus_findings or []
    models = _ordered_panel(per_model_findings, panel)
    panel_size = len(models)
    engine = ConsensusEngine()
    weights = weights or {}
    # Mirror ConsensusEngine: weights default to 1.0, threshold is a strict
    # majority of the weight of every model that ran.
    total_weight = sum(weights.get(m, 1.0) for m in models)

    tagged = [
        (finding, model_id)
        for model_id, findings in per_model_findings.items()
        for finding in findings
    ]

    clusters: List[Dict[str, Any]] = []
    model_cluster_sets: Dict[str, set] = {m: set() for m in models}

    for idx, cluster in enumerate(engine._cluster_findings(tagged)):
        merged = engine._merge_cluster(cluster)
        supporters = [m for m in models if m in set(merged.contributing_models)]
        dissenters = [m for m in models if m not in supporters]
        agreement = (len(supporters) / panel_size) if panel_size else 0.0

        if panel_size > 1 and len(supporters) == panel_size:
            status = STATUS_UNANIMOUS
        elif len(supporters) <= 1:
            status = STATUS_SINGLE
        else:
            status = STATUS_CONTESTED

        # Severity can differ per model; report the highest any supporter gave.
        severity = max(
            (f.severity for f, _ in cluster),
            key=lambda s: _SEVERITY_RANK.get(str(s).lower(), 0),
        )
        per_model_confidence = {}
        for finding, model_id in cluster:
            prev = per_model_confidence.get(model_id, 0.0)
            per_model_confidence[model_id] = max(prev, float(finding.confidence or 0.0))

        for model_id in supporters:
            model_cluster_sets[model_id].add(idx)

        clusters.append({
            "id": idx,
            "name": merged.name,
            "cwe": merged.cwe,
            "severity": severity,
            "file": merged.file,
            "start_line": merged.start_line,
            "end_line": merged.end_line,
            "message": merged.message,
            "supporters": supporters,
            "dissenters": dissenters,
            "confidence_by_model": per_model_confidence,
            "agreement": round(agreement, 4),
            "status": status,
            "in_consensus": _kept_by_consensus(engine, merged, consensus_findings),
            "kept_by": {
                "union": True,
                "majority_vote": len(supporters) >= 2 or panel_size == 1,
                "weighted_vote": panel_size == 1 or (
                    sum(weights.get(m, 1.0) for m in supporters) > total_weight / 2
                ),
            },
        })

    # Most contested first: the middle of the agreement range is where a human
    # is most useful, so sort by distance from 0.5, then by severity.
    clusters.sort(
        key=lambda c: (
            abs(c["agreement"] - 0.5),
            -_SEVERITY_RANK.get(str(c["severity"]).lower(), 0),
            c["file"],
            c["start_line"],
        )
    )

    pairwise: Dict[str, Dict[str, float]] = {}
    for a in models:
        pairwise[a] = {}
        for b in models:
            if a == b:
                continue
            union = model_cluster_sets[a] | model_cluster_sets[b]
            inter = model_cluster_sets[a] & model_cluster_sets[b]
            pairwise[a][b] = round(len(inter) / len(union), 4) if union else 1.0

    total = len(clusters)
    summary = {
        "total": total,
        "unanimous": sum(1 for c in clusters if c["status"] == STATUS_UNANIMOUS),
        "contested": sum(1 for c in clusters if c["status"] == STATUS_CONTESTED),
        "single_source": sum(1 for c in clusters if c["status"] == STATUS_SINGLE),
        "dropped_by_strategy": sum(1 for c in clusters if not c["in_consensus"]),
        "mean_agreement": round(
            sum(c["agreement"] for c in clusters) / total, 4
        ) if total else 0.0,
    }

    return {
        "panel": models,
        "panel_size": panel_size,
        "clusters": clusters,
        "summary": summary,
        "pairwise": pairwise,
        "what_if": {
            name: sum(1 for c in clusters if c["kept_by"][name])
            for name in ("union", "majority_vote", "weighted_vote")
        },
    }


def annotate_consensus(
    consensus_findings: List[Finding], report: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Return consensus findings as dicts, each carrying its agreement data.

    Also backfills ``contributing_models`` for strategies that lose attribution
    (the judge returns fresh findings with no model list).
    """
    engine = ConsensusEngine()
    annotated: List[Dict[str, Any]] = []
    for finding in consensus_findings:
        data = finding.to_dict()
        best = None
        for cluster in report.get("clusters", []):
            if cluster["file"] != finding.file:
                continue
            if not engine._line_ranges_overlap(
                finding.start_line, finding.end_line,
                cluster["start_line"], cluster["end_line"],
            ):
                continue
            same_cwe = engine._normalize_cwe(cluster["cwe"]) == engine._normalize_cwe(finding.cwe)
            if best is None or (same_cwe and not best[1]) or (
                same_cwe == best[1] and len(cluster["supporters"]) > len(best[0]["supporters"])
            ):
                best = (cluster, same_cwe)
        if best is not None:
            cluster = best[0]
            data["agreement"] = {
                "score": cluster["agreement"],
                "status": cluster["status"],
                "supporters": cluster["supporters"],
                "dissenters": cluster["dissenters"],
                "panel_size": report.get("panel_size", 0),
            }
            if not data.get("contributing_models"):
                data["contributing_models"] = list(cluster["supporters"])
        annotated.append(data)
    return annotated
