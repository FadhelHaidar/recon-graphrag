"""Benchmark-only curated corpus for ``benchmark_latency.py``.

This module supplies a fixed multi-document benchmark workload for
``benchmark_latency.py``. It does NOT replace ``SYNTHETIC_PAGES`` for
integration smoke tests. Keep smoke tests on the compact synthetic corpus.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from recon_graphrag.models.graph import GraphDocument

# Conforms to SYNTHETIC_SCHEMA: Person, Organization, System, Incident, Mitigation.
BENCHMARK_DOCUMENTS: list[dict[str, Any]] = [
    {
        "pages": [
            {
                "text": (
                    "Meridian Cloud operates the Horizon Compute Cluster and the Core Billing Gateway.\n"
                    "Elena Vance serves as incident commander for Meridian Cloud across cloud operations.\n"
                    "The Core Billing Gateway depends on the Sentinel Telemetry Bus operated by Meridian Cloud.\n"
                    "Marcus Cole oversees capacity engineering for the Horizon Compute Cluster."
                ),
                "metadata": {"record_id": "bench-doc1-p01", "collection": "latency-benchmark"},
            },
            {
                "text": (
                    "The Sentinel Telemetry Bus monitors the Core Billing Gateway and the Atlas Clearing Engine "
                    "for Helios Financial.\n"
                    "On 2026-06-04, Sentinel Telemetry Bus detected the Meridian Latency Spike incident.\n"
                    "The Meridian Latency Spike affected the Horizon Compute Cluster and delayed regional invoicing.\n"
                    "elena vance coordinated triage across Meridian Cloud engineering teams."
                ),
                "metadata": {"record_id": "bench-doc1-p02", "collection": "latency-benchmark"},
            },
            {
                "text": (
                    "Marcus Cole investigated the Meridian Latency Spike after alert thresholds fired.\n"
                    "The root cause was an exhausted connection pool on the regional cache shard.\n"
                    "meridian cloud mitigated the Meridian Latency Spike with Pool Partition Rebalancing.\n"
                    "Elena Vance approved Pool Partition Rebalancing after canary verification."
                ),
                "metadata": {"record_id": "bench-doc1-p03", "collection": "latency-benchmark"},
            },
            {
                "text": (
                    "Horizon Compute Cluster depends on the Relay Backbone operated by Cobalt Telecom.\n"
                    "Cobalt Telecom operates the Edge Routing Fabric alongside the Relay Backbone.\n"
                    "Priya Nair works with Meridian Cloud and Helios Financial to audit shared telemetry links.\n"
                    "The Sentinel Telemetry Bus monitors the Edge Routing Fabric for packet loss."
                ),
                "metadata": {"record_id": "bench-doc1-p04", "collection": "latency-benchmark"},
            },
            {
                "text": (
                    "On 2026-06-11, the Sentinel Telemetry Bus detected the Shard Failover Flap incident.\n"
                    "The Shard Failover Flap affected the Core Billing Gateway and the Relay Backbone.\n"
                    "Elena Vance investigated the Shard Failover Flap; the root cause was a stale health-probe timeout.\n"
                    "Meridian Cloud mitigated the incident with Probe Interval Hardening, approved by Marcus Cole."
                ),
                "metadata": {"record_id": "bench-doc1-p05", "collection": "latency-benchmark"},
            },
        ],
        "metadata": {
            "source": "latency-benchmark-meridian",
            "collection": "latency-benchmark",
            "external_id": "latency-bench-doc-01",
        },
    },
    {
        "pages": [
            {
                "text": (
                    "Helios Financial operates the Atlas Clearing Engine and the Treasury Ledger Service.\n"
                    "David Park leads reliability engineering for Helios Financial.\n"
                    "The Atlas Clearing Engine depends on the Core Billing Gateway operated by Meridian Cloud.\n"
                    "Nadia Okafor maintains risk pipelines for the Treasury Ledger Service."
                ),
                "metadata": {"record_id": "bench-doc2-p01", "collection": "latency-benchmark"},
            },
            {
                "text": (
                    "Helios Financial operates the Fraud Scoring Grid, which monitors the Atlas Clearing Engine.\n"
                    "On 2026-06-18, the Fraud Scoring Grid detected the Settlement Drift incident.\n"
                    "The Settlement Drift affected the atlas clearing engine and the Treasury Ledger Service.\n"
                    "David Park investigated the Settlement Drift alongside Priya Nair."
                ),
                "metadata": {"record_id": "bench-doc2-p02", "collection": "latency-benchmark"},
            },
            {
                "text": (
                    "The root cause of the Settlement Drift was a clock skew on batch settlement workers.\n"
                    "helios financial mitigated the Settlement Drift with NTP Quorum Lock.\n"
                    "david park approved NTP Quorum Lock across primary settlement zones.\n"
                    "Treasury Ledger Service depends on the Horizon Compute Cluster for nightly reconciliation."
                ),
                "metadata": {"record_id": "bench-doc2-p03", "collection": "latency-benchmark"},
            },
            {
                "text": (
                    "The Fraud Scoring Grid monitors the Customs Portal operated by Vanguard Logistics.\n"
                    "On 2026-06-24, Fraud Scoring Grid detected the Token Replay Burst incident.\n"
                    "The Token Replay Burst affected the Treasury Ledger Service and the Edge Routing Fabric.\n"
                    "Nadia Okafor investigated the Token Replay Burst with Cobalt Telecom analysts."
                ),
                "metadata": {"record_id": "bench-doc2-p04", "collection": "latency-benchmark"},
            },
            {
                "text": (
                    "The root cause of the Token Replay Burst was a missed revocation sync across edge caches.\n"
                    "Helios Financial mitigated the Token Replay Burst with Ephemeral Session Pinning.\n"
                    "Priya Nair approved Ephemeral Session Pinning in coordination with Elena Vance.\n"
                    "Atlas Clearing Engine depends on the Relay Backbone for cross-region settlement."
                ),
                "metadata": {"record_id": "bench-doc2-p05", "collection": "latency-benchmark"},
            },
        ],
        "metadata": {
            "source": "latency-benchmark-helios",
            "collection": "latency-benchmark",
            "external_id": "latency-bench-doc-02",
        },
    },
    {
        "pages": [
            {
                "text": (
                    "Vanguard Logistics operates the Fleet Dispatch Platform and the Customs Portal.\n"
                    "Hannah Lindqvist directs platform security at Vanguard Logistics.\n"
                    "Tomas Herrera manages telemetry integration for the Fleet Dispatch Platform.\n"
                    "The Fleet Dispatch Platform depends on the Relay Backbone operated by Cobalt Telecom."
                ),
                "metadata": {"record_id": "bench-doc3-p01", "collection": "latency-benchmark"},
            },
            {
                "text": (
                    "Vanguard Logistics operates the Cold-Chain Telemetry Hub.\n"
                    "The Cold-Chain Telemetry Hub monitors the Fleet Dispatch Platform and the Customs Portal.\n"
                    "On 2026-07-02, the Cold-Chain Telemetry Hub detected the Manifest Sync Stall incident.\n"
                    "The Manifest Sync Stall affected the Customs Portal and delayed port clearances."
                ),
                "metadata": {"record_id": "bench-doc3-p02", "collection": "latency-benchmark"},
            },
            {
                "text": (
                    "Hannah Lindqvist investigated the Manifest Sync Stall across regional brokers.\n"
                    "The root cause was a schema mismatch in partner customs payloads.\n"
                    "vanguard logistics mitigated the Manifest Sync Stall with Strict Payload Normalization.\n"
                    "Tomas Herrera approved Strict Payload Normalization for production dispatchers."
                ),
                "metadata": {"record_id": "bench-doc3-p03", "collection": "latency-benchmark"},
            },
            {
                "text": (
                    "Customs Portal depends on the Atlas Clearing Engine for freight duty settlement.\n"
                    "Cold-Chain Telemetry Hub monitors the Horizon Compute Cluster during peak shipping runs.\n"
                    "On 2026-07-09, Cold-Chain Telemetry Hub detected the Sensor Ingestion Backlog incident.\n"
                    "The Sensor Ingestion Backlog affected the Fleet Dispatch Platform and the Horizon Compute Cluster."
                ),
                "metadata": {"record_id": "bench-doc3-p04", "collection": "latency-benchmark"},
            },
            {
                "text": (
                    "Tomas Herrera investigated the Sensor Ingestion Backlog with Marcus Cole.\n"
                    "The root cause was an unindexed partition key on high-volume route events.\n"
                    "Vanguard Logistics mitigated the incident with Partition Key Indexing.\n"
                    "hannah lindqvist approved Partition Key Indexing after replay benchmarks passed."
                ),
                "metadata": {"record_id": "bench-doc3-p05", "collection": "latency-benchmark"},
            },
        ],
        "metadata": {
            "source": "latency-benchmark-vanguard",
            "collection": "latency-benchmark",
            "external_id": "latency-bench-doc-03",
        },
    },
    {
        "pages": [
            {
                "text": (
                    "Cobalt Telecom operates the Relay Backbone, Edge Routing Fabric, and Transit Watchdog.\n"
                    "Omar Farooq leads network incident response at Cobalt Telecom.\n"
                    "Claire Bennett oversees core transport reliability for cobalt telecom.\n"
                    "Transit Watchdog monitors the Relay Backbone and the Edge Routing Fabric."
                ),
                "metadata": {"record_id": "bench-doc4-p01", "collection": "latency-benchmark"},
            },
            {
                "text": (
                    "Edge Routing Fabric depends on the Sentinel Telemetry Bus for anomaly alerts.\n"
                    "On 2026-07-15, Transit Watchdog detected the BGP Route Leak incident.\n"
                    "The BGP Route Leak affected the Relay Backbone and the Fleet Dispatch Platform.\n"
                    "Omar Farooq investigated the BGP Route Leak alongside Hannah Lindqvist."
                ),
                "metadata": {"record_id": "bench-doc4-p02", "collection": "latency-benchmark"},
            },
            {
                "text": (
                    "The root cause of the BGP Route Leak was a misconfigured peer prefix filter.\n"
                    "Cobalt Telecom mitigated the BGP Route Leak with RPKI Prefix Enforcement.\n"
                    "claire bennett approved RPKI Prefix Enforcement across every transit edge router.\n"
                    "Transit Watchdog monitors the Treasury Ledger Service gateway endpoints."
                ),
                "metadata": {"record_id": "bench-doc4-p03", "collection": "latency-benchmark"},
            },
            {
                "text": (
                    "On 2026-07-21, Transit Watchdog detected the Fiber Flap Cascade incident.\n"
                    "The Fiber Flap Cascade affected the Edge Routing Fabric and the Core Billing Gateway.\n"
                    "Claire Bennett investigated the Fiber Flap Cascade with Elena Vance and David Park.\n"
                    "The root cause was a damaged optical transceiver in the eastern metro ring."
                ),
                "metadata": {"record_id": "bench-doc4-p04", "collection": "latency-benchmark"},
            },
            {
                "text": (
                    "Cobalt Telecom mitigated the Fiber Flap Cascade with Optical Ring Failover.\n"
                    "Omar Farooq approved Optical Ring Failover across backup peering POPs.\n"
                    "The Relay Backbone depends on the Horizon Compute Cluster for route analytics.\n"
                    "Priya Nair reviewed cross-provider mitigations across Meridian Cloud and Cobalt Telecom."
                ),
                "metadata": {"record_id": "bench-doc4-p05", "collection": "latency-benchmark"},
            },
        ],
        "metadata": {
            "source": "latency-benchmark-cobalt",
            "collection": "latency-benchmark",
            "external_id": "latency-bench-doc-04",
        },
    },
]


def build_latency_corpus() -> list[dict[str, Any]]:
    """Return a deep copy of the curated multi-document benchmark corpus."""
    return copy.deepcopy(BENCHMARK_DOCUMENTS)


def rescope_graph_document(graph_document: GraphDocument, graph_name: str) -> GraphDocument:
    """Return a deep copy with ``graph_name`` rewritten on every record."""
    scoped = copy.deepcopy(graph_document)
    scoped.document.graph_name = graph_name
    for collection in (
        scoped.chunks,
        scoped.entities,
        scoped.relationships,
        scoped.evidence_links,
        scoped.claims,
    ):
        for record in collection:
            record.graph_name = graph_name
    return scoped


def default_queries_for_corpus(*, artifact: Path | None = None) -> dict[str, str]:
    """Return default local, global, and DRIFT queries for the selected corpus."""
    if artifact is not None:
        name = Path(artifact).name.lower()
        if "movie" in name:
            return {
                "local": "Which actors and directors are connected to the main films?",
                "global": "What are the main themes and relationships across the movies?",
                "drift": "How do the main actors connect to the studios and films?",
            }
        return {
            "local": "What are the main entities and how do they relate?",
            "global": "What are the main themes across the graph?",
            "drift": "How do the main entities connect to each other?",
        }

    return {
        "local": "Who investigated the Meridian Latency Spike and BGP Route Leak incidents, and what mitigated them?",
        "global": "Which organizations, systems, and mitigations appear across the cross-provider incidents?",
        "drift": "How does the Atlas Clearing Engine connect to the Relay Backbone and Core Billing Gateway?",
    }


__all__ = [
    "BENCHMARK_DOCUMENTS",
    "build_latency_corpus",
    "default_queries_for_corpus",
    "rescope_graph_document",
]
