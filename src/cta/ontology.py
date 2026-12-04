"""RDF semantic layer (rdflib) over the precomputed results.

Classes: Host (EC2Instance, RDSInstance, LoadBalancer, AutoScalingGroup), Metric,
TimeSeries, LabeledWindow, AnomalyEvent, Forecast, CapacityEstimate.
The T-box (schema) is built by `build_ontology()`; the A-box by `populate(graph, db)`.
"""

from __future__ import annotations

import re
from pathlib import Path

from rdflib import RDF, RDFS, XSD, Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL

from .db import Database

CTA = Namespace("https://example.org/cta#")
RES = Namespace("https://example.org/cta/resource/")

SERVICE_CLASS = {
    "EC2": "EC2Instance",
    "RDS": "RDSInstance",
    "ELB": "LoadBalancer",
    "ASG": "AutoScalingGroup",
}
METRIC_CLASS = {
    "cpu_utilization": "CpuUtilization",
    "network_in": "NetworkIn",
    "disk_write_bytes": "DiskWriteBytes",
    "request_count": "RequestCount",
    "asg_metric": "AutoScalingMetric",
}

PREFIXES = f"""PREFIX cta: <{CTA}>
PREFIX rdfs: <{RDFS}>
PREFIX rdf: <{RDF}>
PREFIX xsd: <{XSD}>
"""


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(text))


def build_ontology() -> Graph:
    g = Graph()
    g.bind("cta", CTA)
    g.bind("res", RES)
    g.bind("owl", OWL)
    g.add((URIRef(str(CTA).rstrip("#")), RDF.type, OWL.Ontology))
    classes = {
        "Host": "A monitored compute or database resource.",
        "EC2Instance": "A virtual machine host.",
        "RDSInstance": "A managed database host.",
        "LoadBalancer": "A load balancer.",
        "AutoScalingGroup": "A group of hosts that scales together.",
        "Metric": "A kind of measurement (e.g. CPU utilisation).",
        "CpuUtilization": "CPU utilisation in percent.",
        "NetworkIn": "Inbound network bytes.",
        "DiskWriteBytes": "Bytes written to disk.",
        "RequestCount": "Requests handled.",
        "AutoScalingMetric": "A metric of an auto scaling group.",
        "TimeSeries": "A regular sequence of measurements of one metric on one host.",
        "LabeledWindow": "A human-labeled anomaly window from the benchmark.",
        "AnomalyEvent": "A detected anomalous interval, produced by a detection method.",
        "Forecast": "A holdout forecast evaluation of one method on one time series.",
        "CapacityEstimate": "A capacity sizing / time-to-threshold result for one time series.",
    }
    for name, comment in classes.items():
        g.add((CTA[name], RDF.type, OWL.Class))
        g.add((CTA[name], RDFS.label, Literal(name)))
        g.add((CTA[name], RDFS.comment, Literal(comment)))
    for sub in ("EC2Instance", "RDSInstance", "LoadBalancer", "AutoScalingGroup"):
        g.add((CTA[sub], RDFS.subClassOf, CTA.Host))
    for sub in ("CpuUtilization", "NetworkIn", "DiskWriteBytes", "RequestCount", "AutoScalingMetric"):
        g.add((CTA[sub], RDFS.subClassOf, CTA.Metric))

    obj_props = {
        "observedOn": ("TimeSeries", "Host"),
        "measures": ("TimeSeries", "Metric"),
        "hasWindow": ("TimeSeries", "LabeledWindow"),
        "detectedIn": ("AnomalyEvent", "TimeSeries"),
        "matchesWindow": ("AnomalyEvent", "LabeledWindow"),
        "forecastFor": ("Forecast", "TimeSeries"),
        "estimateFor": ("CapacityEstimate", "TimeSeries"),
    }
    for name, (dom, rng) in obj_props.items():
        g.add((CTA[name], RDF.type, OWL.ObjectProperty))
        g.add((CTA[name], RDFS.domain, CTA[dom]))
        g.add((CTA[name], RDFS.range, CTA[rng]))
    data_props = {
        "seriesId": ("TimeSeries", XSD.string),
        "unit": ("Metric", XSD.string),
        "startTime": (None, XSD.dateTime),
        "endTime": (None, XSD.dateTime),
        "method": (None, XSD.string),
        "peakScore": ("AnomalyEvent", XSD.double),
        "isFalsePositive": ("AnomalyEvent", XSD.boolean),
        "mae": ("Forecast", XSD.double),
        "mase": ("Forecast", XSD.double),
        "isBestForecaster": ("Forecast", XSD.boolean),
        "status": ("CapacityEstimate", XSD.string),
        "daysToThreshold": ("CapacityEstimate", XSD.double),
        "daysPessimistic": ("CapacityEstimate", XSD.double),
        "daysOptimistic": ("CapacityEstimate", XSD.double),
        "sizingFactor30d": ("CapacityEstimate", XSD.double),
        "fittedLevel": ("CapacityEstimate", XSD.double),
        "lastDailyP95": ("CapacityEstimate", XSD.double),
        "slopePerDay": ("CapacityEstimate", XSD.double),
    }
    for name, (dom, rng) in data_props.items():
        g.add((CTA[name], RDF.type, OWL.DatatypeProperty))
        if dom:
            g.add((CTA[name], RDFS.domain, CTA[dom]))
        g.add((CTA[name], RDFS.range, rng))
    return g


def _lit(v, dt):
    return Literal(v, datatype=dt)


def populate(g: Graph, db: Database) -> Graph:
    """Add instances from the results store (SQLite or PostgreSQL)."""
    q = db.query
    for r in q("SELECT * FROM series"):
        ts_ = RES[f"ts/{slug(r['series_id'])}"]
        host = RES[f"host/{slug(r['service'])}_{slug(r['host'])}"]
        metric = RES[f"metric/{slug(r['metric'])}"]
        g.add((host, RDF.type, CTA[SERVICE_CLASS.get(r["service"], "Host")]))
        g.add((host, RDFS.label, Literal(f"{r['service']} {r['host']}")))
        g.add((metric, RDF.type, CTA[METRIC_CLASS.get(r["metric"], "Metric")]))
        g.add((metric, CTA.unit, Literal(r["unit"])))
        g.add((ts_, RDF.type, CTA.TimeSeries))
        g.add((ts_, CTA.seriesId, Literal(r["series_id"])))
        g.add((ts_, CTA.observedOn, host))
        g.add((ts_, CTA.measures, metric))
        g.add((ts_, CTA.startTime, _lit(r["start_ts"], XSD.dateTime)))
        g.add((ts_, CTA.endTime, _lit(r["end_ts"], XSD.dateTime)))
    for r in q("SELECT * FROM label_windows"):
        w = RES[f"window/{r['window_id']}"]
        g.add((w, RDF.type, CTA.LabeledWindow))
        g.add((w, CTA.startTime, _lit(r["start_ts"], XSD.dateTime)))
        g.add((w, CTA.endTime, _lit(r["end_ts"], XSD.dateTime)))
        g.add((RES[f"ts/{slug(r['series_id'])}"], CTA.hasWindow, w))
    for r in q("SELECT * FROM anomaly_events"):
        e = RES[f"event/{r['event_id']}"]
        g.add((e, RDF.type, CTA.AnomalyEvent))
        g.add((e, CTA.detectedIn, RES[f"ts/{slug(r['series_id'])}"]))
        g.add((e, CTA.method, Literal(r["method"])))
        g.add((e, CTA.startTime, _lit(r["start_ts"], XSD.dateTime)))
        g.add((e, CTA.endTime, _lit(r["end_ts"], XSD.dateTime)))
        g.add((e, CTA.peakScore, _lit(float(r["peak_score"]), XSD.double)))
        g.add((e, CTA.isFalsePositive, _lit(r["matched_window_id"] is None, XSD.boolean)))
        if r["matched_window_id"] is not None:
            g.add((e, CTA.matchesWindow, RES[f"window/{r['matched_window_id']}"]))
    for r in q("SELECT * FROM forecast_metrics"):
        f = RES[f"forecast/{slug(r['series_id'])}/{slug(r['method'])}"]
        g.add((f, RDF.type, CTA.Forecast))
        g.add((f, CTA.forecastFor, RES[f"ts/{slug(r['series_id'])}"]))
        g.add((f, CTA.method, Literal(r["method"])))
        g.add((f, CTA.mae, _lit(float(r["mae"]), XSD.double)))
        if r["mase"] is not None:
            g.add((f, CTA.mase, _lit(float(r["mase"]), XSD.double)))
        g.add((f, CTA.isBestForecaster, _lit(bool(r["is_best"]), XSD.boolean)))
    num = {
        "days_to_threshold": CTA.daysToThreshold,
        "days_pessimistic": CTA.daysPessimistic,
        "days_optimistic": CTA.daysOptimistic,
        "sizing_factor_30d": CTA.sizingFactor30d,
        "fitted_level": CTA.fittedLevel,
        "last_daily_p95": CTA.lastDailyP95,
        "slope_per_day": CTA.slopePerDay,
    }
    for r in q("SELECT * FROM capacity_estimates"):
        c = RES[f"capacity/{slug(r['series_id'])}"]
        g.add((c, RDF.type, CTA.CapacityEstimate))
        g.add((c, CTA.estimateFor, RES[f"ts/{slug(r['series_id'])}"]))
        g.add((c, CTA.status, Literal(r["status"])))
        for col, prop in num.items():
            if r[col] is not None:
                g.add((c, prop, _lit(float(r[col]), XSD.double)))
    return g


def build_graph(db: Database) -> Graph:
    return populate(build_ontology(), db)


def save_ontology(path: Path) -> None:
    build_ontology().serialize(destination=str(path), format="turtle")


# Example SPARQL queries (also shown in the README and exercised by the tests).
SPARQL_EXAMPLES = {
    "hosts_with_unmatched_iforest_events": PREFIXES
    + """
SELECT ?hostLabel (COUNT(?e) AS ?falsePositives) WHERE {
  ?e a cta:AnomalyEvent ; cta:method "iforest" ; cta:isFalsePositive true ;
     cta:detectedIn ?ts .
  ?ts cta:observedOn ?host .
  ?host rdfs:label ?hostLabel .
} GROUP BY ?hostLabel ORDER BY DESC(?falsePositives)
""",
    "cpu_hosts_needing_capacity": PREFIXES
    + """
SELECT ?hostLabel ?days ?factor WHERE {
  ?c a cta:CapacityEstimate ; cta:status "ok" ; cta:estimateFor ?ts ;
     cta:daysToThreshold ?days ; cta:sizingFactor30d ?factor .
  ?ts cta:measures ?m ; cta:observedOn ?host .
  ?m a cta:CpuUtilization .
  ?host rdfs:label ?hostLabel .
} ORDER BY ?days
""",
    "best_forecaster_by_metric_class": PREFIXES
    + """
SELECT ?metricClass ?method (COUNT(?f) AS ?wins) WHERE {
  ?f a cta:Forecast ; cta:isBestForecaster true ; cta:method ?method ; cta:forecastFor ?ts .
  ?ts cta:measures ?m .
  ?m a ?metricClass .
  ?metricClass rdfs:subClassOf cta:Metric .
} GROUP BY ?metricClass ?method ORDER BY ?metricClass DESC(?wins)
""",
}
