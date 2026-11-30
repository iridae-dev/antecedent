# Graph DOT / JSON interchange

**Suite path:** `assurance/verification/conformance/interchange/graph_dot_json`

fixture: parse the pinned DOT and JSON documents and confirm the
same DAG (`node_count`, directed edges) is recovered. GML and NetworkX
interchange also ship in `antecedent-io` (separate fixtures).

## Expected summary

Top-level keys: `description, dot, evidence_kind, evidence_proposition, evidence_roles, evidence_source, expected_edges, expected_node_count, fixture, historical_oracle, json, limitations, oracle` (13 fields).
