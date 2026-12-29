# Spec 04 — Read-Only MCP Server (Agent-Callable Interface)

## Goal
Expose HypoES's estimator as a standard, **read-only MCP server** so any LLM agent can ask what-if index questions safely without cluster write access.

## User / Caller Outcomes
- Agent connects via `hypoes serve-mcp --snapshots snapshots/` and sees **exactly 4 read-only tools**:
  1. `list_snapshots()`
  2. `register_virtual_change(base_index, snapshot_id, field, setting, value)`
  3. `evaluate_candidate(candidate_id, requires_sort, requires_agg, top_k, mode)`
  4. `compare_to_benchmark(candidate_id)`
- Agent receives structured estimates, uncertainty bounds, rule-based recommendations, warnings, and caveats — never bare guaranteed numbers.

## Inputs & Outputs
- **Input:** Standard MCP tool calls over `stdio` transport (via `FastMCP`).
- **Output:** Validated JSON envelopes matching Specs 01–02 (always `"read_only": true`).

## Invariants & Edge Cases
- Zero write/mutation tools are registered on the MCP server (verified by automated test).
- Invalid diffs return structured errors loudly instead of silently succeeding.
- `compare_to_benchmark` clearly reports `"status": "not_benchmarked"` when no lab artifact exists for a `candidate_id`.

## Out of Scope
- Autonomous cluster remediation or agentic write actions.
- RL policy selection (uses deterministic `rule_based_v1`).
- Dedicated v2 inference engine (designed after v1 completes).

## Dependencies
- Spec 01, Spec 02, Spec 03.
