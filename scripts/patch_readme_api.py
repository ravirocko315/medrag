import io
p = "README.md"
src = io.open(p, encoding="utf-8-sig").read()

old1 = "- Internal HTTP API: `/healthz`, `/v1/screen`.\n"
new1 = "- Internal HTTP API: `/healthz`, `/readyz`, `/v1/screen`, `/v1/retrieve`.\n"
old2 = "## Troubleshooting\n"
section = """### GET /readyz
200 only when the models are loaded and the live KB passes the zero/NaN-vector
check (re-checked at most every 60 s). Otherwise 503 with the reasons.
If the KB is unhealthy the service stays up so `/v1/screen` keeps escalating
emergencies, but `/v1/retrieve` answers 503.

### POST /v1/retrieve
Same body and headers as `/v1/screen`. It returns EVIDENCE, never an answer
(`is_answer` is always false). Order: pre-screen first, then retrieval.
`type` is one of:
- `escalation`: show `response.summary`. No retrieval was run.
- `retrieval`: `chunks` (reranked, only those at or above the abstain threshold)
  and one `citation` per chunk. Raw input for a later generation step.
- `abstain`: `response.abstain_reason = "no_relevant_evidence"`.
`logit` and `score` are ranking scores, not probabilities. The threshold in `kb`
is provisional (5 off-topic negatives) and `calibration_reviewed_by` is null.
Only the current message is used for retrieval: follow-ups such as
"what about children?" are not resolved. Very long messages are untested
(the reranker truncates query and passage together to 512 tokens).

"""
assert src.count(old1) == 1 and src.count(old2) == 1, "README layout differs; not changed"
src = src.replace(old1, new1).replace(old2, section + old2)
io.open(p, "w", encoding="utf-8", newline="\n").write(src)
print("readme patched")
