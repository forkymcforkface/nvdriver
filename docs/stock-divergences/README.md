# Stock Divergences (`SD-<id>`)

Every deliberate divergence from stock NVIDIA `580.178.04` behaviour (`AGENTS.md` §1.4) gets its own file in this directory so concurrent PRs never collide on a shared ledger file:

- **Path:** `docs/stock-divergences/SD-<id>.md` (canonical ID without leading zeros, using the GitHub PR number — e.g. `SD-5350.md`, or `SD-5350b.md`, `SD-5350c.md` when a PR adds more than one).
- **Heading:** Line 1 of the file must be `### SD-<id>: <short title>` matching the filename stem (one divergence per file).
- **Required fields (`AGENTS.md` §1.4):**
  - Stock's behaviour with its source
  - Ours
  - Why
  - Stock's likely reason (label as a guess unless supported by a cited source)
  - Symptom that should lead back to it
  - Status (mark closed with the commit when the divergence goes away)
- **Code cross-reference:** Cite `stock divergence SD-<id>` at the code site so `rg 'SD-<id>\b'` finds both ends.

## Historical Archive (`docs/STOCK_DIVERGENCES.md`)

`docs/STOCK_DIVERGENCES.md` is **frozen** against new entries (`tests/offline/test_stock_divergence_ids.py` rejects any new `SD-<id>` added there). Existing historical entries remain readable in `docs/STOCK_DIVERGENCES.md` until migrated into `docs/stock-divergences/SD-<id>.md` in follow-up batches (`<= 300` files per PR) and the monolith is deleted.
