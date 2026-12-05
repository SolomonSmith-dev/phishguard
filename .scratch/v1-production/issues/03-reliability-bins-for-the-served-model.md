## Parent

Part of the v1.0.0 spec.

**Status:** ready-for-agent

## What to build

The Served model eval can write per-bin reliability. A synthetic test covers the bins so CI does not need a checkpoint. Real bins are written only when the checkpoint is present. The demo stops saying reliability has not been plotted only in the same change that adds a real table.

## Acceptance criteria

- [ ] A synthetic test checks the bins and passes with no checkpoint
- [ ] When the checkpoint exists, the eval report includes a per-bin reliability table for the Served model
- [ ] If the checkpoint is absent, published numbers and the demo sentence are left unchanged
- [ ] The table is not filled with invented bins

## Blocked by

- None (can start immediately)
