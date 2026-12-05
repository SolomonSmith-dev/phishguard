## Parent

Part of the v1.0.0 spec.

**Status:** ready-for-agent

## What to build

The health check tells an operator the truth. It reports ok, the Served model file, and the build. It lists a model only when that model is loaded. An empty fusion slot is not listed. The same rule applies to the HTML and screenshot modalities.

## Acceptance criteria

- [ ] Health returns status ok, the Served model file name, and the build commit when a deploy recorded one
- [ ] A model that is not loaded is absent from the model list, including fusion when no fusion artifact is loaded
- [ ] The contract test runs on a fresh clone with no checkpoint
- [ ] A URL-only Score still returns, and a rejected input still does not echo the body

## Blocked by

- None (can start immediately)
