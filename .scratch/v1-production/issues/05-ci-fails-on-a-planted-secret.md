## Parent

Part of the v1.0.0 spec.

**Status:** ready-for-agent

## What to build

CI fails when a planted secret is added. Keep the current test job, the leakage checks, and Python 3.11. If draft pull request 22 or 32 already fails CI on a planted secret, finish that work instead of starting a third copy.

## Acceptance criteria

- [ ] CI fails on a change that contains a planted fake secret
- [ ] CI passes on a clean tree
- [ ] The test uses a fake value and does not print or commit a real secret
- [ ] The existing leakage checks and test suite still run

## Blocked by

- None (can start immediately)
