## Parent

Part of the v1.0.0 spec.

**Status:** ready-for-agent

## What to build

The release has a security contact and a changelog, and the package version says 1.0.0. The git tag is not created here.

## Acceptance criteria

- [ ] SECURITY.md says where to report, what is in scope, and the defences that exist: body cap, validation errors that do not echo input, host-only public Check record, non-root container with privileges dropped
- [ ] CHANGELOG.md uses Keep a Changelog form and has a 1.0.0 entry for this release
- [ ] The package version and the API version say 1.0.0
- [ ] No git tag and no GitHub release are created in this ticket

## Blocked by

- Health check lists only loaded models
- Public description names only the Served model
- Reliability bins for the Served model
- Model card matches the ephemeral public Check record
- CI fails on a planted secret
- Path to production
