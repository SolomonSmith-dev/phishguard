## Parent

Part of the v1.0.0 spec.

**Status:** ready-for-agent

## What to build

The model card matches the public Check record. That record stores the host only, sits in the container temporary file, and is lost on restart. v1 does not add a volume or a database to the public container. The 30-day line is rewritten so it applies only to a future persisted store.

## Acceptance criteria

- [ ] The model card does not promise 30-day retention for the public service
- [ ] The deploy notes still say the public record is host only and lost on restart
- [ ] The public container still has no database and no new volume for the log
- [ ] Existing host-only checks still pass, and a failed store still does not fail the Score

## Blocked by

- None (can start immediately)
