---
status: accepted
---

# A public Check record stores the host only, and it dies on restart

A Score request can carry a path, a query string, or credentials. The public service stores a Check record of the host only, in the container's temporary file, and that record is lost when the container restarts. v1.0.0 does not add a volume or a database to the public container. Postgres stays on the local compose stack. The model card's 30-day cap applies only if a later release persists records. It is not a v1 build.

## Considered Options

- **Store the raw URL on the public service**: rejected. Query strings can hold tokens, and the public service does not need the path.
- **Keep records for 30 days on a volume or in Postgres**: rejected for v1.0.0. The public deploy is one container, and the deploy notes already leave the database unset. The 30-day sentence stays as the rule for a future persisted store.
