## Parent

Part of the v1.0.0 spec.

**Status:** ready-for-agent

## What to build

One runbook is the path to production. Extend the existing deploy document. A visitor still scores a URL on the public hostname without cloning. An operator can deploy, roll back, monitor, and follow on-call steps from that document.

## Acceptance criteria

- [ ] The document names the deploy target: the home-server container behind the existing Cloudflare tunnel, at the public hostname already in the README
- [ ] Env vars are listed by name only, with no values: DATABASE_URL, PHISHGUARD_STORE_RAW_URL, HOME_HOST, LIVE_URL. Training-only names are marked not required to serve: KAGGLE_USERNAME, KAGGLE_KEY, WANDB_MODE
- [ ] The health check is defined: status ok, Served model file name, and build. The documented command is one the live host accepts
- [ ] Deploy steps wait until health reports the new build
- [ ] Rollback starts the previous image
- [ ] Monitor steps are the health check and the existing live smoke, with no new paid monitor
- [ ] On-call steps cover a failed health check, a failed smoke check, and taking the hostname offline
- [ ] The document says the public Check record is host only and lost on restart, and it does not add Postgres or a volume

## Blocked by

- Health check lists only loaded models
- Model card matches the ephemeral public Check record
