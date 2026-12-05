## Problem Statement

PhishGuard should ship as v1.0.0, in production. A visitor can already open the public URL and score a link. The service is not yet a production release. These gaps block that:

- The health check lists a fusion model even when that model is not loaded. A monitor cannot trust the list.
- The public Check record is lost when the container restarts. The model card also has a 30-day line, which does not match the public deploy. v1 keeps the ephemeral record and makes the docs agree.
- The deploy notes explain how to deploy, roll back, and take the hostname offline. They do not explain how to monitor, or what the on-call step is when health fails.
- CI runs the test suite and the leakage checks. It does not fail on a planted secret. The health contract is not tested on a fresh clone, because those tests skip until a local checkpoint exists.
- The package version is 0.1.0. There is no SECURITY.md, no CHANGELOG, and no v1.0.0 release. The public host is serving an older build than the default branch.
- Per-bin reliability for the Served model is still described as not plotted.
- The HTML and screenshot modalities have no measured report. The public description must not call them served.

## Solution

v1.0.0 is a production release of the service that is already public:

- The public URL stays the customer environment. Nobody needs to clone the repo to score a URL. Health returns ok, names the Served model file, names the build, and lists only models that are loaded.
- One runbook covers deploy, roll back, monitor, and on-call. It names the deploy target, the env vars by name only, and the health check.
- A public Check record stores the host only, lives in the container temporary file, and is lost on restart. The public container does not gain a volume or a database. Postgres stays on the local compose stack. The 30-day cap is the rule for a later persisted store, not for this release.
- CI keeps the leakage checks and the test suite, and it fails when a planted secret is added. A health contract test runs without a checkpoint.
- The eval path can write per-bin reliability. It must not invent numbers. The published AUC and Probe false-positive rate stay the measured ones.
- The public description calls only the URL Served model served.
- SECURITY.md, a CHANGELOG, and package version 1.0.0 land with the release. The tag, the GitHub release, and the deploy of that commit wait for the maintainer.

## User Stories

1. As a visitor, I want a URL that scores a link without cloning the repo, so that I can try the service.
2. As a visitor, I want the page to show the Score and the Verdict, so that I can see the flag and the probability.
3. As a visitor, I want the Quoted threshold and the Probe false-positive rate next to the Verdict, so that I know how often benign URLs are flagged.
4. As a visitor, I want the page to say the Served model reads the URL string only, so that I do not think it opened the page.
5. As a visitor, I want HTML and screenshot described as not served, so that I do not trust a modality that has no report.
6. As a visitor, I want a too-short URL to be rejected without the error echoing my input, so that a mistake does not come back at me.
7. As a visitor, I want a request larger than the body cap to be rejected, so that the service stays up.
8. As an API caller, I want a Score when I send only a URL, so that the extra modalities stay optional.
9. As an API caller, I want a missing HTML or screenshot model to degrade, so that the Score still returns.
10. As an operator, I want the health check to omit a model that is not loaded, so that a monitor does not report fusion when fusion is absent.
11. As an operator, I want health to name the Served model file and the build commit, so that I can see what is live.
12. As an operator, I want the runbook to name the deploy target, so that the next deploy goes to the same place.
13. As an operator, I want the runbook to list env vars by name only, so that I know what the service reads and values stay out of git.
14. As an operator, I want the runbook to define the health check, so that "up" means one thing.
15. As an operator, I want deploy steps that wait until health reports the new build, so that a bad start is not called done.
16. As an operator, I want rollback steps that start the previous image, so that I can undo a bad deploy.
17. As an operator, I want monitor steps, so that I know what to check on a normal day.
18. As an operator, I want on-call steps for a failed health check, a failed smoke check, and taking the hostname offline, so that a bad hour has a written path.
19. As an operator, I want the public Check record to store the host only, so that a path or a query string is not kept.
20. As an operator, I want the runbook to say the public Check record is lost on restart, so that I do not look for an audit trail that is not there.
21. As an operator, I want the public service to stay one container with no database, so that v1 does not add a store the deploy notes left unset.
22. As an operator, I want a Score request to succeed even when the log store is full or down, so that logging never takes the service down.
23. As an operator, I want the release smoke check to pass against the public URL before the release is called done, so that the customer environment matches the release.
24. As the maintainer, I want CI to keep running the leakage checks and the test suite, so that the shortcut fixes stay locked.
25. As the maintainer, I want CI to fail when a planted secret is added, so that a secret does not land quietly.
26. As the maintainer, I want the health contract test to run on a fresh clone, so that CI covers it without a checkpoint.
27. As the maintainer, I want per-bin reliability code that a synthetic test covers, so that CI stays green without a checkpoint.
28. As the maintainer, I want real reliability bins written only when the checkpoint is present, so that the report does not invent numbers.
29. As the maintainer, I want the demo to stop saying reliability has not been plotted only after a real table exists, so that the page does not claim a missing artifact.
30. As the maintainer, I want the model card to stop promising 30-day retention for the public service, so that it matches the ephemeral Check record.
31. As the maintainer, I want SECURITY.md, so that a report has a place to go.
32. As the maintainer, I want a CHANGELOG entry for 1.0.0, so that the release says what changed.
33. As the maintainer, I want the package version and the API version to say 1.0.0, so that the running service matches the release.
34. As the maintainer, I want the v1.0.0 tag and the GitHub release to wait for my yes, so that nothing is published by an agent.
35. As the maintainer, I want the deploy of that commit to the public host to wait for the same yes, so that the live build is a chosen release.
36. As an agent building a ticket, I want the glossary terms used in the ticket, so that Score, Verdict, Served model, Probe, and Check record stay stable.

## Implementation Decisions

Vocabulary follows GLOSSARY.md. ADR-0001 (the Served model is the ablated URL model), ADR-0002 (the public deploy is the home server behind the Cloudflare tunnel), and ADR-0003 (a public Check record stores the host only and dies on restart) are accepted. They record decisions the service already follows.

**Health**
- The health payload keeps status, the Served model file name, and the build commit.
- The model list includes an entry only when that model is loaded. An empty fusion slot is omitted. The same rule applies to HTML and screenshot.
- The contract test uses a fixture with no checkpoint, so CI runs it on a fresh clone.

**Public description**
- The first screen, the demo lead, and the model status call the Served model the URL model.
- HTML and screenshot stay visible only as not served, until each has a measured report. This is the "remove them from the description" side of issue 6. Training them is not part of v1.0.0.
- A test fails if the first screen calls either modality served, shipped, or in production.

**Reliability**
- The existing eval gains a per-bin reliability table for the Served model when the checkpoint exists.
- Binning is covered by a test with synthetic scores, so CI does not need the checkpoint.
- Do not invent bins. If the checkpoint is absent, land the tested binning and do not edit the published numbers.
- The demo sentence that says reliability has not been plotted changes only in the same change that adds a real table.

**Check record**
- Public storage stays host only. A path, query, fragment, port, or userinfo is not stored. ADR-0003.
- The public record stays in the container temporary file and is lost on restart. Do not add a volume. Do not set a database on the public container. Postgres stays on the local compose stack.
- The model card's 30-day sentence is rewritten so it applies only to a future persisted store. v1 does not build that store.
- A full or unreachable store drops the row and still returns the Score. That behavior stays.
- Env var names, no values: DATABASE_URL, PHISHGUARD_STORE_RAW_URL. The public service leaves the database unset and uses the host-only mode.

**Runbook**
- Extend the existing deploy document. Do not add a second guide.
- Sections: deploy target, env vars by name, health check, deploy, roll back, monitor, on-call.
- Deploy target: the container on the home server, reached only through the existing Cloudflare tunnel, at the public hostname already in the README. ADR-0002. This is the customer environment. A clone is not required to use it.
- Env var names for the public service: DATABASE_URL, PHISHGUARD_STORE_RAW_URL. Deploy helper names: HOME_HOST, LIVE_URL. Training-only names, not required to serve: KAGGLE_USERNAME, KAGGLE_KEY, WANDB_MODE. No values.
- Health check: the public health URL returns status ok, names the Served model file, and names the build. The documented command must be one the live host accepts.
- Monitor: on a normal day, run the health check and the existing live smoke. No new paid monitor.
- On-call: if health fails, roll back to the previous image. If the smoke check fails after a deploy, roll back. If rollback does not restore health, take the hostname offline with the steps already in the deploy notes. No new paging vendor.
- Deploy and rollback stay on the path the deploy notes already use. The release smoke must pass against the public URL before the deploy is called done.

**CI**
- Keep the current test job and the leakage checks. Python stays 3.11, which is what CI and the project already pin.
- Add a secret scan that fails the job when a planted secret is present. If an open draft pull request already does this, finish that work instead of starting a third copy. Drafts 22 and 32 are the existing attempts.
- The scan uses a planted fake value in the test. It never prints or commits a real secret.

**Docs and release**
- SECURITY.md: where to report, what is in scope, and the defences that exist (body cap, validation errors that do not echo input, host-only public Check record, the container runs as a non-root user with privileges dropped).
- CHANGELOG.md in Keep a Changelog form, with a 1.0.0 entry.
- The package version and the API version become 1.0.0 in the release change. The git tag is not created in that change.
- The tag v1.0.0, the GitHub release, and the deploy of that commit to the public host happen only after the maintainer says yes. The release notes come from the CHANGELOG. The live smoke must pass on that build.

## Testing Decisions

- A good test drives behavior a visitor or an operator would see. It does not check private helpers or call order.
- Seam 1, the HTTP API through the existing test client. Tests: health lists only loaded models; health names the Served model file; a URL-only Score returns; a rejected input does not echo the body; a body over the cap is rejected. The health contract case runs with no checkpoint.
- Seam 2, the Check record writer, which the existing prediction log tests already drive. Tests: a public record stores the host only; a failed store does not fail the Score. v1 does not add a test that a record survives a restart.
- Seam 3, the live smoke command against a base URL, which already exists. The release uses it against the public URL. A test of the command stays on a local base URL or a fixture, so CI does not need the home server.
- Seam 4, the eval report. A synthetic test checks the reliability bins. The real table is produced only when the checkpoint exists.
- Seam 5, a text check on the first screen. It fails if HTML or screenshot is called served.
- Prior art: the API smoke tests, the prediction log tests, the live smoke tests, and the leakage tests.

## Out of Scope

- A paid cloud host, and the hosted container path that now requires a paid plan.
- Training the HTML model or the screenshot model. Issue 6's other arm waits for a later release.
- A 30-day public log, a volume for that log, or Postgres on the public container.
- The README media asset. That work is already issue 7.
- Re-quoting the published AUC or Probe false-positive rate. The first screen already quotes the latest honest report. That work is issue 5.
- Accounts, sign-up, and an API key on the public demo.
- A rate limit. No written requirement turned up.
- Committing model checkpoints. They stay gitignored. The runbook keeps the command that builds them.
- Merging the open dependency and draft pull requests, except where the secret-scan ticket finishes an existing draft.
- The browser extension.
- A new metrics vendor. The roadmap lists one as not started.
- Training-time experiment tracking.

## Further Notes

- The public URL answered health on 2026-12-04 with a browser-style client: status ok, Served model file url_model_v0_2.onnx, build 5b1d3a8. The default branch is c6930fd. The release deploy closes that gap. A client with no user agent received 403 from the edge, so the runbook's health command has to be one the host accepts.
- Decision sources: ADR-0001 from the model card section "Why we ship v0.2" and LIMITATIONS.md (v0.2 is the production model). ADR-0002 from docs/deploy.md (home server tunnel; the hosted container path needs a paid plan). ADR-0003 from docs/deploy.md (public record is host only, on a temporary file, lost on restart; database unset). The 30-day line is MODEL_CARD.md, Privacy. It applies only if records are persisted. v1 does not persist them on the public container.
- Issue 6's failing case is a claimed model with no artifact. v1 takes the arm that removes that claim. It does not train the missing modalities.
- The glossary and ADRs are in the docs change that accompanies this spec. They are not on the default branch yet.

## Open questions for Solomon

None. Proxy guess count: 0.
