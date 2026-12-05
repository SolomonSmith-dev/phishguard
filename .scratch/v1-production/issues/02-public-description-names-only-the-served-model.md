## Parent

Part of the v1.0.0 spec.

**Status:** ready-for-agent

## What to build

The public description names only the URL Served model as served. HTML and screenshot stay visible only as not served, until each has a measured report. This is the remove-the-claim arm of issue 6. v1 does not train those modalities.

## Acceptance criteria

- [ ] The first screen, the demo lead, and the model status call the Served model the URL model
- [ ] HTML and screenshot are described as not served
- [ ] A test fails if the first screen calls either modality served, shipped, or in production
- [ ] No training run is added for those modalities

## Blocked by

- None (can start immediately)
