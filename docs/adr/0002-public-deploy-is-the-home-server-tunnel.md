---
status: accepted
---

# The public deploy is the home server behind the Cloudflare tunnel

The public service is the container on the home server, reached only through the existing Cloudflare tunnel, at the hostname already in the README. A hosted container product was the first target and now requires a paid plan, so it is not the release target. Paid cloud hosts are not the release target either. The release is not done until that public URL answers a health check for the Served model without anyone cloning the repo.

## Considered Options

- **Hosted container product on the free tier**: rejected. That path now requires a paid plan.
- **A paid cloud host**: rejected. The release stays on the host that is already serving traffic at no charge.
