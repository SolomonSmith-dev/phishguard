---
status: accepted
---

# A public Check record stores the host only

A Score request can carry a path, a query string, or credentials. The public service stores a Check record of the host only. Local runs may keep the raw URL. How long a public Check record is kept, and whether that store is a file or a database, is a separate decision. The privacy rule does not change with that choice.

## Considered Options

- **Store the raw URL on the public service**: rejected. Query strings can hold tokens, and the public service does not need the path to audit a host.
- **Store nothing**: rejected. The model card asks for a retained log so drift can be seen. The public record is the host, not the full URL.
