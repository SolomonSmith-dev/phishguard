---
status: accepted
---

# The Served model is the ablated URL model

The higher-scoring URL model still leans on whether the URL uses HTTPS. Attackers can serve HTTPS, so that shortcut is not a phishing signal we can defend. The Served model is the ablated URL model: it drops the HTTPS flags and the length features, and it is the model the public service loads. The leaky model stays only as a regression marker. A modality with no measured report is not part of the Served model. Late fusion stays out of the Score until that report exists.

## Considered Options

- **Ship the higher-AUC model**: rejected. Its headline number depends on a shortcut the leakage checks already document.
