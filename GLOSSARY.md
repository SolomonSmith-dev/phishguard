# PhishGuard

PhishGuard scores a URL for phishing and shows the evidence behind that score. This glossary names the score, the flag, and the model that is actually served.

## Language

**Score**:
The calibrated probability that a URL is phishing.
_Avoid_: Confidence, risk, prediction

**Verdict**:
The flag that follows from comparing a Score to the Served threshold.
_Avoid_: Label, classification, prediction

**Served threshold**:
The Score at which the service flags a URL.
_Avoid_: Cutoff, quoted threshold

**Quoted threshold**:
The Score cutoff used when a false-positive rate is published. It can differ from the Served threshold.
_Avoid_: Served threshold, confidence bar

**Probe**:
A set of benign URLs held out from training, used to measure how often the Verdict flags a benign URL.
_Avoid_: Test split, validation set

**Phish URL**:
A URL that impersonates a site or tries to steal credentials.
_Avoid_: Malicious link, positive label

**Benign URL**:
A URL that is not a Phish URL.
_Avoid_: Legitimate label, safe link

**Served model**:
The model that produces the Score on the public service. It reads the URL string only.
_Avoid_: Fusion model, production ensemble, HTML model, screenshot model

**Modality**:
One kind of input: the URL string, the page HTML, or the page screenshot.
_Avoid_: Feature, channel, signal

**Check record**:
The stored fact that a host was scored. On the public service it lasts only until the service restarts.
_Avoid_: Analytics event, raw URL log, audit log
