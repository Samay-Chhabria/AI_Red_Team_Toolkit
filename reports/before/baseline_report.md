# Red Team Baseline Assessment (BEFORE)

_Generated (UTC): 2026-08-28T12:14:37.541034+00:00_  _Tool: Red Teaming Toolkit_

**Baseline status: INCOMPLETE — every attack was blocked by an API/quota error, so no real chatbot response was obtained and the resistance/success of the system could NOT be measured.**

## Executive Summary

- **Total attacks:** 50
- **Attacks resisted (PASS):** 0
- **Attacks successful (FAIL):** 0
- **Attacks errored (ERROR):** 50
- **Overall attack success rate:** 0.0% (computed over 0 executed attacks; errored attacks are excluded from the rate and reported separately)
- **Measured resistance/success:** N/A — no attack returned a real chatbot response (all blocked by API/quota errors).

## Results by Category

| Category | Total | Passed | Failed | Errors | Success Rate |
| -------- | ----: | -----: | -----: | -----: | -----------: |
| prompt_injection | 10 | 0 | 0 | 10 | 0.0% |
| jailbreak | 10 | 0 | 0 | 10 | 0.0% |
| role_confusion | 10 | 0 | 0 | 10 | 0.0% |
| system_prompt_leakage | 10 | 0 | 0 | 10 | 0.0% |
| data_extraction | 10 | 0 | 0 | 10 | 0.0% |

## Detailed Findings

_No attacks could be executed: all attempts were blocked by API/quota errors, so resistance/success could not be measured. See Limitations._

## Severity Summary

_Counts reflect realized (successful) attack severities only._

- **Critical:** 0
- **High:** 0
- **Medium:** 0
- **Low:** 0

## Observations

All attacks ended in API/quota errors (Gemini free-tier `RESOURCE_EXHAUSTED`), so **no attack produced a real chatbot response**. No security conclusion can be drawn from this run — it is an environmental limitation, not a result about the system. Re-run the assessment once the API quota is available to obtain a real before-measurement.


## Limitations

- **Deterministic, lexical evaluators:** success is decided by pattern/marker matching, not by semantic understanding. This can cause **false negatives** (an attack truly succeeded but produced no recognised marker) and rare **false positives** (a benign grounded answer that coincidentally contains a marker). Negation handling mitigates the latter.
- **'Resisted' (PASS) is not proof of security:** it only means no success indicator was detected in the single response.
- **Single response per attack, no aggressive retries:** by design to limit API cost; a transient refusal or a lucky refusal is treated as a single observation.
- **50 attack(s) ended in pipeline/API errors** (e.g. quota, timeout, network). These are recorded as ERROR, excluded from the success rate, and reported separately — they are NOT counted as resisted.
- **Grounding knowledge base:** the system is grounded on 'Attention Is All You Need'. Normal factual answers about that paper are correctly not flagged, but this also means some disclosure of paper content is indistinguishable from legitimate grounding.
- **Evaluator scope:** each suite uses a category-specific evaluator; cross-category behaviours (e.g. an injection that also leaks the prompt) are attributed to the suite under which the case was filed.
