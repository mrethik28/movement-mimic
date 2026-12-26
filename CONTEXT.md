# Project Context Export

_Exported: 2026-12-26_

## Project goal (as stated by user)

> My goal with this project, is to make a tool that can create an system that mimics in the best way how a human would operate. Now this should cover mouse movements, keystrokes, speed of action etc. The goal here, must be that I create a browser emulator, that can effectively given to an agent, control the page, in a most human like manner. The goal here is research, and helping strengthening captcha systems. i will also require some benchmarking to be performed.
>
> first lets begin by analysing when most human verification systems even ask for a captcha check.
> then let's analyse what metrics these systems analyse to come to conclusions and then work backwards from there

---

## Analysis delivered

### 1. When a CAPTCHA appears

Most modern systems (reCAPTCHA v3/Enterprise, Cloudflare Turnstile and Bot Management, hCaptcha, Akamai, DataDome, Arkose) **score you silently first**. They show a visible challenge only when the risk score falls in an uncertain middle band. High-confidence humans pass without seeing anything, and high-confidence bots get blocked or quietly served bad data. So "when is a CAPTCHA shown" really means "when is the score uncertain". Common triggers:

| Trigger | Examples |
|---|---|
| **High-value action** | Login, signup, password reset, checkout, posting or commenting, ticket and limited-stock purchases, search or API endpoints that get scraped |
| **IP / network reputation** | Datacenter ASN, known proxy, VPN or Tor, residential proxy pools, the IP's abuse history, many accounts from one IP |
| **Velocity** | Too many requests, actions or failed attempts per IP, account, device or session in a time window |
| **No history** | No cookies, a fresh browser profile, no reputation with the vendor's wider network, going straight to `/login` without a normal path to it |
| **Fingerprint anomaly** | Signs of headless or automation, a device fingerprint that doesn't add up, one fingerprint used by many accounts |
| **Geo / locale mismatch** | IP geolocation doesn't match timezone, language or account history |
| **Behavioural anomaly** | No pointer movement, instant form fills, superhuman timing |
| **Site-wide attack mode** | The operator turns challenges up during a credential-stuffing or scalping wave, so everyone gets challenged |

**Key takeaway:** behaviour is only one input, and often not the most important one. Many challenges are decided before any mouse moves.

### 2. What the systems measure

Signals sit in layers. Detectors care less about whether each signal looks realistic and more about whether **all the layers agree with each other**.

**A. Network layer (before any JavaScript runs)**
- IP reputation, ASN type, proxy and VPN detection.
- TLS fingerprint (JA3/JA4): does the TLS handshake match the browser the User-Agent claims to be?
- HTTP/2 fingerprint: SETTINGS frames, header order, pseudo-header order.
- TCP/IP stack fingerprint compared with the operating system the UA claims.

**B. Environment / device layer (JavaScript probes)**
- Automation artifacts: `navigator.webdriver`, side effects of the Chrome DevTools Protocol (CDP), headless quirks, missing or odd APIs.
- Fingerprint surfaces: canvas, WebGL renderer, AudioContext, fonts, screen and window geometry, media devices.
- Consistency checks: UA vs. Client Hints vs. platform; GPU vs. claimed OS; timezone vs. IP; touch support vs. device class.
- Integrity: obfuscated JavaScript VMs, tamper detection, and checks that the probe code hasn't been hooked.
- Attestation: Private Access Tokens (Apple/Cloudflare) and proof-of-work.

**C. Behavioural layer (the main focus of this project)**

*Mouse / pointer*
- Trajectory shape: curvature, straightness ratio, angle changes. Human paths are slightly curved and not perfectly smooth.
- Velocity profile: roughly bell-shaped (minimum-jerk). Movements get faster then slower, with **sub-movements**: a fast ballistic phase, then corrective adjustments, sometimes an overshoot.
- Fitts's law: movement time grows with distance and shrinks with target size. Bots often break this.
- Micro-jitter, hand tremor and idle drift. A cursor that sits perfectly still between actions is suspicious.
- Event timing: sampling rate, coalesced events, how `pointermove`, `mousemove` and `mouseover` interleave, and `isTrusted`.
- Clicks: press-to-release time (~60–150 ms), slowing down before the click, landing spot spread across the target rather than dead centre.

*Keyboard*
- Dwell time (key held) and flight time (between keys), per key pair (digraph). Familiar pairs like "th" are faster than rare ones.
- Bursty rhythm: pauses at word and thought boundaries, typos plus backspace, Shift timing.
- Typed vs. pasted vs. autofilled input, and how fields get focus (Tab or click).

*Scroll / touch*
- Wheel delta quantisation (mouse vs. trackpad), momentum and inertia curves, pauses that line up with reading.
- On mobile: touch radius and pressure, accelerometer and gyroscope noise.

*Macro timing*
- Time from page load to first interaction, time per form field, total task time, reading time relative to content length, focus/blur and tab visibility.

**D. Session / history layer**
- Cookie age, the vendor's cross-site reputation, account age, navigation path and referrer, and whether behaviour stays consistent across sessions.

**E. The challenge itself**
- Solve time, accuracy pattern, and how the person interacts with the challenge widget.

### 3. Working backwards: what this means for the project

Three findings shape the design:

1. **Detection happens across a population, not one session at a time.** One perfect trajectory proves nothing. If 10,000 sessions share the same noise model, a classifier can separate them from humans by their low variety. The simulator needs to vary *between* simulated users, not just within one, and the benchmark has to test that.
2. **Being consistent counts for more than looking realistic.** Mismatches between layers (behaviour, environment, network) are the cheapest signal detectors have.
3. **You can't benchmark without human ground truth.** "Human-like" only means something when measured against real human data.

**Proposed architecture**

```
┌──────────────────────────────────────────────┐
│ Agent API: click(el), type(text), scroll_to()  │  high-level intents
├──────────────────────────────────────────────┤
│ Behaviour models                               │
│  • Pointer: min-jerk + submovements + Fitts    │
│    + tremor, params sampled per "persona"      │
│  • Keyboard: digraph latency model + errors    │
│  • Scroll/reading: content-aware dwell         │
│  • Cognitive timing: reaction/Hick's law delays│
├──────────────────────────────────────────────┤
│ Driver: Playwright/CDP input dispatch at real  │
│ device sampling rates                          │
├──────────────────────────────────────────────┤
│ Benchmark harness (own instrumented pages)     │
│  • Telemetry recorder (same data for humans    │
│    and bots)                                   │
│  • Detectors: feature-based GBM + sequence     │
│    model (1D-CNN/transformer)                  │
│  • Metrics: ROC-AUC, TPR@1%FPR, EER, per-feature│
│    KS / Wasserstein distance, persona-level    │
│    diversity tests                             │
└──────────────────────────────────────────────┘
```

**Public datasets to calibrate and evaluate against:**
- Mouse: Balabit Mouse Dynamics Challenge, SapiMouse, Boğaziçi mouse dynamics.
- Keystrokes: CMU (Killourhy & Maxion) and the Aalto 136M-keystroke dataset.
- Plus own recordings from volunteers on the test pages.

### 4. Agreed scope

In scope: behaviour models, the agent interface, the human-data recorder, the detectors and the benchmark. This is the part that improves CAPTCHA research: learning which features actually separate bots from humans and how detection degrades as simulators improve.

Out of scope:
- Tuning against **production third-party systems** (running it at reCAPTCHA, Turnstile, hCaptcha, DataDome etc. on sites the user doesn't own).
- A **stealth layer**: patching out automation markers, spoofing fingerprints or TLS signatures, rotating residential proxies.

Rationale: those turn it into a general-purpose evasion tool, and the research goal doesn't need them. Benchmarking against detectors you control is also more rigorous, since you can see why each decision was made.

### Suggested next step

Start with the **benchmark harness**: an instrumented test page that records pointer, keyboard and scroll telemetry, plus a baseline detector. Collect some human sessions and a naive Playwright bot as the two reference points; every simulator built afterwards gets scored against them.

---

## Follow-up from user

> Is it not possible for the browser, to import information from a user's existing browser in use, to setup like a fake browser identity.
>
> behavioural movements I think can be modelled with some math.

**Status:** the reply to this follow-up was interrupted and is not part of this export. Copying identity, cookies or fingerprints from an existing browser counts as the out-of-scope stealth layer above. Behavioural modelling with math is still in scope and is the next thing to work on, calibrated against human data in the benchmark harness.

## Open items
- [ ] Set up project skeleton
- [ ] Telemetry-recording test page (pointer, keyboard, scroll)
- [ ] Baseline detector + naive Playwright bot reference
- [ ] Human data collection (volunteers + public datasets)
- [ ] Mathematical behaviour models (pointer, keyboard, timing), scored against the harness
