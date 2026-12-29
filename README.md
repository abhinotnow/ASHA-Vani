<h1 align="center">ASHA-Vani</h1>

<p align="center">
  A voice-first clinical intake and maternal early-warning system that lets rural Indian health workers file patient records from any basic 2G feature phone.
</p>

<p align="center">
  <strong>Winner, Two-Person Army Award (Social Awards)</strong> at the Gnani.ai Great Indian AI Internship Challenge<br />
  Built by <a href="https://github.com/abhinotnow">Abhinav Mucharla</a> and <a href="https://github.com/pranavrajgali">Pranav Raj Galipalli</a>
</p>

<p align="center">
  <a href="https://asha-vani-h9zr.onrender.com/"><strong>Open Live App</strong></a> ·
  <a href="https://www.linkedin.com/feed/update/urn:li:activity:7526618935253766145/">Watch Demo Video</a> ·
  <a href="https://asha-vani-h9zr.onrender.com/docs">API Docs</a> ·
  <a href="./ASHA-Vani_Solution_Pitch_A4.pdf">One-Page Pitch (PDF)</a> ·
  <a href="#run-locally">Run Locally</a>
</p>

<p align="center">
  <a href="https://github.com/abhinotnow/ASHA-Vani/actions/workflows/ci.yml">
    <img src="https://github.com/abhinotnow/ASHA-Vani/actions/workflows/ci.yml/badge.svg" alt="CI" />
  </a>
</p>

<p align="center">
  <a href="https://asha-vani-h9zr.onrender.com/">
    <img src="./docs/images/workspace.jpg" alt="ASHA-Vani Furrow PHC Register and Nokia Feature-Phone Simulator" width="840" />
  </a>
</p>

> Free Render instance may take ~30s to wake on first load. Real phone-number dialing (Exotel) is offline after our hackathon telephony trial expired—use the simulated Nokia handset with your mic, keypad, or typed input.

---

## Why we built this

Across rural India, nearly a million **ASHA workers** (government-trained community health workers) go door-to-door checking on pregnant women—taking blood pressure, checking hemoglobin, and watching for danger signs. Today, those visits are written down in paper notebooks and entered into government portals days or weeks later. Smartphone health apps don't fix this because many field workers use basic feature phones, have patchy mobile data, or don't type comfortably in vernacular scripts.

By the time a clinic doctor sees a dangerous reading on paper, the visit is old news.

**ASHA-Vani** lets an ASHA worker dial a phone number from a basic 2G handset and simply talk in **Hindi, Tamil, or Telugu** (including mixed Hinglish, Tanglish, or Telglish). Within seconds, her spoken notes become a structured, risk-screened entry on the local Primary Health Centre (PHC) dashboard.

Building a voice demo is easy; making one safe enough for rural maternal screening comes down to three engineering problems:

1. **You cannot let an LLM make medical decisions.** Language models are great at understanding messy, code-mixed speech (*"BP dedh sau by pachhanave"* → `150/95`), and terrible at being trusted with clinical thresholds. We split the job strictly: **the LLM only extracts facts; deterministic Python rules decide risk.** If a reading is impossible (like blood pressure `95/150`), the system refuses to guess or silently swap the numbers—it clears both values and asks her to repeat them.
2. **Real rural phone calls are noisy and echo-prone.** On cheap phones and speakerphones, the system's own spoken replies bleed right back into the microphone and trigger fake turns. We built a half-duplex audio gate that mutes incoming mic audio while the system is speaking (plus a 200 ms tail buffer) and tracks voice energy so workers aren't cut off when they pause mid-sentence.
3. **Workers speak mixed languages and share phones.** Registered callers are greeted by name in their own language automatically via caller ID. If someone calls from an unknown or shared phone, the system opens with a trilingual greeting (*"Namaste! Vanakkam! Namaskaram!"*), asks for her 3-digit worker ID, auto-detects her language, and lets her switch languages anytime by pressing `9` on the keypad.

---

<p align="center">
  <a href="./ASHA-Vani_Solution_Pitch_A4.pdf">
    <img src="./ASHA-Vani_Solution_Pitch.png" alt="ASHA-Vani One-Page Solution Pitch" width="760" />
  </a><br />
  <sub>One-page overview (click for A4 PDF)</sub>
</p>

---

## What a call looks like

Here is an actual 3-turn trace through the pipeline (running offline with zero external API calls). Notice how the system handles a phone number in the transcript, an inverted blood pressure reading, spoken Hindi numbers, and human confirmation:

1. **Worker speaks (Turn 1):**
   > *"Rampur se सुनीता देवी, pati Rakesh Kumar, 32 hafte, BP 95 by 150, Hb 6.4, tez sar dard aur dhundhla dikh raha, phone 9876543210 over"*
   - Before any model sees the text, the phone number is scrubbed out (`[REDACTED_PHONE]`) and the Devanagari name is normalized to `"Sunita Devi"`.
   - Validation catches that `95/150` is inverted (`systolic <= diastolic`), clears **both** BP numbers instead of guessing, and asks for BP again.
   - Even without BP, the rule engine immediately flags **`URGENT`** from low hemoglobin (`6.4 g/dL`) plus severe headache and blurred vision, and pushes an `UNVERIFIED (In Call)` alert to the clinic dashboard right away.
   - **System replies:** *"Screening URGENT hai, kripya PHC team se jaldi sampark karein. Kripya BP ke dono number dobara batayein."*

2. **Worker repeats BP in spoken Hindi (Turn 2):**
   > *"BP dedh sau by pachhanave over"*
   - `"dedh sau"` / `"pachhanave"` normalizes to `150/95` and merges onto the same visit.
   - The deterministic rules upgrade the visit to **`CRITICAL`** (high BP paired with preeclampsia warning signs).
   - **System reads back every captured field** and asks: *"Screening CRITICAL hai. Kya yeh jaankari sahi hai?"*

3. **Worker confirms (Turn 3):**
   > *"Haan bilkul sahi hai"*
   - The record flips from **`UNVERIFIED`** to **`VERIFIED`** on the clinic dashboard, and the system asks if she has another patient to log on the same call.

<p align="center">
  <img src="./docs/images/register-book.jpg" alt="ASHA-Vani PHC Register Book showing Critical, Urgent, and Routine triage rows" width="820" />
</p>

---

## How it fits together

```mermaid
flowchart LR
  Caller["ASHA Worker\n2G Phone (Exotel, Offline)\nor Browser Nokia UI (/)"] --> Audio["Audio Conditioning & Gate\n8 kHz telephony audio\nNoise/VAD · Half-duplex mute"]
  Audio --> STT["Speech-to-Text\nGnani Prisma v3.0\n(Browser mic / typed fallback)"]
  STT --> Extract["Fact Extraction\nPII redaction · Transliteration\nEvon v3.3 → Groq → Regex"]
  Extract --> Engine["Clinical State Machine\nRange validation (no guessing)\n9 deterministic triage rules (R1–R8)"]
  Engine --> TTS["Spoken Readback\nGnani Timbre v2.5\n(Browser TTS fallback)"]
  TTS --> Caller
  Engine --> Dashboard["PHC Clinic Dashboard\nLive table · Turn inspector\nUNVERIFIED → VERIFIED"]
```

### The Gnani.ai voice & language stack

| Model | What it does here | Why we used it |
|---|---|---|
| **Gnani Prisma v3.0** | Streaming speech-to-text | Handles 8 kHz phone-quality audio and automatic language detection across Hindi, Tamil, and Telugu without breaking on code-mixed speech. |
| **Gnani Evon v3.3 (`30B-A3B`)** | Structured field extraction | Turns spoken numbers and regional symptom phrases into typed JSON (with thinking disabled for fast call turns), backed by automatic Groq and regex failover. |
| **Gnani Timbre v2.5** | Spoken confirm-back | Reads captured vitals back naturally in regional voices (`Poorvi` Hindi, `Asmita` Tamil, `Suhana` Telugu) so workers can catch mistakes before saving. |

*Note on clinical scope: The 9 screening rules (`R1–R8`) cover severe hypertension, preeclampsia warning signs, severe anemia, bleeding, convulsions, preterm labour, and reduced fetal movement. They are draft screening rules meant for decision support and require clinician sign-off—the system never diagnoses.*

---

## Trade-offs & bugs we hit

- **Refusing to auto-swap inverted blood pressure (`95/150`):** Our first instinct was to just take `max` as systolic and `min` as diastolic. We realized that silently hides misheard digits—`95/150` could easily be a misheard `195/105`. Clearing both values and forcing a 3-second repeat is much safer.
- **Replacing Python 3.13's removed `audioop` module:** Python 3.13 dropped `audioop` from the standard library, and pulling in heavy C audio libraries bloats installs and containers. We wrote the 8 kHz telephone bandpass filter, G.711 μ-law codec (with a 256-entry lookup table), resampler, SNR noise mixer, and energy-based voice activity detector in pure Python stdlib ([`audio.py`](./src/asha_vani/voice/audio.py)).
- **Breaking TTS-to-STT echo loops:** During live speakerphone tests, the system's own Hindi readback kept feeding back into the mic and starting phantom turns. Fixing it required tracking real-time playback duration on the server, muting incoming mic frames for the entire utterance plus a 200 ms acoustic tail, and draining stale frames from the queue on turn boundaries.
- **Surviving flaky hackathon infrastructure:** Free GPU tunnels drop, LLM APIs rate-limit, and cloud databases time out mid-demo. Extraction automatically chains **Gnani Evon v3.3 → Groq Llama 3.3 70B / 3.1 8B → local regex**, and persistence falls back to a local JSON cache for 120 seconds if Supabase is unreachable—so a live call never crashes.
- **Catching a retired SDK default:** The `gnani-vachana` SDK defaulted to `timbre-v2.0`, which returned HTTP `400` in live calls. We explicitly pin `timbre-v2.5` and fail fast if `timbre-v2.0` is ever requested.

---

## Run locally

Everything runs locally with **zero API keys** out of the box (using the offline regex extractor, browser speech/typed fallback, and 12 seeded ASHA worker profiles across 6 Indian states):

```sh
# Install dependencies (requires Python 3.13+ and uv)
uv sync

# Run the full test suite (100 offline tests)
uv run pytest

# Start the server
uv run asha-vani
```

Open **`http://127.0.0.1:8000/`** to use the PHC Register + Nokia Simulator (or **`/docs`** for the FastAPI Swagger UI). Press **Call**, then either speak into your mic, click **Send turn** to type an utterance, or tap the keypad (`9` switches language, `150*95` enters BP, `#` sends).

### Optional API keys (`.env`)

Copy `.env.example` to `.env` if you want to enable cloud models:

| Env Var(s) | What it enables |
|---|---|
| `GNANI_API_KEY` | Live Gnani Prisma v3.0 STT and Timbre v2.5 TTS in the browser simulator (auto-falls back to browser speech if unset or out of credits). |
| `GROQ_API_KEY` | Free-tier LLM extraction (`llama-3.3-70b-versatile` with `8b` fallback) for better code-mixed speech handling. |
| `EVON_BASE_URL` | Optional self-hosted Gnani Evon v3.3 endpoint (see [`docs/evon-kaggle-setup.md`](./docs/evon-kaggle-setup.md)). |
| `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY` | Cloud Postgres persistence instead of the local JSON fallback. |
| `EXOTEL_*`, `PUBLIC_BASE_URL` | Real phone-number bridge over `/ws/exotel` (see [`docs/exotel-setup.md`](./docs/exotel-setup.md); requires an active Exotel account). |

### Docker / Render

```sh
docker build -t asha-vani .
docker run -p 8000:8000 asha-vani
```

A free-tier [`render.yaml`](./render.yaml) blueprint is included for one-click deployment on Render.

---

## Repo layout

```text
├── src/asha_vani/
│   ├── server.py         # FastAPI app, REST endpoints & WebSockets (/ws/call, /ws/console, /ws/exotel)
│   ├── graph.py          # Multi-turn LangGraph conversation state machine
│   ├── extraction.py     # PII redaction, transliteration & Evon → Groq → regex failover
│   ├── validation.py     # Hard/soft vital bounds & BP consistency checks
│   ├── triage.py         # Deterministic maternal screening rules (R1–R8)
│   ├── persistence.py    # Supabase persistence with automatic local cache fallback
│   ├── language/         # Caller-ID routing, worker registry & Hindi/Tamil/Telugu locales
│   └── voice/            # Pure-Python audio DSP, half-duplex session manager & Furrow UI
├── tests/                # 100 offline unit & integration tests
├── data/                 # Seeded Pan-India ASHA worker registry (12 workers, 6 states)
├── docs/                 # Scaling roadmap, Furrow UI spec, Exotel & Kaggle Evon guides
├── .github/workflows/    # GitHub Actions CI
├── Dockerfile            # Non-root Python 3.13 container
└── render.yaml           # Render deployment blueprint
```

For where we'd take this in production (expanding to all 10 Gnani Indian languages, household medicine-kit tracking, and cluster PHC deployments), see [`docs/FUTURE_ROADMAP_AND_SCALING.md`](./docs/FUTURE_ROADMAP_AND_SCALING.md).
