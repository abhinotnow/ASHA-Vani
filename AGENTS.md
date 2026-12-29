# ASHA-Vani: Agent & Teammate System Guide (`AGENTS.md` / `CLAUDE.md`)

This file is the single structural map for coding agents (Antigravity, Claude Code, Cursor) and both teammates working on **ASHA-Vani**. Read this before editing any file.

---

## 1. What ASHA-Vani Is (and Is Not)

- **What it is:** A voice-first decision-support & early-warning pipeline for rural Indian ASHA workers. The ASHA dials in from a basic feature phone (Exotel AgentStream PSTN or simulated Nokia handset) and speaks Hindi, Tamil, or Telugu (including Hinglish/Tanglish/Telglish). The system streams speech through **Gnani Prisma v3.0 STT**, extracts structured register fields with **Gnani Evon v3.3 (`30B-A3B`)** (with automatic **Groq Llama 3.3 70B / 3.1 8B** and deterministic regex failover), runs a **deterministic clinical rule engine (R1–R8)**, speaks a digit-by-digit **confirm-back** via **Gnani Timbre v2.5 TTS**, and pushes turn-by-turn structured updates to the **PHC Clinic Register Console**.
- **What it is NOT:** An autonomous doctor, a diagnosis engine, or an automatic ambulance dispatcher.
  - **The LLM extracts; deterministic code decides.** The model never assigns risk.
  - **Refuse to guess:** Hard-limit validation failures (`ERROR`) are cleared to `None` and routed to a repeat prompt—never stored.
  - **Alert early, commit late:** `CRITICAL` / `URGENT` cases appear marked `UNVERIFIED (In Call)` after Turn 1 and flip to `VERIFIED` only after the ASHA confirms readback.
  - **Label everything simulated:** All telephony, alerts, and referral actions carry a visible `SIM` badge.

---

## 2. Module Ownership & File Boundaries (Zero Merge Conflicts)

Do **not** edit the other person's files without coordinating first.

| Owner | Files / Directories | Responsibility |
|---|---|---|
| **Person B (Logic, Data & Graph)** | `src/asha_vani/schemas.py`<br>`src/asha_vani/validation.py`<br>`src/asha_vani/triage.py`<br>`src/asha_vani/graph.py`<br>`src/asha_vani/extraction.py`<br>`src/asha_vani/persistence.py`<br>`src/asha_vani/voice/exotel.py`<br>`tests/test_validation.py`<br>`tests/test_triage.py`<br>`tests/test_graph_flow.py`<br>`tests/test_persistence.py`<br>`tests/test_exotel_protocol.py` | Shared Pydantic schemas, hard/soft range validation, deterministic rule engine (`R1–R8`), LangGraph conversation state machine (`call_graph`), structured extraction, Supabase persistence, and Exotel AgentStream protocol. |
| **Person A (Voice, Session & Simulator)** | `src/asha_vani/voice/audio.py`<br>`src/asha_vani/voice/events.py`<br>`src/asha_vani/voice/turn_runner.py`<br>`src/asha_vani/voice/stt.py`<br>`src/asha_vani/voice/tts.py`<br>`src/asha_vani/voice/session.py`<br>`src/asha_vani/voice/simulator.html`<br>`src/asha_vani/voice/simulator_furrow.html`<br>`src/asha_vani/server.py`<br>`tests/test_voice.py`<br>`tests/test_language.py`<br>`tests/test_multilingual_flow.py` | 8 kHz PCM16 / 300–3400 Hz / $\mu$-law / 1024-byte audio conditioning, EnergyVAD, Gnani Prisma STT & Timbre TTS clients, `CallSession` queues, half-duplex speaker muting, `"over"` + pause end-of-utterance detection, FastAPI WebSockets, and the 75/25 Furrow PHC Register + Nokia Simulator workspace. |
| **Shared / Root** | `AGENTS.md`, `README.md`, `pyproject.toml`, `src/asha_vani/language/`, `data/asha_workers.json` | Project-wide rules, system connection map, dependency manifest, locale files (`hi`/`ta`/`te`), ASHA worker phone registry, and language routing. |

---

## 3. System Connection Graph (How Every Node Connects)

```mermaid
flowchart LR
  subgraph Browser["Browser Workspace (/simulator)"]
    Nokia["Right 25%: Nokia Simulator\n(Mic 8kHz + Noise Toggle + CALL/OVER/END)"]
    PHC["Left 75%: PHC Register Table\n+ Slide-Over Turn Inspector Drawer"]
  end

  subgraph Voice["Person A: src/asha_vani/voice/ + server.py"]
    WS_Call["/ws/call WebSocket"]
    Audio["voice/audio.py\n8kHz PCM16 · 300-3400Hz · μ-law\n1024-byte FrameBuffer · SNR Noise"]
    Session["voice/session.py (CallSession)\nOrdered turn_queue + Half-Duplex Gate\n(Mute mic during TTS + 200ms tail)"]
    STT["voice/stt.py\nGnani Prisma STT + EOU Detector\n(~1.2s pause OR 'over' keyword)"]
    Runner["voice/turn_runner.py\nTurnRunner Adapter"]
    TTS["voice/tts.py\nGnani Timbre TTS + Fixed Script Cache"]
    Events["voice/events.py\nEventSink Megaphone"]
    WS_Console["/ws/console WebSocket"]
  end

  subgraph Logic["Person B: src/asha_vani/ (Core Logic)"]
    Graph["graph.py (call_graph)\nextract -> merge -> validate -> triage\n-> collect | repeat | readback | confirm"]
    Val["validation.py\nHard/Soft Limits + BP Order"]
    Triage["triage.py\nDeterministic Rules R1-R8"]
    Schemas["schemas.py\nExtractedVisit · ValidationResult · TriageResult"]
  end

  Nokia -- "8kHz PCM16 frames" --> WS_Call --> Audio --> Session
  Session -- "1024-byte frames (when unmuted)" --> STT
  STT -- "Final Utterance (seq 1, 2...)" --> Session
  Session -- "run_turn(session_id, seq, transcript)" --> Runner
  Runner -- "ainvoke(CallState, thread_id)" --> Graph
  Graph --> Val & Triage
  Val & Triage --> Schemas
  Graph -- "reply_text + next_action + state" --> Runner --> Session
  Session -- "reply_text" --> TTS -- "TTS Audio bytes" --> WS_Call --> Nokia
  Session -- "call_started / turn_completed / call_ended" --> Events --> WS_Console --> PHC
```

---

## 4. Handoff Contracts & Known Integration Points

### 4.1 `TurnRunner` Bridge (`voice/turn_runner.py` ↔ `graph.py`)
- `CallSession` calls `await turn_runner.run_turn(session_id, utterance_seq, transcript) -> TurnOutput`.
- `LangGraphTurnRunner` passes the transcript to the graph with `thread_id=session_id`; extraction, patient/visit accumulation, validation, triage, follow-up prompts, and confirmation state live in the graph checkpoint.
- The output shape remains `TurnOutput` so `CallSession` and existing turn events can consume it. `utterance_seq` remains available for event ordering/idempotency.
- Current event names and payloads are a **draft**. Person A and Person B must approve them before treating them as a stable DB/API contract.

### 4.2 Edge-Case Invariants Enforced in Code
1. **Half-Duplex Anti-Echo:** Drop all incoming mic frames while TTS is playing + **200 ms tail mute** after TTS completes.
2. **End-of-Utterance:** Trigger on ~1.2s silence/Prisma final event **OR** trailing `"over"` keyword (strip `"over"` before extraction).
3. **Strict Turn Ordering:** One `turn_queue` worker per `CallSession`; two utterances from the same call never race.
4. **Exact Framing:** `FrameBuffer` outputs exact **1024-byte** (512-sample, 64 ms @ 8 kHz PCM16) frames.
5. **No Flickering Partial Transcripts on Dashboard:** Only completed turns (`turn_completed`) update the PHC Register table and the Slide-Over Pipeline Inspector drawer.

---

## 5. Additional Documentation

- `docs/furrow-design.md` — Furrow field-records UI design specification.
- `docs/evon-kaggle-setup.md` — Hosting Gnani Evon v3.3 (`30B-A3B`) on Kaggle 2× T4 GPUs.
- `docs/exotel-setup.md` — Exotel AgentStream PSTN WebSocket configuration.
- `docs/FUTURE_ROADMAP_AND_SCALING.md` — Pan-India language and village deployment roadmap.

