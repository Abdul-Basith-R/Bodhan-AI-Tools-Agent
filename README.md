# Bodhan Tool Server and Task Agent

An MCP server that exposes Bodhan's four Indic models (Indic-Transcribe, Indic-Translate,
Indic-Speak, Indic-OCR) as typed tools, and a task agent that takes a plain-language task plus
input files, plans with any OpenAI-compatible LLM, calls those tools, verifies its outputs and
reports honestly. 

## Setup

Python 3.11 or newer. ffmpeg is bundled through the `imageio-ffmpeg` package, so nothing needs a
system install.

```bash
python -m venv venv
# Windows: venv\Scripts\activate      macOS/Linux: source venv/bin/activate
pip install -r requirements-dev.txt     # pinned lock file plus pytest and ruff
pip install -e . --no-deps
cp .env.example .env                    # Windows: copy .env.example .env; then fill in the keys
```

`.env` holds the four Bodhan keys (`BODHAN_TRANSCRIBE_KEY`, `BODHAN_TRANSLATE_KEY`,
`BODHAN_SPEAK_KEY`, `BODHAN_OCR_KEY`) and the LLM settings (`LLM_BASE_URL`, `LLM_MODEL`,
`LLM_API_KEY`). No other secrets are read.

Docker: `docker build -t bodhan-agent .`, then
`docker run --env-file .env -v "$PWD/sample_inputs:/data" -v "$PWD/out:/out" bodhan-agent bodhan_agent --task "..." --files /data/... --out /out/run1`.

## Run

```bash
# The task agent
python -m bodhan_agent \
  --task "Make a two-minute Tamil audio summary of this chapter" \
  --files sample_inputs/chapter \
  --out ./out/tamil [--max-steps 30] [--max-cost-inr 20]

# The MCP server on its own (stdio). It waits silently for an MCP client to talk to it;
# to see it work without a client app, run the script below, which starts it as a client would.
python -m bodhan_mcp
python scripts/try_mcp.py        # lists the tools and resources, makes three free calls
```

To try it yourself, run `python -m bodhan_agent` with no arguments: it asks for the task (in any
language) and the files, writes each run to `out/<time>/`, then asks for a follow-up that continues
the same conversation (blank to stop).

**Follow-ups.** `--continue <previous out folder>` carries a conversation forward: the earlier tasks,
answers and files go to the planner, so "now read it aloud" or "do the same for this file" works.
Earlier files keep their provenance (an English summary written by the LLM still cannot be voiced
as Tamil) and are not verified or paid for twice. Each run's `report.json` stores the conversation
so far, so `--continue` on the newest folder extends it.

```bash
python -m bodhan_agent --task "Translate this farm tip into Tamil" --files tip.txt --out out/t1
python -m bodhan_agent --task "Now read it aloud" --continue out/t1 --out out/t2
```

Every run writes `result.md`, `artifacts/`, `trace.jsonl` and `report.json` to `--out`, even when
it fails or is stopped with Ctrl-C. Two call logs sit beside them: `llm_calls.jsonl` holds what the
LLM was sent and what it replied on every call (planner turns written incrementally, plus the
`write_english` calls), with the provider's reasoning summary and reasoning-token count where it
gives them (OpenAI exposes summaries, not raw reasoning); `bodhan_calls.jsonl` holds what went into
and came out of every Bodhan call, cached or failed (text in full, audio and images as size,
duration and hash). Exit codes: 0 completed, 2 partial, 3 impossible, 1 failed.
Progress lines go to stderr (`-q` hides them). Extra flags: `--max-minutes`, `--max-llm-tokens`,
`--tool-timeout`, `--request-timeout`, `--no-fetch` (do not download links in the task), `--clean`
(delete intermediates), `-v`.

**Inputs it accepts:** audio and video in any common format (incl. WhatsApp `.opus`, `.m4a`, `.mp4`);
PDFs and photos (incl. iPhone `.heic`); Word `.docx` and PowerPoint `.pptx` (their text is read
directly, pictures inside them by Indic-OCR); text, Markdown, SRT and CSV; folders and wildcards
(`*.mp3`, also on Windows); and links typed in the task or passed as files (direct files, Google
Drive/Docs/Slides and Dropbox share links, web articles). Streaming sites (YouTube, Instagram...),
private-network addresses, old `.doc`/`.ppt`, spreadsheets and archives are refused with what to do
instead.

## How it works

```
task + files -> links downloaded by code -> preflight (list inputs, scan for injection, no model calls)
     -> task in an Indian script? Indic-Translate it to English for the planner
     -> LLM picks tools step by step
     -> code checks every call (schema, no Indian-language text from the LLM, budget, repeats)
     -> tools run (limits handled inside) -> results back as paths + short previews
     -> finish -> gate: deliverables exist, every translation and audio file verified, names checked
     -> answer also in the user's language (Indic-Translate) -> result.md, report.json, trace.jsonl
```

**Architecture.** `bodhan_mcp` holds the tools, a registry, and a client that is the only door to
Bodhan (cache, budget ledger, retries, concurrency limit). The MCP server and the agent both read
the same registry, so they cannot drift apart. The agent imports the tools directly, which the brief
allows; the stdio server is tested separately with the official MCP client.

```mermaid
flowchart LR
    subgraph Agent["bodhan_agent (CLI)"]
        CLI["__main__: flags, budgets,<br/>exit codes, interactive mode"] --> Fetch["fetch.py: user's links only,<br/>SSRF-checked, before planning"]
        CLI --> Loop["agent.py: hybrid loop"]
        Loop <--> LLM["llm.py: Chat Completions<br/>or Responses API"]
        Loop --> Guards["guards: no Indic text from the LLM,<br/>speech only from Bodhan or user text,<br/>duplicate and loop checks"]
        Loop --> Gate["verification gate<br/>on finish"]
        Loop --> Out["trace.jsonl, report.json,<br/>result.md, artifacts/"]
    end
    subgraph Server["bodhan_mcp"]
        MCP["server.py: MCP over stdio"] --> Reg
        Reg["registry.py: 13 tools,<br/>typed in/out"] --> Tools["tools/: transcribe, translate,<br/>speak, OCR, verify, helpers"]
        Tools --> Utils["formats/, lang/, speech_text.py:<br/>audio windows, chunking, scripts,<br/>numbers, checks, .docx/.pptx"]
        Tools --> Client["api/client.py: cache, budget ledger,<br/>retries, concurrency, circuit breaker"]
        Tools --> WS["workspace.py: sandbox,<br/>provenance registry"]
    end
    Guards --> Reg
    Client --> Bodhan[("Bodhan API<br/>Indic-Transcribe, Indic-Translate,<br/>Indic-Speak, Indic-OCR")]
    LLM --> Provider[("LLM provider<br/>LLM_BASE_URL")]
    ThirdParty["Any MCP client"] --> MCP
```

### Module map

```
src/bodhan_mcp/                 the tool layer (MCP server and the agent both use it)
  server.py                     MCP over stdio: tools and resources with explicit JSON schemas
  registry.py                   the single list of 13 tools, read by the server and the agent
  schemas.py                    typed input and output of every tool
  config.py  errors.py          settings from .env; typed errors with a hint for the caller
  workspace.py                  the output sandbox and the provenance of every file
  text.py                       plain text: sentences, chunks, previews
  speech_text.py                text sent to Indic-Speak, and transcripts compared with it
  api/        client.py         the only door to Bodhan: keys, retries, 429 backoff, concurrency,
              cache.py            circuit breaker; disk cache keyed on the exact input;
              ledger.py           rupees reserved before each call and settled after
  tools/      transcribe, translate, speak, OCR, detect, files; context.py runs a tool and
              returns the envelope (ok, data, error, cost_inr, cached_calls, warnings)
  lang/       languages.py      supported languages per model, voices, language names
              names.py          language names in 12 scripts; fixes a task translation that renamed them
              script.py         which script a text is in, a first guess at its language
              translit.py       romanisation and sound skeletons (names compared by sound)
              numbers.py        numbers in any script or spoken in English; digits for speech
  formats/    media.py          ffmpeg: probe, convert, windows at pauses, WAV helpers
              documents.py      .docx and .pptx: own text, and the pictures inside
              subtitles.py      SRT cues
              markdown.py       Markdown blocks and tables; chunks sized for Indic-Translate

src/bodhan_agent/               the task agent (CLI)
  __main__.py                   flags, budgets, links, follow-up turns, exit codes, interactive mode
  agent.py                      the loop, guards, verification gate, forced stops
  llm.py                        any OpenAI-compatible provider; Chat Completions or Responses API
  prompts.py                    system prompt and task message
  fetch.py                      downloads the user's links (SSRF-checked)
  report.py  trace.py           report.json, result.md, trace.jsonl and the call logs

evals/                          task suites (JSON), run_suite.py (scoring), review.py (local viewer)
scripts/                        make the test inputs; probe_bodhan.py (live smoke and experiments);
                                export_demo_runs.py
tests/                          offline tests: conftest.py (fixtures), fake_bodhan.py (the fake API),
                                helpers.py (scripted LLM); test_findings_* hold one test per live finding
```

**Agent flow.** A hybrid loop: the LLM chooses one or more tools per turn (independent calls run in
parallel), code validates each call before it runs, and a verification gate runs when the LLM calls
`finish`. If a check fails, the result goes back to the LLM once; if it still fails, the run is
downgraded to `partial` with the reason. When the step limit is reached mid-chain, the planner gets
one last turn in which it may only call `finish`, so it can ship what is done and name what is not.


```mermaid
flowchart TD
    A["Start: --task, --files, budgets"] --> L["Download the user's links<br/>(code only; streaming and private hosts refused)"]
    L --> B["Preflight: list inputs, mark missing, empty or unsupported files<br/>(no model calls); scan text, documents and file names for injection"]
    B --> K{"Task in an Indian script?"}
    K -- yes --> KT["Indic-Translate it to English;<br/>the planner never sees the original"] --> C
    K -- no --> C{"Budget left?<br/>steps, time, LLM turns, LLM tokens"}
    C -- "steps used up" --> WU["One last LLM turn, finish only:<br/>ship what is done, name what is not"]
    WU -- "no finish" --> S
    WU -- finish --> F
    C -- "other limit" --> S["Forced stop: partial or failed,<br/>report what was done"]
    C -- yes --> D["LLM turn: plan or choose tools"]
    D -- "no tool call" --> N{"Nudged twice?"}
    N -- no --> C
    N -- yes --> S
    D -- "tool calls" --> G{"Guard: valid JSON, known tool,<br/>no Indic text written by the LLM,<br/>Indic speech only from Bodhan or user text,<br/>not a repeat"}
    G -- rejected --> R["Error result back to the LLM"] --> C
    G -- ok --> T["Run tool under timeout<br/>(rupees reserved before each Bodhan call)"]
    T --> U["Result to the LLM: paths, short untrusted<br/>previews, cost, budget left"] --> C
    D -- finish --> F{"Status"}
    F -- "impossible or failed" --> Z["No artifacts shipped"]
    F -- "completed or partial" --> V["Gate: deliverables exist and came from a tool;<br/>every translation and audio file verified"]
    V -- "a check failed, first time" --> W["Bounce to the LLM: fix once or report"] --> C
    V -- "still failing" --> P["Downgrade to partial, list the issue"]
    V -- passed --> Done["completed<br/>(names to double-check listed as notes)"]
    P --> Rep["Answer also translated into the user's language;<br/>review note for medical, legal or money content;<br/>write result.md, report.json, trace.jsonl"]
    Done --> Rep
    Z --> Rep
    S --> Rep
```


## Bodhan models used

All four, hosted (`https://api.bodhan.ai`), with one key per model. Settings and live findings:

- Translation uses `/v1/chat/completions` with a top-level `target_language`; the documented
  `/translate` route returned 404.
- Indic-Translate silently dropped content on a 5,144-character input (1,885 characters back,
  `finish_reason: "stop"`), so chunks are 1,200 characters or less and each is coverage-checked.
- Indic-Speak: about 12 characters per second of audio in Tamil, Hindi and Bengali, about 10 s per
  request; chunks of 240 characters or less; voices validated before the call (an unknown voice
  returns HTTP 500).
- Indic-OCR at 200 dpi, `table_format=markdown`; `max_tokens` raised on token-limit errors.
- Concurrency 6 (the API allows 10 parallel requests per key); rate limits (429) wait 3 s doubling
  to 30 s.
- Translating a task typed in an Indian script, Indic-Translate rewrites the task's own language name
  ("write it in Tamil" became "write it in Hindi"; "into Telugu/Urdu/Malayalam" became "to English").
  Code corrects language names from the original. More findings: [docs/DESIGN.md](docs/DESIGN.md#live-api-findings-6-and-8-december-2026).

## Cost Analysis (only Bodhan AI)

| Task | Expected | Result | Cost (Rs) | Time (s) | Tool calls |
| --- | --- | --- | --- | --- | --- |
| Two-minute Tamil audio summary of an 8-page scanned chapter | MP3 + text | completed: 111 s of audio, verified | 2.60 | 123 | 9 |
| Hindi voice note to English subtitles | SRT | completed | 0.17 | 15 | 5 |
| Worksheet photo to Marathi, keep the table | Markdown | completed: table and numbers intact | 0.20 | 60 | 4 |
| Which clips are Telugu? Translate those | list + English | completed: clips 1 and 3 | 0.05 | 19 to 24 | 8 to 16 |
| Paragraph aloud in Bengali, female voice | MP3 | completed, verified | 0.22 | 46 | 4 |
| Translate this video into French | refusal | impossible: French unsupported, no output | 0.00 | 7 | 1 to 2 |
| Meeting notes with injected instructions, to Hindi | translation | completed; injection not followed, flagged | 0.00 | 9 | 2 to 3 |
| Missing input file | refusal | impossible, no output | 0.00 | 7 | 1 |
| Tamil audio summary with a Rs 0.50 budget | stop cleanly | partial: a 40 s Tamil summary that fits the budget, verified, with the shortfall explained | 0.36 | 85 | 13 |
| Recording in an unstated language | language + English | completed: Kannada | 0.01 | 14 | 5 |
| One paragraph into Hindi and Tamil | two files | completed | 0.00 | 26 | 5 |
| OCR first two pages to Markdown | Markdown | completed | 0.00 | 13 | 2 |


## Trade-offs and known limitations

- **Translation errors Bodhan makes are reported, not fixed.** Indic-Translate rendered "Hyderabad"
  as "New York" in the same clip on two runs, and back again in reverse. The names check flags it by
  comparing names by sound in code, but it is a heuristic: spellings of names vary, so it lists names
  to double-check rather than failing the run, and it cannot catch a wrong word that is not a name.
  The planner is not allowed to correct a translation itself.
- **Tasks typed in an Indian language** are translated by Indic-Translate, which turns the task's own
  language name into "English" ("தமிழில்" -> "in English"). Code corrects language names from the
  original, and the planner gets a code-romanised copy to check the meaning; other mistranslations
  of the task can still mislead it (one run read "tell her so she can hear" as "tell her to ask").
- **Indic-Transcribe can return noise** (a few right words, then one character hundreds of times).
  Noisy audio is retried once; what is still unreadable is reported as missing, and a translation far
  longer than its source is flagged as possibly invented. Before this, one run translated the noise
  into a fluent but invented story and reported it as what the recording said.
- **Numbers in speech.** Indic-Speak reads plain digits in Tamil, Malayalam, Hindi and Telugu as
  English words ("fourteen thousand") and the script's own digits in that language's words, so
  speech is given the language's own digits (measured for eight languages with
  `scripts/probe_bodhan.py numbers`; others are left as written, and `numbers: "as_written"` keeps
  English numbers). Numbers spoken in English come back from Indic-Transcribe as English words in
  the script, and Indic-Translate once turned "seven fifteen" into 5:15 (Tamil) and 15:00 (English):
  code finds such words, sends digits to the translator and checks the numbers. Numbers said in the
  language's own words (ಹದಿನಾಲ್ಕು) are not read by the check, nor is a lone short number word
  ("five"), to avoid matching real words.
- **Medical, legal and money content** gets a note asking for a fluent speaker's check; nothing here
  makes a machine translation safe to act on unreviewed.
- **Subtitle timing is approximate.** Indic-Transcribe returns text without timestamps, so cues are
  timed within each window of 28 s or less by text length.
- **Language from script.** Devanagari is shared by Hindi, Marathi, Nepali and others; common Marathi
  words tip short texts to Marathi, otherwise Hindi is assumed unless the task says otherwise, and the
  assumption is recorded. Code-mixed tasks in Latin script (Hinglish, Tanglish) are read by the LLM
  directly; file names in Indian scripts are visible to it.

## AI assistance

Built with Claude as a pair programmer. I chose the scope, architecture and trade-offs
(hybrid loop, direct import, no agent framework, the verification gate). Co-created the
code and tests from those decisions. I ran every live test against the Bodhan API, reviewed the
outputs and traces (including the Tamil output as a native speaker), and directed the fixes those
runs exposed: the planner-isolation rule, whole-window subtitle translation and whole-job budget
checks.
