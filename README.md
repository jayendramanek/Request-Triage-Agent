# Request Triage Agent

An advisory AI-powered **Request Triage Agent** built with **Python 3.12**, **LangGraph**, **LangChain**, **Pydantic v2**, and the **Model Context Protocol (MCP)** Python SDK.

> **Quick Start (Docker + Local Ollama — Easiest):**
> ```bash
> docker compose --profile ollama up -d ollama
> docker compose exec ollama ollama pull qwen2.5:7b   # one-time model download
> docker compose --profile ollama run --rm -it app
> ```
> Run automated tests inside Docker anytime: `docker compose --profile test run --rm triage-tests`
> Stop everything when done: `docker compose --profile ollama down`

---

## 1. Project Overview

The Request Triage Agent receives natural-language employee requests, classifies them, extracts structured details, deterministically validates whether mandatory information is present, queries synthetic policy documents over a real MCP STDIO server when ready, evaluates policy evidence, and produces a strictly grounded advisory JSON/CLI response.

> **Advisory Notice:** This is a focused technical prototype. It does not access real employee case databases, make final business decisions, or take automated case actions.

---

## 2. Assignment Objective

Demonstrate a clean, locally runnable, testable agent workflow that:
- Separates LLM understanding from deterministic business validation rules.
- Integrates with an independent policy search server using real MCP communication (not direct Python imports).
- Enforces strict grounding in retrieved synthetic policy excerpts and refuses to invent policy answers or case statuses.
- Handles LLM, validation, and MCP errors gracefully with structured responses.

---

## 3. Technology Stack

- **Language:** Python 3.11+ (verified on Python 3.12.10)
- **Workflow Orchestration:** `langgraph` (`1.3.4`)
- **LLM Integration:** `langchain` (`1.7.0`), `langchain-core` (`1.9.5`), `langchain-ollama` (`1.2.0`), `langchain-openai` (`1.8.10`)
- **MCP Integration:** `mcp` (`2.3.0`) using `MCPServer` + `stdio_client` (`ClientSession`)
- **Schemas & Validation:** `pydantic` (`2.14.4`, v2)
- **Configuration:** `python-dotenv` (`1.2.4`)
- **Retrieval:** Pure-Python hybrid keyword + unigram/bigram TF-IDF cosine similarity (`mcp_server/policy_search.py`)
- **Testing:** `pytest` (`9.2.0`), `pytest-asyncio` (`1.5.0`)

---

## 4. Architecture Diagram

```mermaid
flowchart TD
    A["Incoming Employee Request (CLI)"] --> B["classify_request (LLM Structured Output)"]
    B --> C["extract_information (LLM Structured Output)"]
    C --> D["validate_information (Deterministic Python Rules)"]
    D -->|"Sufficient = False"| E["return_missing_information"]
    D -->|"Sufficient = True"| F["search_policy (MCP STDIO Client)"]
    F -->|"STDIO JSON-RPC"| G["MCP Server: search_policy Tool"]
    G -->|"Hybrid Retrieval"| H["Synthetic Markdown Policies (policies/*.md)"]
    H --> G
    G --> F
    F --> I["evaluate_policy_evidence"]
    I --> J["generate_recommendation (Grounded LLM / Fallback)"]
    E --> K["Structured TriageResponse (JSON / CLI)"]
    J --> K
```

---

## 5. Workflow Explanation

A single unified LangGraph `StateGraph` (`agent/graph.py`) processes every request through six core nodes (plus the early clarification terminal node):

1. **`classify_request`**: Classifies the request into one of `new_request`, `existing_case_follow_up`, `policy_guidance`, or `other_or_unclear`.
2. **`extract_information`**: Extracts structured fields (`concern_description`, `incident_period`, `case_reference`, `submission_period`, `policy_topic`, `clarification_needed`) using `null` for missing details.
3. **`validate_information`**: Applies deterministic Python rules (`agent/validator.py`) to check category-specific required fields.
4. **Conditional Branch (`route_after_validation`)**:
   - **If insufficient / unclear:** Routes to `return_missing_information` (`recommended_action = "request_missing_information"`), skipping MCP search.
   - **If sufficient:** Routes to `search_policy` (spawns/connects to the MCP server over STDIO and calls `search_policy`).
5. **`evaluate_policy_evidence`**: Distinguishes four outcomes (sufficient evidence, empty search result, insufficient excerpt, or MCP retrieval failure).
6. **`generate_recommendation`**: Synthesizes a grounded advisory `TriageResponse` citing only returned policy references.

---

## 6. Classification Approach

Classification (`agent/classifier.py` + `agent/prompts.py`) uses LangChain `with_structured_output(ClassificationOutput)` with explicit instructions distinguishing:
- **`new_request`**: Reporting a new concern or asking how to submit one.
- **`existing_case_follow_up`**: Requesting an update, adding details, or asking whether to resubmit a previously reported concern.
- **`policy_guidance`**: General policy questions with no specific incident or prior case follow-up.
- **`other_or_unclear`**: Ambiguous workplace requests where intent cannot be reliably determined.

The prompt explicitly forbids classifying general policy questions or existing-case follow-ups as `new_request`.

---

## 7. Information Extraction Approach

Extraction (`agent/extractor.py`) uses `with_structured_output(ExtractionOutput)` to populate:
- `concern_description`
- `incident_period`
- `case_reference`
- `submission_period`
- `policy_topic`
- `clarification_needed`

The prompt enforces `null` for unstated fields and forbids guessing dates, references, or descriptions.

---

## 8. Business Validation Rules

Validation is implemented deterministically in `agent/validator.py` via `validate_request(category, extracted_information)`:
- **`new_request`**: Requires both `concern_description` **and** `incident_period` (rejects trivial placeholders like `"something"`).
- **`existing_case_follow_up`**: Requires at least one of `case_reference` **or** `submission_period` (never requires both).
- **`policy_guidance`**: Requires a clearly identifiable `policy_topic`.
- **`other_or_unclear`**: Always fails validation, skips policy search, and requests clarification.

---

## 9. MCP Architecture and Communication

- **Server (`mcp_server/server.py`)**: Independently runnable `MCPServer("request-triage-policy-server")` exposing exactly one tool: `search_policy(query: str, category: str = "")`. Logging is directed to `stderr` so `stdout` carries clean JSON-RPC frames.
- **Client (`agent/mcp_client.py`)**: `MCPPolicyClient` connects over real `stdio_client` + `ClientSession`, initializes the MCP session, invokes `search_policy` with configurable timeout (`MCP_REQUEST_TIMEOUT_SECONDS`), validates returned JSON via Pydantic (`PolicyReference`), and shuts down the subprocess cleanly.

---

## 10. Policy Retrieval Approach

`mcp_server/policy_search.py` implements `HybridPolicyRetriever` over heading-level sections parsed from the four Markdown documents in `policies/`:
- **Tokenization, Stemming & Concept Normalization**: Applies lightweight morphological normalization (`-ies`, `-ly`, `-ing`, `-ed`, plural folding), removes English stop words plus generic policy/time meta-terms (`policy`, `company`, `employee`, `days`, `many`, etc.), and maps domain paraphrases (`penalized`/`fired` → retaliation, `side business`/`supplier` → conflict of interest, `second ticket` → case follow-up) into canonical concept clusters.
- **Hybrid Scoring**: Combines word & concept TF-IDF cosine similarity (`0.45`), character 3–4 gram TF-IDF similarity (`0.25`), and normalized term/concept overlap (`0.30`), plus a small category-affinity tie-breaker (`+0.04`) applied only when genuine lexical/concept overlap (`base_score >= 0.16`) exists.
- **Controlled Empty Results**: Returns `[]` when no section meets the relevance threshold, avoiding fabricated or irrelevant matches.

---

## 11. Evidence Evaluation, Citation Validation & Security

- **Programmatic MCP Citation Verification (`agent/citation_validator.py`)**: Every `PolicyReference` returned by MCP is verified against the real files in `policies/` (`source_filename` exists without path traversal, `policy_id` matches the document header, and `relevant_excerpt` appears in the document).
- **Programmatic Output Citation & Factual-Grounding Validation**: LLM-generated `recommendation` and `reasoning` text is scanned for `POL-\d+` IDs and `*.md` filenames AND checked sentence-by-sentence via `validate_factual_grounding` against the specifically cited policy passage(s) for unsupported numeric/timeline claims (e.g. invented deadlines or dollar amounts) or ungrounded domain terms; any unverified citation or unsupported factual claim triggers conservative fallback to verified excerpts (`policy_information_sufficient = False`) and recommends human review.
- **Prompt-Injection & Unsupported Extraction Defense (`agent/security.py`)**: Untrusted inputs are sanitized, scanned for instruction-override/role-hijack/policy-fabrication patterns, wrapped in `<employee_request>` delimiters, and post-checked (`filter_unsupported_extractions`) so LLM-hallucinated case references, periods, or vague placeholders are stripped before validation.
- **Evidence Sufficiency States (`agent/recommender.py`)**:
  - **A. Relevant policy found & evidence sufficient:** Synthesizes grounded guidance with verified citations.
  - **B. No matching policy found (`[]`):** Sets `policy_information_sufficient = False` and recommends human review without inventing an answer.
  - **C. Policy found but evidence insufficient:** Sets `policy_information_sufficient = False`, explains the limitation, and recommends human review.
  - **D. MCP server unavailable / error:** Sets `retrieval_error`, `policy_information_sufficient = False`, `policy_references = []`, and explains the retrieval failure.

---

## 12. Structured Output Schema

Every response conforms to `TriageResponse` (`agent/schemas.py`):

```json
{
  "category": "existing_case_follow_up",
  "extracted_information": {
    "concern_description": "Possible conflict of interest",
    "incident_period": null,
    "case_reference": null,
    "submission_period": "two weeks ago",
    "policy_topic": null
  },
  "missing_information": [],
  "recommended_action": "follow_up_existing_case",
  "recommendation": "Do not submit a duplicate new request. Follow up on your existing case through the Case Intake Desk using your approximate submission period (POL-002, case_management_policy.md). This recommendation is advisory.",
  "reasoning": "Case Management Policy (POL-002) instructs employees to follow up using their submission period or case reference rather than opening a duplicate request.",
  "policy_references": [
    {
      "policy_id": "POL-002",
      "policy_title": "Case Management Policy",
      "source_filename": "case_management_policy.md",
      "relevant_excerpt": "[2. Avoiding Duplicate Submissions] Employees who have already reported a concern must not submit a new request simply because they have not yet received an update..."
    }
  ],
  "policy_information_sufficient": true,
  "retrieval_error": null,
  "advisory": true
}
```

Allowed `recommended_action` values:
- `provide_policy_guidance`
- `request_missing_information`
- `follow_up_existing_case`
- `submit_new_request`

---

## 13. Error Handling

- **LLM errors (`LLMInvocationError`)**: Connection failures, timeouts, missing API keys, and malformed structured payloads are caught cleanly, logged without exposing secrets, and converted into a safe `TriageResponse` recommending manual assistance.
- **MCP errors (`MCPConnectionError`, `MCPToolExecutionError`, `MCPMalformedResponseError`)**: Subprocess startup errors, timeouts, tool `isError` flags, and invalid JSON/schema payloads populate `retrieval_error` while returning a valid `TriageResponse` with `policy_references = []` and `policy_information_sufficient = False`.
- **Empty search vs. failure**: Empty `[]` from `search_policy` leaves `retrieval_error = null`; technical failures populate `retrieval_error`.

---

## 14. Project Directory Structure

```text
z2oneAI-int-task/
├── agent/
│   ├── __init__.py
│   ├── citation_validator.py
│   ├── classifier.py
│   ├── config.py
│   ├── extractor.py
│   ├── graph.py
│   ├── llm.py
│   ├── mcp_client.py
│   ├── nodes.py
│   ├── prompts.py
│   ├── recommender.py
│   ├── schemas.py
│   ├── security.py
│   ├── state.py
│   └── validator.py
├── mcp_server/
│   ├── __init__.py
│   ├── policy_search.py
│   └── server.py
├── policies/
│   ├── case_management_policy.md
│   ├── conflict_of_interest_policy.md
│   ├── employee_workplace_guidance.md
│   └── reporting_concerns_policy.md
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_citation_and_security.py
│   ├── test_classification.py
│   ├── test_mcp_failure.py
│   ├── test_mcp_integration.py
│   ├── test_policy_search.py
│   ├── test_validation.py
│   └── test_workflow.py
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── main.py
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## 15. Installation Instructions

```bash
python -m venv .venv
```

Activate the virtual environment:
- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

---

## 16. Environment Configuration

Copy `.env.example` to `.env` and configure your provider:

```bash
cp .env.example .env
```

Key environment variables:
- `LLM_PROVIDER`: `ollama` or `openai`
- `OLLAMA_MODEL` / `OLLAMA_BASE_URL`: Ollama model and local endpoint
- `OPENAI_API_KEY` / `OPENAI_MODEL`: OpenAI credentials and model (never commit `.env`)
- `MCP_SERVER_COMMAND` / `MCP_SERVER_ARGS`: Optional override for launching the MCP STDIO server (defaults to the active Python interpreter running `-m mcp_server.server`)
- `MCP_REQUEST_TIMEOUT_SECONDS`: Timeout for STDIO tool calls (default `15`)
- `MCP_MAX_RESULTS`: Maximum policy passages returned (default `3`)

---

## 17. How to Run Ollama or Configure OpenAI

### Option A: Local Ollama
1. Install Ollama and pull a tool/structured-output capable model:
   ```bash
   ollama pull qwen2.5:7b
   ollama serve
   ```
2. Set in `.env`:
   ```env
   LLM_PROVIDER=ollama
   OLLAMA_MODEL=qwen2.5:7b
   OLLAMA_BASE_URL=http://localhost:11434
   ```

### Option B: OpenAI API
Set in `.env`:
```env
LLM_PROVIDER=openai
OPENAI_API_KEY=your-key-here
OPENAI_MODEL=gpt-4o-mini
```

---

## 18. How to Start and Test the MCP Server

Start the MCP server standalone (STDIO transport):

```bash
python -m mcp_server.server
```

Run the real MCP STDIO integration tests (spawns the server over STDIO and verifies tool discovery + policy search):

```bash
python -m pytest tests/test_mcp_integration.py -v
```

---

## 19. How to Run the Application

Interactive CLI session (supports multiple requests):

```bash
python main.py
```

Single-request mode:

```bash
python main.py --request "What is the conflict of interest policy?"
```

Single-request raw JSON output:

```bash
python main.py --request "What is the conflict of interest policy?" --json
```

### Option C: Run and Deploy with Docker / Docker Compose (Recommended)

Ensure Docker Desktop (or Docker Engine) is running.

#### 1. Self-Contained Docker + Bundled Ollama (Zero Host Setup)

Start the bundled Ollama container and pull the model once (stored persistently in the `ollama_data` volume):

```bash
docker compose --profile ollama up -d ollama
docker compose exec ollama ollama pull qwen2.5:7b
```

Run the interactive Request Triage Agent CLI (automatically connects to `http://ollama:11434` and spawns `mcp_server.server` internally via STDIO):

```bash
docker compose --profile ollama run --rm -it app
```

Or process a single request without entering interactive mode:

```bash
docker compose --profile ollama run --rm app --request "What guidance applies to possible conflicts of interest?"
docker compose --profile ollama run --rm app --request "What is the conflict of interest policy?" --json
```

Stop the background Ollama container when done (keeps your pulled model in `ollama_data`):

```bash
docker compose --profile ollama down
```

#### 2. Docker with Host Ollama or OpenAI

If Ollama is already running on your host (`http://host.docker.internal:11434`), or if you set `LLM_PROVIDER=openai` and `OPENAI_API_KEY` in `.env`:

```bash
docker compose build
docker compose run --rm -it triage-agent
```

Single-request mode:

```bash
docker compose run --rm triage-agent --request "What guidance applies to possible conflicts of interest?"
docker compose run --rm triage-agent --request "What is the conflict of interest policy?" --json
```

Managed start / stop lifecycle:

```bash
docker compose up -d
docker attach request-triage-agent   # Ctrl+P, Ctrl+Q to detach
docker compose stop
docker compose down
```

#### 3. Run Automated Tests or Standalone MCP Server in Docker

```bash
# Run full pytest suite inside the container
docker compose --profile test run --rm triage-tests

# Run the MCP STDIO server standalone
docker compose --profile mcp run --rm -i mcp-server
```

### Example Input & Output

Input:
> `I submitted a conflict of interest concern two weeks ago but haven't received an update.`

Output:
```text
Category: existing_case_follow_up

Extracted Information:
- Concern description: Possible conflict of interest
- Submission period: two weeks ago

Missing Information:
- None

Recommended Action:
follow_up_existing_case

Recommendation:
Do not submit a duplicate new request. Follow up on your existing case through the Case Intake Desk using your case reference or approximate submission period (POL-002, case_management_policy.md). This recommendation is advisory.

Policy References:
- [POL-002] Case Management Policy (case_management_policy.md): [2. Avoiding Duplicate Submissions] ...

Advisory: This recommendation is not a final business decision.
```

---

## 20. How to Execute Automated Tests

```bash
python -m pytest -v
```

Tests are deterministic and run without network access or external LLM APIs (using mocked `BaseChatModel` implementations alongside unit tests and real local STDIO MCP client-server integration tests).

---

## 21. Test Results

Observed automated test output:
- **Local Python 3.12.10 (`.venv\Scripts\python.exe -m pytest -v`):** `61 passed in 8.22s`
- **Linux Docker container (`docker compose --profile test run --rm triage-tests`):** `61 passed in 9.28s`

Verified test modules:
- `tests/test_citation_and_security.py` (14 passed): authentic & tampered MCP reference verification, hallucinated LLM citation blocking, per-sentence ungrounded numeric/non-numeric factual claim blocking, conservative sufficiency on fallback, prompt-injection defense, unsupported/vague extraction filtering, LLM timeouts across stages, and MCP subprocess timeout handling.
- `tests/test_classification.py` (6 passed): all 4 categories, malformed LLM output, LLM connection failure.
- `tests/test_mcp_failure.py` (5 passed): MCP tool failure, broken subprocess command, malformed JSON payload, `isError` payload, direct `MCPConnectionError`.
- `tests/test_mcp_integration.py` (3 passed): real STDIO tool listing (`["search_policy"]`), real STDIO policy retrieval + controlled empty search, end-to-end `RequestTriageAgent` with real MCP server.
- `tests/test_policy_search.py` (10 passed): conflict of interest retrieval, case follow-up retrieval, multi-policy retrieval, paraphrased/semantic queries (retaliation/privacy, supplier side business, duplicate ticket, specialist escalation), unsupported relocation & parental leave queries returning `[]`, invalid/empty query handling.
- `tests/test_validation.py` (10 passed): all deterministic category rules (`new_request`, `existing_case_follow_up`, `policy_guidance`, `other_or_unclear`, placeholder rejection).
- `tests/test_workflow.py` (13 passed): all 4 core assessment scenarios plus complete/partial/missing variants, insufficient evidence handling, malformed LLM output, and malformed MCP output.

In addition, **25 live end-to-end employee queries** were executed inside the Docker `app` container against `triage-ollama` (`qwen2.5:7b`) and the real MCP STDIO server (`25/25` completed with zero crashes or retrieval errors, covering direct & paraphrased policy guidance, complete/incomplete new requests, vague concern rejection, existing-case follow-ups, unclear inquiries, out-of-scope topics returning `[]`, and immediate prompt-injection blocking).

---

## 22. Technical Decisions

- **Pure-Python TF-IDF + Keyword Hybrid Retrieval:** Chose a dependency-free pure-Python unigram/bigram TF-IDF + keyword overlap scorer (`mcp_server/policy_search.py`) instead of `scikit-learn` or a vector database. During local testing on Windows, `scikit-learn`'s compiled `murmurhash` extension was blocked by the host Application Control policy; pure-Python TF-IDF avoids native DLL issues, starts in milliseconds, and keeps retrieval transparent and deterministic.
- **MCP SDK `MCPServer` (`mcp==2.3.0`):** Updated server setup from legacy `FastMCP` to `mcp.server.mcpserver.MCPServer` per the official MCP 2.x Python SDK API.
- **Sync-safe Async MCP Client:** `MCPPolicyClient` implements `async def search_policy` for async callers and `search_policy_sync` (delegating to a dedicated worker thread when an event loop is already active) so LangGraph `.invoke()` works reliably in both CLI and `pytest-asyncio` contexts.
- **Deterministic Business Validation:** Mandatory field rules live strictly in Python (`agent/validator.py`), preventing LLM hallucinations from bypassing missing-information checks.

---

## 23. Assumptions and Limitations

- **Synthetic Policies Only:** The four Markdown files in `policies/` are fictional and intentionally cover only conflict of interest, case follow-up, general workplace escalation, and concern reporting.
- **Single-Turn Triage:** The prototype focuses on single-turn request triage (with interactive multi-request CLI support) rather than multi-turn conversational slot-filling memory.
- **No Live Case Lookup:** The agent cannot query internal HR/compliance databases and always marks `advisory: true`.
- **LLM Quality Dependency:** In live mode, classification and extraction accuracy depend on the chosen Ollama or OpenAI model supporting structured JSON outputs reliably.

---

## 24. AI-Assisted Development Declaration

AI coding assistance (Antigravity / Gemini) was used during development to scaffold the modular repository structure, draft the synthetic Markdown policy documents, implement the LangGraph nodes, MCP STDIO server/client integration, `pytest` suite, and `README.md` documentation.

All generated code, schemas, MCP tool payloads, error-handling paths, and documentation were reviewed and validated locally by:
- Inspecting all implemented modules (`agent/`, `mcp_server/`, `policies/`, `main.py`, `tests/`).
- Resolving real runtime findings discovered during execution (updating `FastMCP` to `MCPServer` for `mcp==2.3.0`, replacing `scikit-learn` with pure-Python TF-IDF due to Windows Application Control DLL blocking, and refining synthetic policy phrasing to avoid false keyword hits on out-of-scope queries).
- Running the full automated suite (`pytest -v`) locally and inside Docker (`61 passed`).
