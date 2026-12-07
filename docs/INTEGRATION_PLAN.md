# Aegis Integration Plan — Symbolic Substrate + 4 Neurosymbolic Detectors

**Status:** Step 1 deliverable (written plan, pre-coding). Produced from a direct inspection of the
codebase (11-agent recon over `aegis/`, `tests/`, `test-cases/`, `config/`, `scripts/`) plus recon of the
four upstream method repos. Every Aegis claim below is anchored to `file:line`.

Scope: stand up **Joern / CodeQL / Semgrep** as Aegis backends and add four detectors —
**LLMxCPG, GPTScan, IRIS, Vul-RAG** — each conforming to Aegis's existing detector interface, model-lane, and
consensus module; wire consensus; build an eval harness.

---

## Implementation progress

**Decisions locked in:** substrate = Semgrep-first (then Joern → CodeQL); scope = all P0 infra
then all four detectors; fix the pre-existing bugs now; first target = PHP.

**Done + verified (13 new tests, all green; full suite 91 passed / 11 pre-existing torch-only failures):**
- ✅ **P0-5** bug fixes — repaired `_call_provider` on `BaseRunner` (JUDGE/EXPLAIN were crashing);
  threaded per-model `weights` into every `merge()` call site (+ `ModelRegistry.get_weights`);
  reconciled default CWE to `CWE-000`.
- ✅ **P0-1** project-level (whole-repo) execution path in `ScanService` (standard + cascade parity),
  gated by `settings.granularity == "project"`; new `engine.run_model_project_sync` + `ToolProvider.analyze_project`.
- ✅ **P0-2** `aegis/utils/workspace.py` — materialize source to a temp tree (traversal-safe) + `to_relative`.
- ✅ **P0-3** `aegis/tools/llm_lane.py` — `call_llm(model_id, …)` routes detector LLM calls through Aegis
  lanes (constraint a), nested-event-loop safe.
- ✅ **P0-4** `aegis/detectors/flags.py` — per-detector config flags (default OFF); `ModelStatus` now
  enforced at selection (routes) and execution (ScanService).
- ✅ **P0-6** `aegis/utils/timeouts.py` — wall-clock timeout guard on the project path.
- ✅ **P0-7** `SemgrepTool` (project-level; also the raw-Semgrep baseline) + `detectors/bootstrap.py`
  (flag-gated registration) + config/requirements declarations. Fires on PHP SQLi positive, silent on
  a prepared-statement guarded negative.

- ✅ **GPTScan detector** ([aegis/detectors/gptscan/](../aegis/detectors/gptscan/)) — scenario/property LLM
  gate (via `call_llm`, constraint a) **∩** Semgrep static confirmation. Four PHP rule packs
  (SQLi/command-injection/deserialization/insecure-auth-comparison), each with a validated taint/pattern
  Semgrep confirmation. Flag `AEGIS_ENABLE_GPTSCAN`. Verified end-to-end through the pipeline (fires on PHP
  SQLi, silent on prepared-statement/constant guarded negatives; LLM "NO" and static-miss each independently
  suppress). 4 offline tests (LLM stubbed).

- ✅ **Vul-RAG detector** ([aegis/detectors/vulrag/](../aegis/detectors/vulrag/) + [aegis/retrieval/](../aegis/retrieval/))
  — dependency-free BM25 ([bm25.py](../aegis/retrieval/bm25.py), no rank_bm25/spaCy needed), a
  `VulRagService` KB loader + a bundled PHP sample KB, and a standalone lane that retrieves CVE knowledge and
  runs a per-item YES/NO LLM judgement (via `call_llm`). Flag `AEGIS_ENABLE_VULRAG`. 5 offline tests
  (BM25 ranking, KB topic discrimination, positive fires, guarded negative silent, requires-LLM). The
  `VulRagService` also backs the shared-augmentation path (wiring into the chunk hot-path is the remaining
  Vul-RAG sub-task).

**Environment note:** Joern, CodeQL, `rank_bm25`, and `spaCy` are **not installed** in the dev box. Semgrep is.
So LLMxCPG (Joern) and IRIS (CodeQL) will be built with mock/recorded-output unit tests (not runnable e2e here).

- ✅ **Step 4 — consensus wiring**: cascade cost-default preset ([cascade_presets.py](../aegis/consensus/cascade_presets.py),
  symbolic pass-1 filter → LLM pass-2 escalation), context-grounded lane weighting (Vul-RAG 2.0 / LLMxCPG 2.0 /
  IRIS 2.0 / GPTScan 1.5 / Semgrep 1.0 via bootstrap + `get_weights`), and the **judge citation + guard/bypass
  gate** ([JudgeGateParser](../aegis/models/parsers/judge_gate.py), auto-routed for the JUDGE role). union/majority
  remain as baselines.
- ✅ **Vul-RAG shared augmentation** ([augment.py](../aegis/retrieval/augment.py)) — retrieved knowledge injected
  into every lane's prompt via the chunk path (strategy-agnostic), gated by `AEGIS_ENABLE_VULRAG_AUGMENT`.
- ✅ **LLMxCPG** ([aegis/detectors/llmxcpg/](../aegis/detectors/llmxcpg/)) — LLM CPGQL query-gen → Joern slice →
  LLM VULNERABLE/BENIGN classification. Joern wrapped by an availability-gated client; orchestration mock-tested
  (Joern absent here). Flag `AEGIS_ENABLE_LLMXCPG`.
- ✅ **IRIS** ([aegis/detectors/iris/](../aegis/detectors/iris/)) — LLM-mined taint specs → static taint tracking
  → LLM FP filter. **Pluggable substrate**: CodeQL (mock-tested; PHP unsupported by CodeQL) *and* a Semgrep taint
  fallback for PHP that runs for real (verified end-to-end). SARIF→path parsing unit-tested. Flag `AEGIS_ENABLE_IRIS`.
- ✅ **Step 5 — eval harness** ([aegis/eval/](../aegis/eval/) + [scripts/run_eval.py](../scripts/run_eval.py)) —
  precision/recall/F1, FDR, pairwise accuracy, and cost/latency per KLOC; ground-truth matcher reuses the consensus
  line-overlap + CWE-family primitives; **code-metrics and raw-Semgrep baselines**; per-detector and per-strategy
  (ensemble) ablation; JSONL + PrimeVul/PairVul/CWE-Bench-Java loaders. CLI verified on a sample benchmark.

**All five steps complete.** All four detectors + three symbolic backends are registered ([bootstrap.py](../aegis/detectors/bootstrap.py)),
flag-gated (default off), emit file:line-cited findings, reuse the model-lane/consensus abstractions (no bespoke
clients), and ship positive-fires / guarded-negative-silent tests.

**Symbolic backends are real (not stubs):** [JoernClient](../aegis/detectors/llmxcpg/joern_client.py) generates a
CPGQL `--script`, runs Joern, and harvests file/line from the flow JSON; [CodeQLClient](../aegis/detectors/iris/codeql_client.py)
runs `database create` + `analyze` (security suite) and parses SARIF codeFlows with CWE-from-rule-tags. Both are
availability-gated (install the binary → the detector runs). The binary-free seams — script/command construction and
output/SARIF parsing — are unit-tested; **final CPGQL/query semantics still need validation on a real Joern/CodeQL
install** (not present in this dev box). Everything Semgrep-backed (Semgrep, GPTScan, IRIS-PHP) runs for real; all
LLM calls are stubbed in tests. **Test status: 139 passed / 11 pre-existing torch-only device failures.**

**Gap-closing pass (done + tested, 144 passed / 11 pre-existing torch failures):**
- ✅ GPTScan **C** rule packs added (command-injection CWE-78 + unbounded buffer-copy CWE-120), taint-validated.
- ✅ Cascade cost-default is now **wired**: `build_cost_default_cascade_from_registry` auto-partitions
  symbolic (pass 1) vs LLM (pass 2) detectors, and `create_scan` auto-builds it when cascade is selected with no
  explicit pass models.
- ✅ Detectors now **register at startup** (`register_builtin_detectors` called in DB init) — selectable in a
  running app (flag-gated, default off).
- ✅ Vul-RAG **offline KB-build pipeline** ([kb_build.py](../aegis/detectors/vulrag/kb_build.py)) — distills CVE
  pairs into KB items via an Aegis LLM lane; output loads back into the retrieval service (tested).
- ✅ Latent **`register_model` round-trip bug** fixed (accepts enum or string roles/model_type).

**Framework positioning (scope decision):** Aegis ships the *capability*, not benchmark results — running the eval
on PrimeVul/PairVul/CWE-Bench-Java is the user's job, so "no benchmark numbers" is out of scope, not a gap. The
harness/loaders/metrics exist and import without the HF `datasets` lib (lazy import).

**Dependency hygiene (framework-clean):** core `requirements.txt` stays minimal; all detector extras moved to
optional [requirements-detectors.txt](../requirements/requirements-detectors.txt). Vul-RAG's BM25 is pure-Python
(the dead `rank_bm25`/`spaCy` deps were removed). Every detector gates itself off when its tool (Semgrep/Joern/CodeQL)
or LLM lane is absent — `create_app()`, all 8 tools, and all 5 detector specs import/register with **no optional deps
installed**. Detectors auto-register at DB init (flag-gated, default off).

**Self-provisioning the symbolic engines (no manual install):** [aegis/provisioning/](../aegis/provisioning/)
fetches Semgrep/Joern/CodeQL itself into a local tools cache and the detector clients auto-discover them via
`resolve_binary` (cache → `AEGIS_*_PATH` → `PATH`). Drive it three ways:
- CLI: `python -m aegis.provisioning install --all` / `status`
- HTTP (one-click UI): `POST /api/tools/install` (background job) / `GET /api/tools/status`
- programmatic: `aegis.provisioning.install(...)`

Semgrep installs via pip; Joern/CodeQL download from their GitHub release archives (stdlib urllib+zipfile, no extra
deps); idempotent, availability-gated, with prerequisite checks (Joern needs a JVM, reported not auto-installed).

**Genuinely deployment-side (need the tool/data at run time):** live Joern/CodeQL query-semantics validation (real
implementations; the provisioner installs the binaries, but final CPGQL/query semantics should be checked on a real
run); the real released Vul-RAG KB (build pipeline exists to construct it). Optional polish only: vendoring upstream
prompt/query files; web-UI catalog cards.

---

## 0. TL;DR — the architectural decision

**Every new detector and every symbolic engine integrates as a `ToolPlugin` surfaced through
`ModelType.TOOL_ML`.** This is the one seam that needs *zero* edits to the provider factory, runners, or
consensus engine:

- `create_provider` already routes `TOOL_ML → ToolProvider(tool_id, tool_config)` — `aegis/models/provider_factory.py:227-233`.
- `ModelRuntime` auto-selects the `tool_result` passthrough parser for `TOOL_ML` when `parser_id` is unset — `aegis/models/runtime_manager.py:42-46`.
- A `ToolPlugin` returns a `ParserResult(findings=[FindingCandidate...])` **directly** (no text parsing), and
  `FindingCandidate` carries `file_path/line_start/line_end` — so **file:line citation (constraint b) is native**.
- Once a detector is a registered `ModelRecord`, `ScanService` produces its `ModelResponse` automatically and it
  participates in **all** consensus strategies with **no consensus changes** — `aegis/consensus/engine.py:24-59`.

**Constraint (a) — "no bespoke model clients":** a detector's *internal* LLM calls (query-gen, spec-mining,
Q&A, FP-filter, RAG judgement) are routed through the existing model lanes via a new small helper
(`resolve model_id from tool_config → ModelExecutionEngine/runtime`). We **discard** every upstream client
(`llmxcpg queries/Components/model.py`, `iris src/models/*`, `vulrag utils/llm_client.py`, `GPTScan` GPT client).

Two structural gaps make this non-trivial and must be built **first** (see §3): the pipeline is **per-chunk
in-memory** with **no on-disk source tree** and **no whole-repo execution path** — but Joern/CodeQL/IRIS/LLMxCPG
all need a whole project on disk.

---

## 1. Inspection report (the four required areas)

### 1.1 Detector interface — input granularity + finding shape

There is **no single universal detector base class**. Four parallel ABCs exist, and the runner↔provider
boundary is **duck-typed**, not enforced:

| Abstraction | File | Contract |
|---|---|---|
| `CloudProviderBase` | `aegis/providers/base.py:17-224` | cloud LLMs only; `async generate(prompt, system_prompt, …) -> str` |
| **`ToolPlugin`** | `aegis/tools/base.py:9-54` | `analyze_snippet(code, context, config) -> ParserResult` (abstract); `analyze_project(source_files, config) -> ParserResult` (default = per-file loop, **never called by the pipeline**) |
| `BaseParser` | `aegis/models/parsers/base.py:9-52` | `parse(raw_output, context) -> ParserResult` |
| `BaseRunner` | `aegis/models/runners/base.py:9-88` | `async run(prompt, context) -> ParserResult`; role→runner in `runtime_manager.py:104-116` |

The real provider contract (duck-typed, `aegis/models/runners/deep_scan.py:175-192`):
a provider is anything exposing **`async analyze(prompt, context)`** *or* **sync `generate(prompt, system_prompt=None)`**.

**Input granularity = per-chunk of a single file** (NOT whole-project / per-function / per-CWE).
`ScanService` chunks each file with `chunk_file_lines(content, chunk_size=800)` into
`{code, file_path, line_start, line_end, snippet}` and calls `engine.run_model_batch_sync` per batch —
`aegis/services/scan_service.py:262-294`, context built at `aegis/models/engine.py:176-182`.
`ToolPlugin.analyze_project` exists but is **never invoked** (`aegis/tools/base.py:28`).

**Finding shape — two levels:**
- Parser level: **`FindingCandidate`** (pydantic, `aegis/models/schema.py:112-128`):
  `file_path:str, line_start:int, line_end:Optional[int], snippet:str, title?, category:str(req), cwe?:str,
  severity:str(req), description:str, recommendation?, confidence:float=1.0, metadata:dict`. Wrapped in
  `ParserResult(findings, triage_signal?, parse_errors, raw_output?)` (`schema.py:140-145`).
- Canonical level: **`Finding`** dataclass (`aegis/data_models.py:8-61`):
  `name, severity(Literal low|medium|high|critical), cwe(str), file, start_line, end_line, message,
  confidence(0..1), fingerprint(sha1), contributing_models:List[str]`.
- Conversion funnel: `_candidate_to_finding` (`aegis/models/engine.py:20-38`):
  `fingerprint = sha1(file_path|line_start|line_end|category|description)`; cwe fallback `'CWE-000'`; `name = title or category`.
  ⚠️ Inconsistent default CWE: `engine.py:31` uses `'CWE-000'`, `data_models.py:53` (`from_dict`) uses `'CWE-20'`.

**Registration:** two-tier. (1) Provider *type* via `create_provider` dispatch on `ModelType`
(`provider_factory.py:141-309`) — `TOOL_ML` branch needs **no edit** for new plugins. (2) Tool *instance* via
`DEFAULT_TOOL_REGISTRY` with dotted-path dynamic import (`aegis/tools/registry.py:21-60`). Discovery/roles are
DB-backed through `ModelRegistry` (`aegis/models/registry.py`), `ModelRole ∈ {TRIAGE, DEEP_SCAN, JUDGE, EXPLAIN, CUSTOM}`
(`schema.py:21-39`). Precedents to copy: `ML_KAGGLE_RF_CFUNCTIONS` catalog entry (`aegis/models/catalog.py:557`) and
`ClaudeCodeSecurityProvider` for subprocess shell-outs (`aegis/providers/claude_code_security.py:92-406`).

### 1.2 Consensus module

`ConsensusEngine.merge(model_responses, strategy, weights=None, judge_model=None)` — `aegis/consensus/engine.py:24-59`.
Input `List[ModelResponse]` (each `.model_id, .findings:List[Finding], .error`); dispatches per strategy; returns `List[Finding]`.

- **union** (`61-68`): cluster, emit every cluster.
- **majority_vote** (`70-92`): keep cluster iff ≥2 distinct `model_id`s.
- **weighted_vote** (`94-114`): keep iff `cluster_weight > total_weight/2`; `weights.get(model_id, 1.0)`.
- **judge** (`116-197`): group findings by file, `PromptBuilder.build_judge_prompt`, call judge model (legacy `.predict()` or registry runtime path). Emits judge's findings; on error falls back to dedup.
- **cascade**: inside `merge` it's a no-op alias to union (`54-57`); the **real** cascade lives in `ScanService.run_cascade_background` (`aegis/services/scan_service.py:454-673`).

**Clustering** (`_cluster_findings`, `engine.py:234-286`): coarse bucket by `sha1(file + normalize_cwe(cwe))`
(`_normalize_finding_key`, `199-232`), then union-find on **line-range overlap within ±5 lines**
(`_line_ranges_overlap`, `288-299`; `_LINE_OVERLAP_SLACK = 5` at `engine.py:11` — *confirmed 5, earlier maps saying 11 were wrong*).
Merge tracks `contributing_models` (`_merge_cluster`, `306-358`).
⇒ **A detector that omits/garbles CWE will not co-cluster** with other detectors under majority/weighted/judge.

**Weights** live in `config/models.yaml` per-model `config.weight` and DB column `models.weight`
(`aegis/database/schema.sql:30`, loaded `repositories.py:138-144`), keyed by `model_id`.
❗ **GAP:** the standard and cascade paths call `merge(...)` **without `weights=`** (`scan_service.py:383`, `531`, `618`),
so `weighted_vote` currently treats every model as weight 1.0.

**Cascade config** (`CascadeConfig`, `aegis/consensus/cascade.py:27-83`): `pass1_models, pass2_models,
pass1_strategy, pass2_strategy, pass{1,2}_judge_model_id, min_severity, min_confidence, flag_any_finding,
inject_pass1_context`. Escalation gate = `identify_flagged_files` (`cascade.py:206-237`). Pass strategies are
`union|majority_vote|weighted_vote|judge` only (no nested cascade).

### 1.3 Model-lane abstraction

Unified path: `registry.get_model(model_id) → ModelRecord` → `DEFAULT_RUNTIME_MANAGER.get_runtime(model)` →
`ModelRuntime(create_provider + get_parser + runner)` → `runtime.run(prompt, context, role) → runner.run() →
provider.analyze()/generate() → parser.parse() → ParserResult → _candidate_to_finding → Finding`.
High-level shortcut: `ModelExecutionEngine.run_model_to_findings(model, code, file_path, role)` (`aegis/models/engine.py:202`).

Lanes: OpenAI/Anthropic/Google (`aegis/providers/*_provider.py`, via `CloudProviderAdapter.generate`,
`provider_factory.py:71-138`), Ollama & OpenAI-compatible (`provider_factory.py:20-68`), HF local
(`aegis/providers/hf_local.py` — exposes `analyze()` **not** `generate()`), sklearn/tool
(`ToolProvider.analyze() -> ParserResult`), agentic subprocess (`ClaudeCodeSecurityProvider.generate`).
**There is no single call method across lanes** — runners branch `hasattr(provider,'analyze')` else `generate`.

**Getting a handle from detector code:**
`model = ModelRegistryV2().get_model(model_id); rt = DEFAULT_RUNTIME_MANAGER.get_runtime(model)` then
`rt.provider` (raw) or `rt.run(...)` (parsed). Lifecycle: keep-alive 600 s, prune thread every 60 s
(`runtime_manager.py:330-383`); circuit breaker is at the **connector** level (`aegis/connectors/base.py:95-174`);
API keys resolved from `settings → provider_config → env` (CredentialManager exists but is **not** consulted by `create_provider`).

### 1.4 Config / persistence / eval layout

- **Config:** `aegis/config.py` (env-var + literal fallback convention) and `config/models.yaml` →
  one-time seeded into SQLite by `ConfigLoader.bootstrap_from_yaml` (`aegis/config_loader.py:144-214`). **DB is the
  live source of truth; YAML is not re-read.** `config/models-hf-classifiers.yaml` has an `is_enabled` key but
  **no loader reads it** (dead/reference).
- **No per-detector feature-flag system.** Enable levers: DB `models.status` (`ModelStatus REGISTERED|DISABLED`,
  filtered `registry.py:285`) and per-scan `model_ids` list. ❗ Explicit `model_ids` selection **bypasses status**
  (`routes.py:290-294` calls `get_model` without a status filter).
- **DB schema** (`aegis/database/schema.sql`): `providers, models, scans, scan_files, findings, model_executions`
  (+ `api_credentials/api_usage`). `findings` already has every citation field
  (`file, start_line, end_line, cwe, severity, confidence, fingerprint, model_id, is_consensus, contributing_models`,
  `schema.sql:71-88`) — **no schema change needed** for standard findings.
- **Registration templates:** `POST /api/models/{hf,ml,agentic}/register_preset` (`aegis/api/routes_models.py:1010,1256,1386`).
  The **ML preset route (`:1256`) is the closest template** for symbolic/tool detectors (`model_type=TOOL_ML`, `parser_id='tool_result'`).
- **Dependencies:** `requirements/requirements.txt` (+ `-gpu`), `pyproject.toml`. **External binaries have no
  declared home** — Ollama (env URL) and Claude Code CLI (`settings.claude_cli_path`) are the only external-tool precedents.
- **Eval:** essentially **greenfield**. Tests = pytest in `tests/` (no `conftest.py`/`pytest.ini`; no test runs a real
  detector on code). Positive fixtures exist (`test-cases/*.py`, and `test-cases/vulnerable-code-examples/SAST/{php,cpp,java,python,js,ts,…}`),
  but **no guarded-negative fixtures** and **no machine-readable ground truth**. The HTTP runners
  (`test-cases/test_runner.py`, `scripts/scan_campaign.py`) only count findings — **no precision/recall/F1/FDR**, no
  ground-truth matching. **No PrimeVul/CWE-Bench-Java/PairVul eval loader and no Semgrep/Joern/CodeQL baseline exist**
  (grep-confirmed zero hits). `scripts/extract_cwe_mapping.py` loads BigVul/PrimeVul only to build a CWE label index.

---

## 2. Language-fit matrix (Step 2)

| Engine | Languages | Use for |
|---|---|---|
| **Semgrep** | PHP, C/C++, Java, Python, JS/TS, Go, … (broad) | fast syntactic + light-dataflow confirmation; **PHP** confirmation; raw baseline |
| **Joern** (CPG) | C/C++, Java, JS, Python, **PHP** (php2cpg), … | interprocedural taint / CPGQL slices; **PHP** taint; LLMxCPG substrate |
| **CodeQL** | Java, C/C++, C#, Go, JS/TS, Python, Ruby, Swift — **NO PHP** | IRIS taint for Java/C/JS/Python |

**Rule:** CodeQL never touches PHP. IRIS runs on CodeQL for Java/C/JS/Python and is **adapted onto Joern/Semgrep for PHP**.
GPTScan's static confirmation uses Semgrep (+ Joern where interprocedural). LLMxCPG uses Joern.

---

## 3. Prerequisite work (P0 — must land before/with the detectors)

These are shared infrastructure and pre-existing bug fixes. Nothing downstream works correctly without them.

### P0-1 — Project-level (whole-repo) execution path  *(biggest structural gap)*
The scan loop only chunks files and never calls `analyze_project` (`scan_service.py:245-294`; `tools/base.py:28`).
Add a **project-level dispatch**: a `ToolPlugin` capability marker (e.g. class attr `project_level = True`, or
`ModelRecord.settings["granularity"] = "project"`) makes `ScanService` call `plugin.analyze_project(source_files, config)`
**once per scan** instead of the per-chunk loop.
- Apply to **both** `run_background` and cascade `_run_pass` (`scan_service.py:195` and `:717+`) — else cascade silently skips project tools.
- Emit progress sensibly (current accounting is `models × files`, `scan_service.py:127`); a one-shot project scan needs its own progress event shape (`aegis/events.py`).

### P0-2 — Materialize source to disk
Uploaded zip is deleted right after in-memory extraction (`routes.py:363-364`); source lives only in memory / DB blobs.
Add `materialize_source_tree(source_files) -> tempdir` (owned by `ScanService`, `tempfile.mkdtemp`, write each `path→content`,
guaranteed cleanup). Pass the root dir to project-level tools via `config`/`context`. Map tool-reported **absolute** paths
back to Aegis **relative** `Finding.file`.

### P0-3 — "LLM-from-tool" reuse contract  *(satisfies constraint a)*
`ToolPlugin.__init__` only gets a `config` dict and has no model handle. Add a helper
(`aegis/tools/llm_lane.py`): given a `model_id` from `tool_config`, resolve via `ModelRegistry` and call through
`ModelExecutionEngine`/`DEFAULT_RUNTIME_MANAGER`.
- ⚠️ **Nested event loop hazard:** `run_model_batch_sync` already wraps `runtime.run_batch` in `asyncio.run` inside a
  `ThreadPoolExecutor` worker (`engine.py:159-187`). A tool calling `asyncio.run` again raises
  "event loop already running". The helper must own loop handling (dedicated loop / `asyncio.run_coroutine_threadsafe`,
  or call the provider's **sync** `generate()` where available).

### P0-4 — Real config flag  *(constraint c)*
Add per-detector gating following the `config.py` env convention (e.g. `AEGIS_ENABLE_LLMXCPG`, default **off**) **and**
enforce `ModelStatus` at explicit selection (`routes.py:290-294`) so a disabled detector cannot be forced on via `model_ids`.

### P0-5 — Fix pre-existing latent bugs (blockers for Step 4)
- **`JudgeRunner`/`ExplainRunner` call `self._call_provider(...)` which is undefined anywhere**
  (`runners/judge.py:85`, `runners/explain.py:108`; `grep 'def _call_provider'` → 0). **JUDGE and EXPLAIN roles raise
  `AttributeError` at runtime**; the judge-via-runtime consensus path is dead and silently falls back to dedup
  (`consensus/engine.py:193-195`). **Must fix before** the Step-4 judge adjudicator and before any detector uses JUDGE/EXPLAIN
  (IRIS FP-filter, GPTScan confirmation). Until fixed, route detector LLM steps through **DEEP_SCAN/CUSTOM**.
- **`weighted_vote` weights never threaded into `merge`** (`scan_service.py:383,531,618`). Fix by passing a
  `{model_id: weight}` dict at every call site — required for "weight context-grounded lanes higher".
- Minor: reconcile default CWE (`'CWE-000'` vs `'CWE-20'`).

### P0-6 — Slow-detector timeout / isolation
The scan path has **no per-model timeout** (`engine.py:159-187` uses `asyncio.run` with no `wait_for`) and the worker is a
**single daemon thread** (`scan_worker.py:40`) — a hung Joern/CodeQL build blocks *all* scans. Wrap symbolic tools in
subprocess + timeout (mirror `ClaudeCodeSecurityProvider` timeout, `provider_factory.py:243`) and/or add a per-model
timeout to the batch path.

### P0-7 — Symbolic substrate wrappers (Step 2 proper)
Three `ToolPlugin`s (each `project_level`, subprocess + timeout, absolute→relative path mapping, emit `FindingCandidate`):
`SemgrepTool` (`tool_id='semgrep'`), `JoernTool` (`tool_id='joern'`, CPG server lifecycle — reuse LLMxCPG
`queries/Components/joern_manager.py` + `Dockerfile`/`compose`), `CodeQLTool` (`tool_id='codeql'`, DB build + query run —
reuse IRIS `src/modules/codeql_query_runner.py` pattern). Register in `tools/registry.py:register_builtin_tools`;
add catalog presets (new `CatalogCategory.SYMBOLIC`) + a `register_preset` route mirroring the ML route.
Declare binaries in `requirements/REQUIREMENTS.md` (new "External Tools" section) and paths via `config.py` env vars.
`SemgrepTool` doubles as the **raw-Semgrep baseline** for Step 5.

---

## 4. The four detectors (Step 3 — one at a time)

Each detector: a `ToolPlugin` (mostly `project_level`), internal LLM via the P0-3 helper, emits file:line
`FindingCandidate`s, registered behind a config flag, shipped with a positive + guarded-negative test.

### 4.1 LLMxCPG  (`qcri/llmxcpg`, arXiv 2507.16585) — C first, then C++/Java
Pipeline: LLM generates CPGQL query → **Joern** extracts minimal slice → second LLM classifies VULNERABLE/BENIGN.
- **Aegis mapping:** query-gen LLM lane (CUSTOM/`provider.generate` with `prompts/query_system_prompt.txt`) →
  `JoernTool` runs CPGQL (`reachableByFlows`) and builds the slice (reuse `queries/generate_and_run_queries.py`,
  `construct_slice.py`, `Components/joern_manager.py`, `Components/slice.py`) → classify LLM lane (DEEP_SCAN with
  `prompts/detect_system_prompt.txt`).
- **file:line** comes from the **slice** stage (`construct_slice.py` `path_line_numbers` from CPG `node.line_number`),
  **not** the classifier (which emits only a token). New parser maps VULNERABLE + next-token probability ≥ threshold → `FindingCandidate`.
- **Discard** `queries/Components/model.py` (bespoke client) → route through Aegis provider (OpenAI-compatible → vLLM, or any lane).
- **Reimplement:** CWE assignment (upstream uses dataset gold labels) — derive from triggering sink/query category; extend beyond C (`c_parser.py` is C-specific).

### 4.2 GPTScan  (`GPTScan/GPTScan`, arXiv 2308.03314) — reimplement for PHP/C
Upstream is **Solidity-only**; reuse the **method + declarative rule DSL**, not the code.
Pipeline: keyword pre-filter → GPT scenario match (multiple-choice) → GPT property confirm (yes/no) → GPT key-variable
extraction (JSON) → **static confirmation** → emit.
- **Reuse:** the YAML rule schema (`src/rules/*.yml`: `{name, property[], function_contain_any/not_contain_any,
  static{prompt, output_keys, rule{name,args}}, output}`) and the 3 prompt archetypes (`src/query_template.py`); the
  static-primitive vocabulary (`has_check`, `has_eq_check`, `call_arg_check`, `check_require`, `order_first_b`,
  `find_data_dependency`, …) as the confirmation contract.
- **Reimplement** each primitive over **Semgrep** (pattern + `metavariable-comparison`) and **Joern** (CPG taint), and
  author **new rule packs** for SQLi (CWE-89), command-injection (CWE-78), insecure-deserialization (CWE-502),
  auth-bypass (CWE-287/306) for **PHP/C**.
- **Aegis mapping:** LLM scenario/property/extraction on a CUSTOM multi-step runner; confirmation as a
  `GPTScanConfirmTool` (Semgrep/Joern). Natural cascade: LLM filter (pass1) → static confirm (pass2). file:line = the
  Semgrep match / Joern sink node line. Only GPT-yes **and** static-confirmed candidates are emitted (the ~⅔ FP reduction).

### 4.3 IRIS  (`iris-sast/iris`, arXiv 2405.17238) — CodeQL for Java/C/JS/Python; Joern/Semgrep for PHP
Pipeline: build CodeQL DB → CodeQL enumerates candidate APIs/params → **LLM mines** CWE-specific source/sink/taint-prop
specs → synthesize CodeQL predicates → static taint tracking (SARIF codeFlows) → **LLM post-hoc FP filter** → emit.
- **Reuse (Java, directly):** `src/prompts.py` (spec-mining + FP-filter prompts), `src/queries.py` (CWE→query catalog +
  few-shots), `src/cwe-queries/*` (ready `.ql/.qll` packs for CWE-022/078/079/089/094/295/352/502/611/807/918),
  `src/codeql_queries.py` (spec→predicate templates), `src/modules/codeql_query_runner.py` (subprocess pattern),
  `src/modules/contextual_analysis_pipeline.py` (`iter_code_flows_for_query` = SARIF→file:line source/sink).
  Cached `llm_labelled_*.json` → deterministic test fixtures.
- **Aegis mapping:** `IrisTool` (`project_level`, drives `CodeQLTool`). Spec-mining on DEEP_SCAN/CUSTOM; FP-filter on
  JUDGE (**after P0-5 fix**). Emit source & sink file:line (`file_path`=sink uri, source in `metadata` or a second linked candidate), CWE from `queries.py`.
- **Reimplement:** drop `src/models/*` (bespoke clients); **PHP** path re-templates predicates onto Joern/Semgrep (CodeQL has no PHP);
  trim the CWE-Bench-Java evaluation coupling; add the whole-repo build step (needs CodeQL binary + JDK/Maven/Gradle for Java).

### 4.4 Vul-RAG  (`KnowledgeRAG4LLMVulD`, arXiv 2406.11147) — shared augmentation + optional standalone lane
Offline: LLM distills each CVE pair → structured KB item (functional-semantics / cause+trigger / fix). Online: extract
functional-semantics query → **BM25** retrieve top-k → per-item LLM YES/NO judgement.
- **Reuse:** `src/extract_knowledge.py` (KB prompts + JSON schema), `utils/bm25_retriever.py`
  (self-contained spaCy + `rank_bm25`, **no vector DB / no Elasticsearch**), `src/vulnerability_detect.py`
  (online flow), and the **10 released `linux_kernel_CWE-*_knowledge.json`** files (ship under `data/`).
  New deps: `rank-bm25`, `spacy`, `en_core_web_sm`.
- **(i) Shared retrieval augmentation (all strategies):** new `aegis/retrieval/vulrag_service.py`; instantiate once
  per scan; inject retrieved knowledge into the **single choke point** — chunk construction
  (`scan_service.py:262-270` and cascade `:810-818`) → store `chunk['retrieved_knowledge']` → append in
  `runner.build_prompt` (`runners/base.py:82` / `deep_scan.py`) so **every** lane and **every** strategy gets it. Use
  `--retrieve_by_code` to skip the extra LLM call and keep augmentation nearly free.
- **(ii) Optional standalone lane:** `VulRagTool` (`aegis/tools/builtin/vulrag_tool.py`, `tool_id='vulrag'`) — retrieve →
  YES/NO judgement via Aegis lane → emit `FindingCandidate` with `line_start` from `context['line_start']` base + span
  (regex_tool offset pattern), CWE from the matched knowledge item.
- **Discard** `utils/llm_client.py`. **Reimplement:** KBs for non-C/C++ target languages (run `extract_knowledge.py` over
  language CVE datasets); an Aegis-native retrieval service (upstream is CLI-shaped).

---

## 5. Consensus wiring (Step 4)

1. **Register all four** as `TOOL_ML` `ModelRecord`s (+ the three symbolic tools). They participate in every strategy with no engine change.
2. **Cascade = cost default:** `pass1_models` = symbolic (Semgrep/Joern/CodeQL) with `flag_any_finding=True`;
   `pass2_models` = the LLM detectors (LLMxCPG/GPTScan/IRIS/Vul-RAG). Only files with a symbolic hit escalate to LLM deep-scan
   (`identify_flagged_files`, `cascade.py:206`). Feed symbolic hits into LLM prompts via `inject_pass1_context`.
3. **Weight context-grounded lanes higher** (IRIS, LLMxCPG, Vul-RAG > raw LLM): set `models.weight` **and** thread
   `weights=` into every `merge` call site (**P0-5**).
4. **Judge = final adjudicator** requiring **a file:line citation + a guard/bypass argument** before emitting:
   after **P0-5**, add a gate in `_judge_strategy`/`JudgeRunner` (`consensus/engine.py:186-192`, `runners/judge.py`) that
   (a) drops any finding lacking `start_line/end_line`, and (b) requires the judge prompt to return an explicit
   guard/bypass rationale (why the guard is missing/bypassable) — no rationale ⇒ no finding.
5. **union / majority = ablation baselines** (already implemented).
6. **Vul-RAG retrieval = shared augmentation under all strategies** (§4.4-i) — enriches the common chunk context, so it's
   strategy-agnostic by construction.

## 6. Eval harness (Step 5) — greenfield

Build an **in-process** harness (import detectors directly; not the HTTP runners) under `eval/`:
- **Dataset loaders:** PrimeVul (**pairwise**), CWE-Bench-Java, PairVul (pairwise). Normalize to
  `{code, file, ground_truth_lines, cwe, label}` (+ paired vuln/patched).
- **Ground-truth matcher (new):** match a finding to a label by **file + line-overlap + CWE-family**, **reusing**
  `engine._line_ranges_overlap` (±5) and `_normalize_cwe` (`engine.py:199-299`) — do not reinvent.
- **Metrics (new):** precision / recall / **F1**, **FDR**, and **cost + latency per KLOC**; pairwise metrics for
  PrimeVul/PairVul (correctly classifying the vuln **and** its patched twin).
- **Baselines:** a **code-metrics** baseline and a **raw-Semgrep** baseline (the `SemgrepTool` from P0-7, no LLM).
- **Ablation:** per-detector **and** per-strategy (union/majority/weighted/judge/cascade), with and without Vul-RAG augmentation.
- Reuse `scripts/recompute_consensus.py` (`ConsensusEngine().merge`) for offline strategy sweeps over cached per-detector findings.

## 7. Testing (constraint d)

- Per detector: one test asserting it **fires** on a positive fixture and stays **silent** on a **guarded negative** fixture.
- Positives already exist: `test-cases/vulnerable-code-examples/SAST/php/sql-injection.php` (CWE-89),
  `.../php/reflection-injection.php`, `.../php/untrusted-session-cookie.php` (auth-adjacent), `.../cpp/posix-buffer-overflow.cpp`,
  `.../cpp/toctou.cpp`, and `test-cases/{sql_injection,command_injection,insecure_deserialize}.py`.
- **Guarded negatives must be authored** (none exist): e.g. PDO prepared statement vs `sql-injection.php`;
  `subprocess([...], shell=False)` vs `command_injection.py`; `json.loads` vs `insecure_deserialize.py`;
  regenerated/validated session vs `untrusted-session-cookie.php`. Store under `tests/fixtures/` with a small JSON
  ground-truth sidecar.
- **Determinism:** stub the LLM (duck-typed fake `generate/analyze` returning canned JSON) and skip-if-not-installed for
  Joern/CodeQL/Semgrep binaries. Verify `pytest-asyncio` availability (unconfirmed) or prefer sync tests.
- Follow `tests/test_cascade_consensus.py` conventions; add a `tests/conftest.py` with a fake-provider fixture.

## 8. Proposed sequencing

1. **P0 infra** (§3): project-level dispatch + materialization + LLM-from-tool helper + config flag + bug fixes (P0-5) + timeout.
2. **Semgrep substrate** (`SemgrepTool`) — unlocks GPTScan confirmation, PHP, and the Step-5 baseline first (lightest binary).
3. **Vertical slice:** one detector end-to-end (recommend **GPTScan on PHP SQLi** — reuses Semgrep, has fixtures, exercises the full LLM+static+consensus+test loop).
4. **Joern** substrate → **LLMxCPG** (C). 5. **CodeQL** substrate → **IRIS** (Java) → PHP adaptation. 6. **Vul-RAG** (augmentation then standalone).
7. **Consensus wiring** (§5) once ≥2 detectors exist. 8. **Eval harness** (§6). 9. Tests land **with each** detector.

## 9. Open decisions (need your call before Step 2)

- **A. Symbolic-engine deployment:** Docker side-services (matches LLMxCPG's Joern compose; heaviest isolation) vs local
  binaries on PATH/configured paths vs Semgrep-first (pip) then add Joern/CodeQL.
- **B. Build order / scope for this pass:** P0 infra + Semgrep + one vertical-slice detector, vs all infra then all four.
- **C. Fix the pre-existing bugs (P0-5) now?** JUDGE/EXPLAIN are currently broken and `weighted_vote` is inert — both are
  prerequisites for Step 4. Recommend fixing as part of this work.
- **D. First target language/dataset** to validate end-to-end: PHP (richest fixtures, forces Joern/Semgrep path) vs C
  (PrimeVul/PairVul) vs Java (CWE-Bench-Java / IRIS ships ready CodeQL packs).
```
