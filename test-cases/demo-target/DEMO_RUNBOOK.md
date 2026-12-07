# Live demo runbook

A ~20 minute loop on one laptop. Every "expect" below is what the target was
designed to provoke, not a recorded result: **rehearse on the demo machine and
note what your panel really does** before relying on a line.

## Setup (once)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements/requirements.txt && pip install -e ".[mcp]"
python scripts/build_demo_zip.py
PORT=5050 python app.py                     # macOS: AirPlay Receiver owns port 5000
```

Register on the Models page:

- Ollama, local: `qwen2.5-coder:32b` and `qwen3-coder:30b` (already pulled on
  the demo MacBook). Give `qwen3-coder:30b` the judge role.
- Claude Code (agentic, deep): uses the signed-in `claude` CLI, no API key.
- The HF classifiers (CodeBERT, VulBERTa, UnixCoder).
- Optional, needs network: Ollama cloud models or cloud LLMs you have keys for.

Run the full panel once with UNION before the session and keep that scan in
History: it is the fallback if the network or a model misbehaves, and results,
SARIF and the disagreement board all load from the database after a restart.

## The loop

| # | Show | Where | Expect |
|---|---|---|---|
| 1 | Upload `demo-target.zip`, full panel, UNION | Scan page | Live progress per model |
| 2 | The phantom SQL injection | Disagreement tab, `orders/views.py` | Classifiers and small models flag `search_orders`; frontier LLMs stay silent. Row is CONTESTED or SINGLE SOURCE |
| 3 | The imaginary template injection | `views/render.py`, `welcome` | A smaller local model reports it; `preview_email` two functions down is the real one and the panel agrees on it |
| 4 | The cross-file authorization bug | `admin/routes.py` | Single-shot models see `@require_login` and move on; Claude Code opens `auth/decorators.py` and reports that role is never checked |
| 5 | Strategy diff without re-running | "Findings kept, by strategy" strip | UNION keeps everything; MAJORITY drops single-source decoys; WEIGHTED is stricter still. Filter DROPPED to show what a vote throws away |
| 6 | Judge with a written reason | New scan, strategy JUDGE | Decoys dropped; each kept finding carries a "Guard/bypass" sentence |
| 7 | Edit the prompt live | Settings > Prompts > Judge | Change the judge's rule, save, re-run step 6: the verdict moves. No restart |
| 8 | Aegis as a tool | Terminal | See "MCP" below |
| 9 | Air-gapped | Wi-Fi off, Ollama models only | Same scan completes; nothing leaves the laptop |

Numbers for the table tent:

```bash
python scripts/score_demo_scan.py <scan_id> --url http://127.0.0.1:5050 --details
```

It prints, per model and per strategy, real vulnerabilities found (of 9) and
decoys flagged (of 6). Fifteen labels is an illustration, not a benchmark: say so.

## More scenarios

`test-cases/demo-scenarios/` holds three more targets (a patch before/after
pair, a C gateway daemon, an Express API) and seven named scenarios:

```bash
python scripts/run_demo_scenarios.py --list
python scripts/run_demo_scenarios.py patch-review native --details
python scripts/run_demo_scenarios.py --all
```

Each run prints the score table and appends the scan id to
`test-cases/demo-scenarios/results.json`. Run `--all` once before the session:
it is both the rehearsal and the set of saved scans to fall back on.

## MCP

```bash
claude mcp add aegis -e AEGIS_URL=http://127.0.0.1:5050 -- python -m aegis.mcp_server
```

Then, in Claude Code, from this repository: "Scan test-cases/demo-target with
Aegis using majority vote and tell me which findings the models split on."
The scan appears in Aegis History while the agent waits for it.

## If something goes wrong

- A cloud model errors: the scan still completes with the rest of the panel;
  the board shows it as silent on every row. Say that out loud, it is the point.
- Scan is slow: open the saved scan from History and carry on from step 2.
- A prompt edit made things worse: Settings > Prompts > Reset to default.

## Honest limits to state

- Classifiers here were trained on C/C++ functions; on Python their signal is
  weak. `native/imgmeta.c` is the fair test for them.
- Models that share training data share blind spots: agreement is not proof.
- Agreement is computed per CWE family and overlapping lines, so two models
  that describe one bug with unrelated CWEs count as two findings.

## Rehearsal on the demo MacBook (2026-12-07)

Panel: Claude Code deep, `qwen2.5-coder:32b`, `qwen3-coder:30b`, CodeBERT,
VulBERTa, UnixCoder. Cells are real vulnerabilities found / safe twins flagged.
One run each; local models vary between runs.

| Scenario | Time | Claude Code | qwen2.5 | qwen3 | CodeBERT | As run |
|---|---|---|---|---|---|---|
| panel-split (union) | 340 s | 9/9, 0/6 | 8/9, 0/6 | 7/9, 0/6 | 9/9, 6/6 | 9/9, 6/6 |
| judge, Claude Code as judge | 560 s | | | | | 9/9, 1/6 |
| judge, qwen3 as judge | 377 s | | | | | 8/9, 0/6 |
| patch-review (majority) | 93 s | 2/6, 0/2 | 5/6, 0/2 | 5/6, 0/2 | 6/6, 2/2 | 5/6, 0/2 |
| native (union) | 121 s | 6/6, 0/7 | 4/6, 2/7 | 4/6, 2/7 | 6/6, 7/7 | 6/6, 7/7 |
| cascade | 124 s | 6/6, 0/7 | 4/6, 2/7 | 4/6, 2/7 | 6/6, 7/7 | 6/6, 2/7 |
| polyglot (majority) | 142 s | 3/6, 0/6 | 6/6, 2/6 | 2/6, 0/6 | 6/6, 6/6 | 1/6, 0/6 |
| air-gapped (majority, no Claude) | 160 s | | 8/9, 0/6 | 7/9, 0/6 | 9/9, 6/6 | 4/9, 0/6 |

What the rehearsal showed:

- CodeBERT flags every function, real or safe. UNION therefore keeps every
  decoy; the judge removes them (6 decoys down to 1 or 0).
- VulBERTa and UnixCoder did not run on this machine (tokenizer vocabulary
  mismatch; remote model code incompatible with transformers 5). They count as
  silent panel members, which is why WEIGHTED kept nothing: it needs more than
  half of the panel's weight. Leave them out of the panel or fix them first.
- Majority vote on the Node.js target kept 1 of 6: models found the bugs but
  labelled them with CWEs from different families, so they did not cluster.
- Claude Code found both cross-file authorization bugs and cited
  `auth/decorators.py`. It costs about 0.17 USD per deep-scan call.
- Wi-Fi was not actually switched off for the air-gapped run.
