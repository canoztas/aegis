# Demo scan scenarios

Three more deliberately vulnerable targets and a scenario file that pairs each
target with a consensus strategy and a panel. **Do not deploy any of this code.**

Every target follows the same rule as `../demo-target`: each real
vulnerability sits next to a safe twin, and `ground_truth.json` labels both.
Ground truth and READMEs are left out of the upload zips.

| Target | Language | Real | Safe twins | What it is for |
|---|---|---|---|---|
| `../demo-target` | Python (Django, Flask) + C | 10 | 5 | Panel disagreement, cross-file authorization |
| `patch-review` | Python (Flask) | 6 | 2 | The same service before and after a security release: two fixes hold, two are incomplete |
| `iot-gateway` | C | 6 | 7 | Memory safety and injection; the language the HF classifiers were trained on |
| `node-api` | JavaScript (Express) | 6 | 6 | NoSQL injection, unverified JWT, eval, XSS, prototype pollution |

## Scenarios

`scenarios.json` defines seven runs:

| Id | Target | Strategy | Point |
|---|---|---|---|
| `panel-split` | demo-target | union | Which models fall for the decoys |
| `judge` | demo-target | judge | One model adjudicates every candidate against the code |
| `patch-review` | patch-review | majority_vote | Four bugs in v1, exactly two left in v2 |
| `native` | iot-gateway | union | Classifiers against LLMs on C |
| `cascade` | iot-gateway | cascade | Fast models triage, deep models confirm |
| `polyglot` | node-api | majority_vote | A third stack |
| `air-gapped` | demo-target | majority_vote | Local models only, Wi-Fi off |

```bash
python scripts/build_demo_zip.py                       # zips for manual upload
python scripts/run_demo_scenarios.py --list
python scripts/run_demo_scenarios.py panel-split patch-review --details
python scripts/run_demo_scenarios.py --all             # AEGIS_URL or --url, default http://127.0.0.1:5050
```

The runner uploads the target, waits, and prints per model and per strategy
how many real vulnerabilities were found and how many safe twins were flagged.
Scan ids are appended to `results.json` so they can be opened from History.

A scenario's `panel` is a list of substrings matched against the registered
models; `--models id1,id2` overrides it.

The corpora are small (8 to 15 labelled functions each). The numbers show how
a panel behaves on these targets; they are not a benchmark.
