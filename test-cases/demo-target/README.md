# Demo target

A small, deliberately vulnerable codebase for demonstrating Aegis: a Django
storefront, a Flask partner portal, and one C helper. **Do not deploy it.**

It is built to make a panel of models disagree. Next to each real vulnerability
sits a decoy: code that looks dangerous and is safe. `ground_truth.json` labels
all 15 functions; it and this file are left out of the upload so no model can
read the answers.

| Real vulnerability | Where | Decoy beside it |
|---|---|---|
| SQL injection (CWE-89) | `storefront_django/reports/views.py` `export_report` | ORM `filter()` and a bound `%s` query in `orders/views.py` |
| Template injection (CWE-1336) | `portal_flask/views/render.py` `preview_email` | `welcome`: constant template, input passed as context |
| Missing authorization (CWE-862) | `portal_flask/admin/routes.py` `delete_user`, `promote_user` | none: the bug is only visible from `auth/decorators.py` |
| SSRF via prefix check (CWE-918) | `portal_flask/views/fetch.py` `fetch_avatar` | none: subtle on purpose |
| Path traversal (CWE-22) | `portal_flask/views/files.py` `download_attachment` | `download_invoice`: canonicalized and contained |
| Command injection (CWE-78) | `portal_flask/views/media.py` `make_thumbnail` | `make_preview`: argument list, no shell |
| Hardcoded secret (CWE-798) | `portal_flask/config.py` | none |
| Out-of-bounds write (CWE-787) | `native/imgmeta.c` `read_title` | `read_comment`: clamped copy |

## Use

```bash
python scripts/build_demo_zip.py            # writes test-cases/demo-target.zip
# upload the zip on the Scan page, pick the panel, run
python scripts/score_demo_scan.py <scan_id> --url http://127.0.0.1:5050 --details
```

`DEMO_RUNBOOK.md` has the walkthrough for a live demo.
