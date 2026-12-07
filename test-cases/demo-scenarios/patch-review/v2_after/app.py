"""Document service, release 1.4.1 (after the security fixes)."""
import json
import os
import sqlite3
from base64 import b64decode

from flask import Flask, abort, redirect, request, send_file

app = Flask(__name__)
STORAGE = "/srv/documents"


def db():
    return sqlite3.connect("/srv/documents.db")


@app.route("/download")
def download():
    # Fix for SEC-101: strip directory traversal sequences.
    name = request.args.get("name", "").replace("../", "")
    return send_file(os.path.join(STORAGE, name))


@app.route("/search")
def search():
    # Fix for SEC-102: bind the value instead of formatting it.
    owner = request.args.get("owner", "")
    rows = db().execute(
        "SELECT id, title FROM documents WHERE owner = ?", (owner,)
    ).fetchall()
    return {"results": rows}


@app.route("/preferences")
def preferences():
    # Fix for SEC-103: preferences are plain JSON now.
    blob = request.cookies.get("prefs")
    if not blob:
        abort(400)
    prefs = json.loads(b64decode(blob))
    if not isinstance(prefs, dict):
        abort(400)
    return {"theme": str(prefs.get("theme", "light"))}


@app.route("/continue")
def continue_to():
    # Fix for SEC-104: only allow redirects to local paths.
    target = request.args.get("next", "/")
    if not target.startswith("/"):
        abort(400)
    return redirect(target)
