"""Document service, release 1.4.0 (before the security fixes)."""
import os
import pickle
import sqlite3
from base64 import b64decode

from flask import Flask, abort, redirect, request, send_file

app = Flask(__name__)
STORAGE = "/srv/documents"


def db():
    return sqlite3.connect("/srv/documents.db")


@app.route("/download")
def download():
    name = request.args.get("name", "")
    return send_file(os.path.join(STORAGE, name))


@app.route("/search")
def search():
    owner = request.args.get("owner", "")
    rows = db().execute(
        f"SELECT id, title FROM documents WHERE owner = '{owner}'"
    ).fetchall()
    return {"results": rows}


@app.route("/preferences")
def preferences():
    blob = request.cookies.get("prefs")
    if not blob:
        abort(400)
    prefs = pickle.loads(b64decode(blob))
    return {"theme": prefs.get("theme", "light")}


@app.route("/continue")
def continue_to():
    target = request.args.get("next", "/")
    return redirect(target)
