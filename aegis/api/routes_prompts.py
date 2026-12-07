"""HTTP API for the editable LLM prompts (see aegis.prompt_store).

  GET    /api/prompts                 -> every editable prompt, default + current
  PUT    /api/prompts/<key>  {text}   -> override a prompt (applies to next call)
  DELETE /api/prompts/<key>           -> reset a prompt to its built-in default
  POST   /api/prompts/<key>/preview {text?} -> render with sample values
"""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from aegis.prompt_store import PROMPT_SPECS, get_prompt_store

prompts_bp = Blueprint("prompts", __name__, url_prefix="/api/prompts")


def _unknown(key: str):
    return jsonify({"error": f"unknown prompt: {key}", "known": sorted(PROMPT_SPECS)}), 404


@prompts_bp.route("", methods=["GET"])
def list_prompts():
    return jsonify({"prompts": get_prompt_store().list()})


@prompts_bp.route("/<key>", methods=["PUT"])
def update_prompt(key: str):
    if key not in PROMPT_SPECS:
        return _unknown(key)
    data = request.get_json(silent=True) or {}
    text = data.get("text")
    store = get_prompt_store()
    try:
        store.set(key, text)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"key": key, "modified": store.is_modified(key), "value": store.get(key)})


@prompts_bp.route("/<key>", methods=["DELETE"])
def reset_prompt(key: str):
    if key not in PROMPT_SPECS:
        return _unknown(key)
    store = get_prompt_store()
    store.reset(key)
    return jsonify({"key": key, "modified": False, "value": store.get(key)})


@prompts_bp.route("/<key>/preview", methods=["POST"])
def preview_prompt(key: str):
    if key not in PROMPT_SPECS:
        return _unknown(key)
    data = request.get_json(silent=True) or {}
    text = data.get("text")
    store = get_prompt_store()
    if text is not None:
        try:
            store.validate(key, text)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
    return jsonify({"key": key, "rendered": store.preview(key, text)})
