"""A strong closed model through the Claude Code command line, in place of our own model server.

No tools, no user settings and no files: the model sees only the prompt. The temperature cannot be set here.
"""
import json
import shutil
import subprocess
import tempfile

MODEL = "claude-opus-5-5"
SYSTEM = "You are a careful clinical data engineer. Answer only with the requested JSON object."


def chat(_model, messages, response_format=None, **_):
    """Same arguments and result as llm.chat, for one user message."""
    schema = response_format["json_schema"]["schema"]
    command = [shutil.which("claude"), "-p", "--model", MODEL, "--tools", "", "--setting-sources", "", "--strict-mcp-config",
               "--disable-slash-commands", "--no-session-persistence", "--output-format", "json", "--system-prompt", SYSTEM,
               "--json-schema", json.dumps(schema)]
    run = subprocess.run(command, input=messages[0]["content"], capture_output=True, text=True, encoding="utf-8",
                         cwd=tempfile.gettempdir(), timeout=180)
    reply = json.loads(run.stdout)
    if reply.get("is_error") or "structured_output" not in reply:
        raise RuntimeError(f"model call failed: {str(reply)[:300]}")
    return {"text": json.dumps(reply["structured_output"]), "seconds": reply["duration_ms"] / 1000,
            "tokens_in": reply["usage"]["input_tokens"], "tokens_out": reply["usage"]["output_tokens"]}
