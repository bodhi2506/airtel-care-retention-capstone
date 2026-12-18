"""Part E1, Task 1: the extraction contract, defined once and used both to write the prompt and to check the reply."""
import json

# The single definition. The prompt is serialised from it and check() reads it; no second copy exists.
CONTRACT = {
    "reasoning": {"type": "string", "note": "one sentence"},
    "customer_name": {"type": ["string", "null"]},
    "product": {"type": ["string", "null"]},
    "issue_type": {"type": "string", "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": ["number", "null"]},
}

INSTRUCTION = "Write only valid JSON following this contract"


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Instruction, contract, optional feedback, and last the MESSAGE line (the stand-in reads after it)."""
    lines = [INSTRUCTION + ":", json.dumps(CONTRACT)]
    if feedback:
        lines.append(feedback)
    lines.append("MESSAGE: " + text)
    return "\n".join(lines)


def parse(raw):
    """Strict parse: anything that is not a JSON object raises ValueError. Nothing is repaired."""
    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as e:
        raise ValueError("not valid JSON: %s" % e) from None
    if not isinstance(value, dict):
        raise ValueError("JSON is not an object")
    return value


def _type_ok(value, expected):
    kinds = expected if isinstance(expected, list) else [expected]
    for kind in kinds:
        if kind == "null" and value is None:
            return True
        if kind == "string" and isinstance(value, str):
            return True
        if kind == "boolean" and isinstance(value, bool):
            return True
        if kind == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
            return True
    return False


def check(result):
    """Return the list of problems: missing keys, wrong types, values outside the allowed lists."""
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key '%s'" % key)
            continue
        value = result[key]
        if not _type_ok(value, rule["type"]):
            problems.append("'%s' has the wrong type (expected %s)" % (key, rule["type"]))
            continue
        if "allowed" in rule and value not in rule["allowed"]:
            problems.append("'%s' is %r, not one of %s" % (key, value, rule["allowed"]))
    return problems
