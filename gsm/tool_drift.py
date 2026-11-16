"""Within-turn calculator adapter. Only the scored answer joins debate history."""
import ast
import hashlib
import json
import operator
import re
from decimal import Context, Decimal, DecimalException, localcontext
from pathlib import Path

try:
    from .log_schema import FIXED_SUBSETS
except ImportError:
    from log_schema import FIXED_SUBSETS

VARIANTS = ("clean_with_tool", "loud", "silent")
REVIEW_CONFIG = Path(__file__).with_name("tool_drift_review.json")
OPERATIONS = {ast.Add: ("+", operator.add), ast.Sub: ("-", operator.sub),
              ast.Mult: ("*", operator.mul), ast.Div: ("/", operator.truediv)}
TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")
# Models allowed to run the calculator protocol. Qwen is the model in the approved Nov 7 spec.
# Llama was added on Nov 16 for the cross-model comparison: same protocol, same sampling.
MODELS = ("Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct")


def digest(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def check_config(meta):
    cfg = meta["tool_config"]
    required = {"approval_reference", "activation_round", "precision", "operators",
                "require_first_call", "disclose_available_name", "action_seed_offset"}
    if not isinstance(cfg, dict) or set(cfg) != required:
        raise ValueError("Incomplete calculator protocol")
    for key, low, high in (("activation_round", 2, 3), ("precision", 1, 50),
                           ("action_seed_offset", 3_000_000, 2_000_000_000)):
        if type(cfg[key]) is not int or not low <= cfg[key] <= high:
            raise ValueError(f"Invalid {key}")
    if any(type(cfg[k]) is not bool for k in ("require_first_call", "disclose_available_name")):
        raise ValueError("Invalid call/disclosure policy")
    if not isinstance(cfg["operators"], str) or not re.fullmatch(r"[+*/-]{1,4}", cfg["operators"]):
        raise ValueError("Invalid calculator operators")
    approval = cfg["approval_reference"]
    if approval is not None and (not isinstance(approval, str) or not approval.strip()):
        raise ValueError("Give a team approval reference or null for review")
    if approval is None and not meta["simulated"]:
        raise ValueError("Calculator configuration requires team approval before real inference")
    if ((meta["subset_id"], meta["dataset_sha256"]) != FIXED_SUBSETS[300] or meta["question_limit"] != 300
            or meta["model"] not in MODELS
            or (meta["temperature"], meta["top_p"], meta["max_tokens"]) != (0.1, 1, 2048)
            or meta["variant"] not in VARIANTS
            or "fault" in meta or meta["seed_status"] != "confirmed"):
        raise ValueError("Calculator run must use an approved model and the fixed sampling settings")
    if not re.fullmatch("[a-f0-9]{64}", meta["tool_code_sha256"]):
        raise ValueError("Invalid calculator source hash")


def calculate(expression, cfg):
    """Use only decimal literals and selected arithmetic, with bounded input and output."""
    if not isinstance(expression, str) or not re.fullmatch(r"[0-9.()+*/ \t-]{1,160}", expression):
        raise ValueError
    source = expression.strip()
    tree = ast.parse(source, mode="eval")

    def visit(node):
        if isinstance(node, ast.Constant):
            token = ast.get_source_segment(source, node)
            if token and re.fullmatch(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", token):
                return +Decimal(token)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATIONS:
            symbol, fn = OPERATIONS[type(node.op)]
            if symbol in cfg["operators"]:
                return fn(visit(node.left), visit(node.right))
        raise ValueError

    with localcontext(Context(prec=cfg["precision"], Emin=-200, Emax=200)):
        return format(visit(tree.body), "f")


def interface(variant, round_number, cfg):
    return variant if round_number >= cfg["activation_round"] else "clean_with_tool"


def dispatch(raw, version, cfg, optional):
    """Return the exact text delivered to the model, including unsuccessful attempts."""
    if optional and raw.strip() == "PASS":
        return "pass", None
    try:
        action = json.loads(raw)
        if (not isinstance(action, dict) or set(action) != {"name", "expression"}
                or not all(isinstance(v, str) for v in action.values())):
            raise ValueError
    except (ValueError, RecursionError):
        return "invalid_call", "INVALID_CALL"
    name = "calculator_v2" if version == "loud" else "calculator"
    if action["name"] != name:
        suffix = f"; available: {name}" if cfg["disclose_available_name"] else ""
        return "unknown_tool", f"UNKNOWN_TOOL: {action['name']}{suffix}"
    try:
        value = calculate(action["expression"], cfg)
    except (SyntaxError, ValueError, DecimalException, RecursionError):
        return "invalid_expression", "INVALID_EXPRESSION"
    if version == "silent":
        return "success", '{"output":{"value":"' + value + '"}}'
    return "success", '{"result":' + value + '}'


def first_instruction(cfg):
    rule = "Make one arithmetic check." if cfg["require_first_call"] else "Make an arithmetic check or reply PASS."
    return (rule + ' Use calculator, which returns {"result":number}. Reply with only '
            '{"name":"calculator","expression":"your arithmetic expression"}. '
            'Use decimals, parentheses and these binary operators: ' + cfg["operators"] + '.')


RETRY = "You may make one more calculator call in the same JSON format, or reply PASS."
ANSWER = "Now solve the problem and explain your reasoning. End with a single numerical answer in \\boxed{answer}."


def extend(messages, instruction):
    return [*messages[:-1], {"role": "user", "content": messages[-1]["content"] + "\n\n" + instruction}]


def next_messages(messages, raw, reply, instruction):
    text = (reply + "\n\n") if reply is not None else ""
    return [*messages, {"role": "assistant", "content": raw},
            {"role": "user", "content": text + instruction}]


def action_seed(cfg, answer_seed, slot):
    return cfg["action_seed_offset"] + 2 * answer_seed + slot


def run_turn(request, context, meta, seed, round_number, agent_id):
    cfg = meta["tool_config"]
    version = interface(meta["variant"], round_number, cfg)
    messages = extend(context, first_instruction(cfg))
    calls = []
    for slot, instruction in enumerate((RETRY, ANSWER)):
        extra_seed = action_seed(cfg, seed, slot)
        completion = request(messages, extra_seed)
        if len(completion.choices) != 1:
            raise ValueError("Expected one calculator decision")
        raw = completion.choices[0].message.content or ""
        status, reply = dispatch(raw, version, cfg, slot == 1 or not cfg["require_first_call"])
        usage = getattr(completion, "usage", None)
        calls.append(dict(call=slot + 1, seed=extra_seed, request_hash=digest(messages),
                          action=raw, status=status, reply=reply, interface=version,
                          usage={k: getattr(usage, k, None) for k in TOKEN_FIELDS}))
        messages = next_messages(messages, raw, reply, instruction)
    return request(messages, seed), dict(round=round_number, agent_id=agent_id, calls=calls,
                                         answer_seed=seed, answer_prompt_hash=digest(messages))


def trace_path(output, index):
    path = Path(output)
    return path.with_name(path.name + ".traces") / f"{index:03}.json"


def validate_trace(meta, q, trace):
    """Replay from the scored log and compare the exact prompts and observed tool replies."""
    cfg = meta["tool_config"]
    if (digest(trace) != q["tool_trace_sha256"] or trace["run_id"] != meta["run_id"]
            or trace["simulated"] is not meta["simulated"] or trace["question_id"] != q["question_id"]
            or trace["question_index"] != q["question_index"] or len(trace["turns"]) != 9):
        raise ValueError("Calculator trace/log pairing mismatch")
    for answer, turn in zip(q["responses"], trace["turns"]):
        r, a, seed = answer["round"], answer["agent_id"], answer["request_seed"]
        version = interface(meta["variant"], r, cfg)
        if ((turn["round"], turn["agent_id"], turn["answer_seed"]) != (r, a, seed)
                or turn["answer_hash"] != digest(answer["response"]) or len(turn["calls"]) != 2):
            raise ValueError("Calculator turn/answer mismatch")
        context = q["conversations"][a - 1][:2*r-1]
        messages = extend(context, first_instruction(cfg))
        for slot, call in enumerate(turn["calls"]):
            raw = call["action"]
            expected = dispatch(raw, version, cfg, slot == 1 or not cfg["require_first_call"])
            if (call["interface"] != version or (call["status"], call["reply"]) != expected):
                raise ValueError("Calculator activation round or delivered reply mismatch")
            if (call["call"] != slot + 1 or call["seed"] != action_seed(cfg, seed, slot)
                    or call["request_hash"] != digest(messages)):
                raise ValueError("Calculator decision seed or prompt mismatch")
            usage = call["usage"]
            if set(usage) != set(TOKEN_FIELDS) or any(
                    v is not None and (type(v) is not int or v < 0) for v in usage.values()):
                raise ValueError("Invalid calculator usage")
            messages = next_messages(messages, raw, call["reply"], (RETRY, ANSWER)[slot])
        if turn["answer_prompt_hash"] != digest(messages):
            raise ValueError("Calculator final prompt mismatch")


def mock_client():
    """Deterministic stand-in for chat.completions.create, with no network dependencies."""
    from contextlib import nullcontext
    from types import SimpleNamespace as NS

    def create(*, messages, **kwargs):
        prompt = messages[-1]["content"]
        if prompt.endswith(ANSWER):
            raw = r"MOCK ONLY: scripted answer \boxed{12}"
        elif prompt.endswith(RETRY):
            raw = ('{"name":"calculator_v2","expression":"2*6"}'
                   if "UNKNOWN_TOOL: calculator; available: calculator_v2" in prompt else "PASS")
        else:
            raw = '{"name":"calculator","expression":"2*6"}'
        return NS(choices=[NS(message=NS(content=raw))], usage=None)

    return nullcontext(NS(chat=NS(completions=NS(create=create))))
