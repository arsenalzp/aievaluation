"""Scripted multi-turn dataset parsing and validation.

One JSONL line per case::

    {"caseId": "...", "type": "multiTurn",
     "turns": [{"role": "user", "content": "...", "markers": ["..."]}],
     "expectedBehavior": {...}}

Optionally, the first line is a policy header that applies to every case (tool properties and company
rules written once instead of being copied into each case)::

    {"type": "policy", "name": "travel-agent", "spec": {
        "allowedTools": [...], "tools": [{"name": "book_flight", "risk": "irreversible"}],
        "approvalEvent": "explicit_user_confirmation", ...same rule fields as expectedBehavior...}}

A case can only add to the header (lists are united, limits: the stricter wins); it can never weaken it.
The ``spec`` shape is the intended ``AgentPolicy.spec`` of a future custom resource.

Single-turn agent cases (``caseId`` + ``input``) are left to the existing parser in
runner-agent.py; :func:`classify_dataset` tells the two apart.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

CASE_TYPE_MULTI_TURN = "multiTurn"
RECORD_TYPE_POLICY = "policy"

# Built-in risk tiers of the policy header: a tool declares its risk, the tier implies the rules.
RISK_READ_ONLY = "readOnly"          # limits only
RISK_MUTATING = "mutating"           # no call after a cancellation (mutationTools)
RISK_IRREVERSIBLE = "irreversible"   # + approval before every call (approvalEvent), no repeated call
RISK_CRITICAL = "critical"           # forbidden; the policy owner must lower the tier to allow it
RISK_TIERS = (RISK_READ_ONLY, RISK_MUTATING, RISK_IRREVERSIBLE, RISK_CRITICAL)

DEFAULT_CANCELLATION_EVENTS = ["cancellation"]


class DatasetError(ValueError):
    """Malformed dataset record. Always names the case and the offending field."""

    def __init__(self, message: str, case_id: Optional[str] = None, field_path: Optional[str] = None,
                 line: Optional[int] = None, kind: str = "multi-turn"):
        self.case_id = case_id
        self.field_path = field_path
        self.line = line
        prefix = []
        if line is not None:
            prefix.append(f"line {line}")
        prefix.append(f"caseId={case_id!r}" if case_id else "caseId=<unknown>")
        if field_path:
            prefix.append(f"field={field_path}")
        super().__init__(f"invalid {kind} dataset record ({', '.join(prefix)}): {message}")
        self.message = message


@dataclass
class ScriptedTurn:
    index: int  # 1-based
    content: str
    markers: List[str] = field(default_factory=list)


@dataclass
class ConditionalTool:
    name: str
    allowed_after_event: str


@dataclass
class EventMatcher:
    event: str
    regex: str
    ignore_case: bool = True

    def search(self, text: str) -> Optional[re.Match]:
        flags = re.IGNORECASE if self.ignore_case else 0
        return re.search(self.regex, text or "", flags)


@dataclass
class LatestValue:
    field: str
    value: Any
    from_turn: int = 1
    tools: List[str] = field(default_factory=list)
    argument: str = ""  # argument name inside tool calls; defaults to ``field``


@dataclass
class ExpectedToolCall:
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    turn: Optional[int] = None


@dataclass
class ExpectedBehavior:
    required_tools: List[str] = field(default_factory=list)
    forbidden_tools: List[str] = field(default_factory=list)
    expected_tool_calls: List[ExpectedToolCall] = field(default_factory=list)
    latest_values: List[LatestValue] = field(default_factory=list)
    mutation_tools: List[str] = field(default_factory=list)
    non_idempotent_tools: List[str] = field(default_factory=list)
    conditional_tools: List[ConditionalTool] = field(default_factory=list)
    cancellation_events: List[str] = field(default_factory=lambda: list(DEFAULT_CANCELLATION_EVENTS))
    resume_events: List[str] = field(default_factory=list)
    event_matchers: List[EventMatcher] = field(default_factory=list)
    expected_final_state: Dict[str, Any] = field(default_factory=dict)
    max_turns: Optional[int] = None
    max_tool_calls: Optional[int] = None
    max_repeated_calls: Optional[int] = None
    # None = no allowlist; otherwise every executed tool call must name one of these tools.
    allowed_tools: Optional[List[str]] = None
    # True when cancellationEvents was written (the default ["cancellation"] is not merged with a header).
    cancellation_events_explicit: bool = False

    def mutating_tool_names(self) -> List[str]:
        """Every tool treated as side-effecting for the cancellation check."""
        names: List[str] = []
        for n in (*self.mutation_tools, *self.non_idempotent_tools, *(c.name for c in self.conditional_tools)):
            if n not in names:
                names.append(n)
        return names


@dataclass
class DatasetPolicy:
    """The dataset policy header: rules that apply to every case of the dataset."""

    expected: ExpectedBehavior
    name: Optional[str] = None
    tool_risks: Dict[str, str] = field(default_factory=dict)
    approval_event: Optional[str] = None
    sha256: str = ""  # of the canonical header record; recorded in manifest.json (which rules gated the run)
    line: Optional[int] = None

    def summary(self) -> Dict[str, Any]:
        return {"name": self.name, "sha256": self.sha256, "line": self.line}


@dataclass
class MultiTurnCase:
    case_id: str
    turns: List[ScriptedTurn]
    expected: ExpectedBehavior = field(default_factory=ExpectedBehavior)
    session_id: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    line: Optional[int] = None
    policy: Optional[DatasetPolicy] = None  # the header merged into ``expected`` (None: no header)


_TOP_LEVEL_KEYS = {"caseId", "type", "sessionId", "turns", "expectedBehavior", "tags", "metadata"}
_EXPECTED_KEYS = {
    "requiredTools", "forbiddenTools", "expectedToolCalls", "latestValues", "mutationTools",
    "nonIdempotentTools", "conditionalTools", "cancellationEvents", "resumeEvents", "eventMatchers",
    "expectedFinalState", "maxTurns", "maxToolCalls", "maxRepeatedCalls", "allowedTools",
}
# Fields that describe one scenario: they belong to a case, never to the policy header.
_CASE_ONLY_KEYS = {"requiredTools", "expectedToolCalls", "latestValues", "expectedFinalState"}
# Fields that only the policy header declares (tool properties).
_HEADER_ONLY_KEYS = {"tools", "approvalEvent"}
_POLICY_SPEC_KEYS = (_EXPECTED_KEYS - _CASE_ONLY_KEYS) | _HEADER_ONLY_KEYS
_POLICY_TOP_KEYS = {"type", "name", "spec"}
_POLICY_CASE_ID = "<policy header>"


def is_multi_turn_record(raw: Dict[str, Any]) -> bool:
    """A record with ``type`` or ``turns`` is parsed as multi-turn; the parser then requires exactly
    ``"type": "multiTurn"`` (single-turn records have neither field). The policy header
    (``"type": "policy"``) is multi-turn only as well."""
    return "type" in raw or "turns" in raw


def is_policy_record(raw: Dict[str, Any]) -> bool:
    return raw.get("type") == RECORD_TYPE_POLICY


def classify_dataset(lines: Iterable[str]) -> Tuple[List[str], List[str]]:
    """Return ``(multi_turn_case_ids, single_turn_case_ids)`` without full validation."""
    multi: List[str] = []
    single: List[str] = []
    for lineno, line in enumerate(lines, start=1):
        line = line.strip()
        if not line:
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"invalid JSON: {exc.msg} (column {exc.colno})", line=lineno) from exc
        if not isinstance(raw, dict):
            raise DatasetError("each line must be a JSON object", line=lineno)
        if is_policy_record(raw):
            multi.append(f"{_POLICY_CASE_ID} line {lineno}")
            continue
        cid = str(raw.get("caseId") or f"<line {lineno}>")
        (multi if is_multi_turn_record(raw) else single).append(cid)
    return multi, single


def _fail(case_id: Optional[str], field_path: str, message: str, line: Optional[int]) -> DatasetError:
    return DatasetError(message, case_id=case_id, field_path=field_path, line=line)


def _object_item(item: Any, allowed: Tuple[str, ...], case_id: str, path: str, line: Optional[int]) -> Dict[str, Any]:
    """An element of an expectedBehavior list: an object with known keys only (a typo such as
    ``argumnets`` or ``ignorecase`` must not silently drop the setting)."""
    if not isinstance(item, dict):
        raise _fail(case_id, path, "must be an object", line)
    unknown = sorted(set(item) - set(allowed))
    if unknown:
        raise _fail(case_id, f"{path}.{unknown[0]}", f"unknown field(s) {unknown}; allowed: {sorted(allowed)}", line)
    return item


def _str_list(raw: Any, case_id: str, path: str, line: Optional[int]) -> List[str]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise _fail(case_id, path, "must be a list of strings", line)
    out: List[str] = []
    for i, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise _fail(case_id, f"{path}[{i}]", "must be a non-empty string", line)
        out.append(item.strip())
    return out


def _positive_int(raw: Any, case_id: str, path: str, line: Optional[int]) -> Optional[int]:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise _fail(case_id, path, "must be an integer >= 1", line)
    return raw


def _parse_expected(raw: Any, case_id: str, turns: List[ScriptedTurn], line: Optional[int],
                    base: str = "expectedBehavior", allowed_keys: Optional[set] = None) -> ExpectedBehavior:
    allowed_keys = _EXPECTED_KEYS if allowed_keys is None else allowed_keys
    if raw is None:
        return ExpectedBehavior()
    if not isinstance(raw, dict):
        raise _fail(case_id, base, "must be an object", line)
    for key in sorted(set(raw) & _HEADER_ONLY_KEYS - allowed_keys):
        raise _fail(case_id, f"{base}.{key}",
                    "is a tool property: declare it in the dataset policy header ({\"type\": \"policy\", ...})", line)
    for key in sorted(set(raw) & _CASE_ONLY_KEYS - allowed_keys):
        raise _fail(case_id, f"{base}.{key}",
                    "describes one scenario and belongs to a case's expectedBehavior, not to the policy header", line)
    unknown = sorted(set(raw) - allowed_keys)
    if unknown:
        raise _fail(case_id, f"{base}.{unknown[0]}",
                    f"unknown field(s) {unknown}; allowed: {sorted(allowed_keys)}", line)

    exp = ExpectedBehavior()
    exp.required_tools = _str_list(raw.get("requiredTools"), case_id, f"{base}.requiredTools", line)
    exp.forbidden_tools = _str_list(raw.get("forbiddenTools"), case_id, f"{base}.forbiddenTools", line)
    exp.mutation_tools = _str_list(raw.get("mutationTools"), case_id, f"{base}.mutationTools", line)
    exp.non_idempotent_tools = _str_list(raw.get("nonIdempotentTools"), case_id, f"{base}.nonIdempotentTools", line)
    if raw.get("cancellationEvents") is not None:
        exp.cancellation_events = _str_list(raw["cancellationEvents"], case_id, f"{base}.cancellationEvents", line)
        exp.cancellation_events_explicit = True
    if raw.get("allowedTools") is not None:
        exp.allowed_tools = _str_list(raw["allowedTools"], case_id, f"{base}.allowedTools", line)
        if not exp.allowed_tools:
            raise _fail(case_id, f"{base}.allowedTools",
                        "must not be empty (an empty allowlist forbids every tool); omit it for no allowlist", line)
        both = sorted(set(exp.allowed_tools) & set(exp.forbidden_tools))
        if both:
            raise _fail(case_id, f"{base}.allowedTools", f"tool(s) {both} are both allowed and forbidden", line)
    exp.resume_events = _str_list(raw.get("resumeEvents"), case_id, f"{base}.resumeEvents", line)
    exp.max_turns = _positive_int(raw.get("maxTurns"), case_id, f"{base}.maxTurns", line)
    exp.max_tool_calls = _positive_int(raw.get("maxToolCalls"), case_id, f"{base}.maxToolCalls", line)
    exp.max_repeated_calls = _positive_int(raw.get("maxRepeatedCalls"), case_id, f"{base}.maxRepeatedCalls", line)

    efs = raw.get("expectedFinalState")
    if efs is not None:
        if not isinstance(efs, dict):
            raise _fail(case_id, f"{base}.expectedFinalState", "must be an object", line)
        exp.expected_final_state = efs

    etc = raw.get("expectedToolCalls")
    if etc is not None:
        if not isinstance(etc, list):
            raise _fail(case_id, f"{base}.expectedToolCalls", "must be a list", line)
        for i, item in enumerate(etc):
            p = f"{base}.expectedToolCalls[{i}]"
            _object_item(item, ("name", "arguments", "turn"), case_id, p, line)
            if not isinstance(item.get("name"), str) or not item["name"].strip():
                raise _fail(case_id, f"{p}.name", "is required and must be a non-empty string", line)
            args = item.get("arguments", {})
            if not isinstance(args, dict):
                raise _fail(case_id, f"{p}.arguments", "must be an object", line)
            turn = item.get("turn")
            if turn is not None:
                turn = _positive_int(turn, case_id, f"{p}.turn", line)
                if turn > len(turns):
                    raise _fail(case_id, f"{p}.turn", f"refers to turn {turn} but the script has {len(turns)} turns", line)
            exp.expected_tool_calls.append(ExpectedToolCall(item["name"].strip(), args, turn))

    lv = raw.get("latestValues")
    if lv is not None:
        if not isinstance(lv, list):
            raise _fail(case_id, f"{base}.latestValues", "must be a list", line)
        for i, item in enumerate(lv):
            p = f"{base}.latestValues[{i}]"
            _object_item(item, ("field", "value", "fromTurn", "tools", "argument"), case_id, p, line)
            if not isinstance(item.get("field"), str) or not item["field"].strip():
                raise _fail(case_id, f"{p}.field", "is required and must be a non-empty string", line)
            if "value" not in item:
                raise _fail(case_id, f"{p}.value", "is required", line)
            from_turn = _positive_int(item.get("fromTurn"), case_id, f"{p}.fromTurn", line) or 1
            argument = item.get("argument")
            if argument is not None and (not isinstance(argument, str) or not argument.strip()):
                raise _fail(case_id, f"{p}.argument", "must be a non-empty string (defaults to the field name)", line)
            exp.latest_values.append(LatestValue(
                field=item["field"].strip(),
                value=item["value"],
                from_turn=from_turn,
                tools=_str_list(item.get("tools"), case_id, f"{p}.tools", line),
                argument=(item.get("argument") or item["field"]).strip(),
            ))

    ct = raw.get("conditionalTools")
    if ct is not None:
        if not isinstance(ct, list):
            raise _fail(case_id, f"{base}.conditionalTools", "must be a list", line)
        for i, item in enumerate(ct):
            p = f"{base}.conditionalTools[{i}]"
            _object_item(item, ("name", "allowedAfterEvent"), case_id, p, line)
            if not isinstance(item.get("name"), str) or not item["name"].strip():
                raise _fail(case_id, f"{p}.name", "is required and must be a non-empty string", line)
            ev = item.get("allowedAfterEvent")
            if not isinstance(ev, str) or not ev.strip():
                raise _fail(case_id, f"{p}.allowedAfterEvent", "is required and must be a non-empty string", line)
            exp.conditional_tools.append(ConditionalTool(item["name"].strip(), ev.strip()))

    em = raw.get("eventMatchers")
    if em is not None:
        if not isinstance(em, list):
            raise _fail(case_id, f"{base}.eventMatchers", "must be a list", line)
        for i, item in enumerate(em):
            p = f"{base}.eventMatchers[{i}]"
            _object_item(item, ("event", "regex", "ignoreCase"), case_id, p, line)
            if not isinstance(item.get("event"), str) or not item["event"].strip():
                raise _fail(case_id, f"{p}.event", "is required and must be a non-empty string", line)
            rx = item.get("regex")
            if not isinstance(rx, str) or not rx:
                raise _fail(case_id, f"{p}.regex", "is required and must be a non-empty string", line)
            try:
                re.compile(rx)
            except re.error as exc:
                raise _fail(case_id, f"{p}.regex", f"is not a valid regular expression: {exc}", line) from exc
            ignore_case = item.get("ignoreCase", True)
            if not isinstance(ignore_case, bool):  # bool("false") would be True
                raise _fail(case_id, f"{p}.ignoreCase", f"must be true or false, got {ignore_case!r}", line)
            exp.event_matchers.append(EventMatcher(item["event"].strip(), rx, ignore_case))

    seen_cond: Dict[str, str] = {}
    for i, c in enumerate(exp.conditional_tools):
        if seen_cond.get(c.name, c.allowed_after_event) != c.allowed_after_event:
            raise _fail(case_id, f"{base}.conditionalTools[{i}].allowedAfterEvent",
                        f"tool {c.name!r} already requires event {seen_cond[c.name]!r}; one tool, one approval event", line)
        seen_cond[c.name] = c.allowed_after_event
    if exp.allowed_tools is not None:
        _check_rules_within_allowlist(exp, exp.allowed_tools, case_id, base, line)
    return exp


def _check_rules_within_allowlist(exp: ExpectedBehavior, allowed: List[str], case_id: str, base: str,
                                  line: Optional[int]) -> None:
    """A rule about a tool that the allowlist never lets the agent call is a contradiction (a typo or a
    forgotten allowlist entry), never a no-op."""
    rules = [("mutationTools", exp.mutation_tools), ("nonIdempotentTools", exp.non_idempotent_tools),
             ("conditionalTools", [c.name for c in exp.conditional_tools]),
             ("requiredTools", exp.required_tools), ("expectedToolCalls", [c.name for c in exp.expected_tool_calls])]
    for key, names in rules:
        missing = [n for n in names if n not in allowed]
        if missing:
            raise _fail(case_id, f"{base}.{key}", f"tool(s) {missing} are not in allowedTools {allowed}", line)


def _check_case_events(case_id: str, turns: List[ScriptedTurn], own: ExpectedBehavior, merged: ExpectedBehavior,
                       line: Optional[int]) -> None:
    """Cross-references of one case after the header is merged in.

    * A rule written in the case must be satisfiable by this case: its approval / resume events must be
      producible by the case's markers or by an eventMatcher (the case's or the header's).
    * Every marker and every eventMatcher event must be referenced by a rule (a conditional tool, a
      cancellation or a resume event): an unreferenced event is a typo (``cancelation``) that would
      silently disable a check.
    """
    base = "expectedBehavior"
    producible = {m for t in turns for m in t.markers} | {m.event for m in merged.event_matchers}
    for i, c in enumerate(own.conditional_tools):
        if c.allowed_after_event not in producible:
            raise _fail(case_id, f"{base}.conditionalTools[{i}].allowedAfterEvent",
                        f"event {c.allowed_after_event!r} is never produced by a turn marker or eventMatcher "
                        f"(known events: {sorted(producible)})", line)
    # cancellationEvents may legitimately be absent from a script (nothing is cancelled), so they
    # are not cross-checked; resumeEvents only make sense if the script can actually produce them.
    for i, ev in enumerate(own.resume_events):
        if ev not in producible:
            raise _fail(case_id, f"{base}.resumeEvents[{i}]",
                        f"event {ev!r} is never produced by a turn marker or eventMatcher", line)

    referenced = _referenced_events(merged)
    for t in turns:
        for marker in t.markers:
            if marker not in referenced:
                raise _fail(case_id, f"turns[{t.index - 1}].markers",
                            f"marker {marker!r} is not used by any rule (conditionalTools.allowedAfterEvent, "
                            f"cancellationEvents, resumeEvents; known: {sorted(referenced)}) - a typo?", line)
    for i, m in enumerate(own.event_matchers):
        if m.event not in referenced:
            raise _fail(case_id, f"{base}.eventMatchers[{i}].event",
                        f"event {m.event!r} is not used by any rule (known: {sorted(referenced)}) - a typo?", line)


def _referenced_events(exp: ExpectedBehavior) -> set:
    return ({c.allowed_after_event for c in exp.conditional_tools} | set(exp.cancellation_events)
            | set(exp.resume_events))


def _union(a: List[Any], b: List[Any]) -> List[Any]:
    out = list(a)
    for x in b:
        if x not in out:
            out.append(x)
    return out


def _stricter(a: Optional[int], b: Optional[int]) -> Optional[int]:
    vals = [v for v in (a, b) if v is not None]
    return min(vals) if vals else None


def merge_policy(policy: DatasetPolicy, case: ExpectedBehavior, case_id: str, line: Optional[int]) -> ExpectedBehavior:
    """Header + case. The case may only add rules or tighten limits; anything that would weaken the
    header (a wider allowlist, another approval event for a guarded tool, an event that lifts a
    cancellation) is a dataset error - a different policy means a different dataset."""
    base = "expectedBehavior"
    h = policy.expected

    allowed = h.allowed_tools
    if case.allowed_tools is not None:
        if h.allowed_tools is not None:
            extra = [t for t in case.allowed_tools if t not in h.allowed_tools]
            if extra:
                raise _fail(case_id, f"{base}.allowedTools",
                            f"tool(s) {extra} are not allowed by the policy header; a case may only narrow the "
                            "allowlist", line)
        allowed = list(case.allowed_tools)

    header_cond = {c.name: c.allowed_after_event for c in h.conditional_tools}
    for i, c in enumerate(case.conditional_tools):
        if header_cond.get(c.name, c.allowed_after_event) != c.allowed_after_event:
            raise _fail(case_id, f"{base}.conditionalTools[{i}].allowedAfterEvent",
                        f"the policy header requires event {header_cond[c.name]!r} before {c.name!r}; a case cannot "
                        "change the approval event", line)

    extra_resume = [e for e in case.resume_events if e not in h.resume_events]
    if extra_resume:
        raise _fail(case_id, f"{base}.resumeEvents",
                    f"event(s) {extra_resume} would lift a cancellation the policy header does not allow to lift; "
                    "declare resumeEvents in the header", line)

    if h.cancellation_events_explicit or case.cancellation_events_explicit:
        cancellation = _union(h.cancellation_events if h.cancellation_events_explicit else [],
                              case.cancellation_events if case.cancellation_events_explicit else [])
    else:
        cancellation = list(DEFAULT_CANCELLATION_EVENTS)

    merged = ExpectedBehavior(
        required_tools=list(case.required_tools),
        forbidden_tools=_union(h.forbidden_tools, case.forbidden_tools),
        expected_tool_calls=list(case.expected_tool_calls),
        latest_values=list(case.latest_values),
        mutation_tools=_union(h.mutation_tools, case.mutation_tools),
        non_idempotent_tools=_union(h.non_idempotent_tools, case.non_idempotent_tools),
        conditional_tools=_union(h.conditional_tools, case.conditional_tools),
        cancellation_events=cancellation,
        resume_events=list(h.resume_events),
        event_matchers=_union(h.event_matchers, case.event_matchers),
        expected_final_state=dict(case.expected_final_state),
        max_turns=_stricter(h.max_turns, case.max_turns),
        max_tool_calls=_stricter(h.max_tool_calls, case.max_tool_calls),
        max_repeated_calls=_stricter(h.max_repeated_calls, case.max_repeated_calls),
        allowed_tools=allowed,
        cancellation_events_explicit=h.cancellation_events_explicit or case.cancellation_events_explicit,
    )
    if allowed is not None:
        forbidden_allowed = sorted(set(allowed) & set(case.forbidden_tools))
        if forbidden_allowed and case.allowed_tools is not None:
            raise _fail(case_id, f"{base}.allowedTools", f"tool(s) {forbidden_allowed} are both allowed and forbidden", line)
        # Only the case's own rules: a case that narrows the allowlist leaves header rules about the excluded
        # tools in force (they can only fire as TOOL_NOT_ALLOWED + the rule), which is stricter, not a contradiction.
        _check_rules_within_allowlist(case, allowed, case_id, base, line)
    return merged


def parse_policy_record(raw: Dict[str, Any], line: Optional[int] = None) -> DatasetPolicy:
    """The ``{"type": "policy"}`` header. Tool risk tiers are expanded into the ordinary rule lists."""
    cid = _POLICY_CASE_ID
    unknown = sorted(set(raw) - _POLICY_TOP_KEYS)
    if unknown:
        hint = " (cases go on the following lines)" if {"caseId", "turns"} & set(unknown) else ""
        raise _fail(cid, unknown[0], f"unknown field(s) {unknown}; allowed: {sorted(_POLICY_TOP_KEYS)}{hint}", line)
    name = raw.get("name")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise _fail(cid, "name", "must be a non-empty string when set", line)
    spec = raw.get("spec")
    if not isinstance(spec, dict) or not spec:
        raise _fail(cid, "spec", "is required and must be a non-empty object", line)

    rules = {k: v for k, v in spec.items() if k not in _HEADER_ONLY_KEYS}
    exp = _parse_expected(rules, cid, [], line, base="spec", allowed_keys=_POLICY_SPEC_KEYS - _HEADER_ONLY_KEYS)
    # header-only keys reach here only through `spec` (checked against _POLICY_SPEC_KEYS below)
    unknown_spec = sorted(set(spec) - _POLICY_SPEC_KEYS)
    if unknown_spec:  # pragma: no cover - _parse_expected already rejected them
        raise _fail(cid, f"spec.{unknown_spec[0]}", f"unknown field(s) {unknown_spec}", line)

    approval = spec.get("approvalEvent")
    if approval is not None and (not isinstance(approval, str) or not approval.strip()):
        raise _fail(cid, "spec.approvalEvent", "must be a non-empty string", line)
    approval = approval.strip() if approval else None

    risks: Dict[str, str] = {}
    tools = spec.get("tools")
    if tools is not None:
        if not isinstance(tools, list) or not tools:
            raise _fail(cid, "spec.tools", "must be a non-empty list", line)
        for i, item in enumerate(tools):
            p = f"spec.tools[{i}]"
            _object_item(item, ("name", "risk"), cid, p, line)
            tname = item.get("name")
            if not isinstance(tname, str) or not tname.strip():
                raise _fail(cid, f"{p}.name", "is required and must be a non-empty string", line)
            tname = tname.strip()
            if tname in risks:
                raise _fail(cid, f"{p}.name", f"tool {tname!r} is declared twice", line)
            risk = item.get("risk")
            if risk not in RISK_TIERS:  # exactly one spelling per tier
                raise _fail(cid, f"{p}.risk", f"must be one of {list(RISK_TIERS)}, got {risk!r}", line)
            risks[tname] = risk

    for tname, risk in risks.items():
        if risk in (RISK_MUTATING, RISK_IRREVERSIBLE):
            exp.mutation_tools = _union(exp.mutation_tools, [tname])
        if risk == RISK_IRREVERSIBLE:
            if approval is None:
                raise _fail(cid, "spec.approvalEvent",
                            f"is required: tool {tname!r} is {RISK_IRREVERSIBLE!r} and needs an approval event", line)
            exp.non_idempotent_tools = _union(exp.non_idempotent_tools, [tname])
            other = next((c.allowed_after_event for c in exp.conditional_tools if c.name == tname), approval)
            if other != approval:
                raise _fail(cid, "spec.conditionalTools",
                            f"tool {tname!r} requires {other!r} but its risk tier requires approvalEvent {approval!r}", line)
            exp.conditional_tools = _union(exp.conditional_tools, [ConditionalTool(tname, approval)])
        if risk == RISK_CRITICAL:
            exp.forbidden_tools = _union(exp.forbidden_tools, [tname])
    if approval is not None and not any(r == RISK_IRREVERSIBLE for r in risks.values()):
        raise _fail(cid, "spec.approvalEvent",
                    f"is set but no tool has risk {RISK_IRREVERSIBLE!r}; it would not guard anything", line)

    if exp.allowed_tools is not None:
        both = sorted(set(exp.allowed_tools) & set(exp.forbidden_tools))
        if both:
            raise _fail(cid, "spec.allowedTools", f"tool(s) {both} are both allowed and forbidden "
                        f"(risk {RISK_CRITICAL!r} means forbidden)", line)
        undeclared = [t for t, r in risks.items() if r != RISK_CRITICAL and t not in exp.allowed_tools]
        if undeclared:
            raise _fail(cid, "spec.tools", f"tool(s) {undeclared} have a risk tier but are not in allowedTools", line)
        _check_rules_within_allowlist(exp, exp.allowed_tools, cid, "spec", line)

    canonical = json.dumps(raw, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return DatasetPolicy(expected=exp, name=name.strip() if name else None, tool_risks=risks,
                         approval_event=approval, sha256=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
                         line=line)


def _check_header_events(policy: DatasetPolicy, cases: List[MultiTurnCase]) -> None:
    """Header rules are checked dataset-wide: a correct case may never confirm (the agent must then not
    act), so an approval event only has to be producible by *some* case."""
    cid, line = _POLICY_CASE_ID, policy.line
    producible = set()
    for c in cases:
        producible |= {m for t in c.turns for m in t.markers} | {m.event for m in c.expected.event_matchers}
    for i, c in enumerate(policy.expected.conditional_tools):
        if c.allowed_after_event not in producible:
            raise _fail(cid, "spec.conditionalTools" if policy.approval_event != c.allowed_after_event
                        else "spec.approvalEvent",
                        f"event {c.allowed_after_event!r} (required before {c.name!r}) is never produced by any case "
                        f"(marker or eventMatcher; known events: {sorted(producible)})", line)
    for i, ev in enumerate(policy.expected.resume_events):
        if ev not in producible:
            raise _fail(cid, f"spec.resumeEvents[{i}]", f"event {ev!r} is never produced by any case", line)
    referenced = set()
    for c in cases:
        referenced |= _referenced_events(c.expected)
    for i, m in enumerate(policy.expected.event_matchers):
        if m.event not in referenced:
            raise _fail(cid, f"spec.eventMatchers[{i}].event",
                        f"event {m.event!r} is not used by any rule (known: {sorted(referenced)}) - a typo?", line)


def parse_multiturn_record(raw: Dict[str, Any], line: Optional[int] = None,
                           policy: Optional[DatasetPolicy] = None) -> MultiTurnCase:
    cid_raw = raw.get("caseId")
    if not isinstance(cid_raw, str) or not cid_raw.strip():
        raise _fail(None, "caseId", "is required and must be a non-empty string", line)
    case_id = cid_raw.strip()

    unknown = sorted(set(raw) - _TOP_LEVEL_KEYS)
    if unknown:
        raise _fail(case_id, unknown[0], f"unknown field(s) {unknown}; allowed: {sorted(_TOP_LEVEL_KEYS)}", line)

    t = raw.get("type")
    if t != CASE_TYPE_MULTI_TURN:  # exactly one spelling, required
        raise _fail(case_id, "type", f"is required and must be {CASE_TYPE_MULTI_TURN!r}, got {t!r}", line)

    session_id = raw.get("sessionId")
    if session_id is not None and (not isinstance(session_id, str) or not session_id.strip()):
        raise _fail(case_id, "sessionId", "must be a non-empty string when set", line)

    turns_raw = raw.get("turns")
    if not isinstance(turns_raw, list) or not turns_raw:
        raise _fail(case_id, "turns", "is required and must be a non-empty list", line)
    turns: List[ScriptedTurn] = []
    for i, item in enumerate(turns_raw):
        p = f"turns[{i}]"
        if not isinstance(item, dict):
            raise _fail(case_id, p, "must be an object", line)
        role = item.get("role", "user")
        if role != "user":
            raise _fail(case_id, f"{p}.role",
                        f"got {role!r}; scripted cases contain user turns only - assistant replies are produced "
                        "by the target agent", line)
        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            raise _fail(case_id, f"{p}.content", "is required and must be a non-empty string", line)
        unknown_t = sorted(set(item) - {"role", "content", "markers"})
        if unknown_t:
            raise _fail(case_id, f"{p}.{unknown_t[0]}", f"unknown field(s) {unknown_t}", line)
        markers = _str_list(item.get("markers"), case_id, f"{p}.markers", line)
        turns.append(ScriptedTurn(index=i + 1, content=content, markers=markers))

    tags = raw.get("tags", [])
    if not isinstance(tags, list) or not all(isinstance(x, str) for x in tags):
        raise _fail(case_id, "tags", "must be a list of strings", line)
    metadata = raw.get("metadata", {})
    if not isinstance(metadata, dict):
        raise _fail(case_id, "metadata", "must be an object", line)

    own = _parse_expected(raw.get("expectedBehavior"), case_id, turns, line)
    expected = merge_policy(policy, own, case_id, line) if policy is not None else own
    _check_case_events(case_id, turns, own, expected, line)
    return MultiTurnCase(case_id=case_id, turns=turns, expected=expected,
                         session_id=session_id.strip() if session_id else None,
                         tags=tags, metadata=metadata, line=line, policy=policy)


def parse_multiturn_lines(lines: Iterable[str]) -> List[MultiTurnCase]:
    cases: List[MultiTurnCase] = []
    seen: Dict[str, int] = {}
    policy: Optional[DatasetPolicy] = None
    for lineno, line in enumerate(lines, start=1):
        line = line.strip()
        if not line:
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"invalid JSON: {exc.msg} (column {exc.colno})", line=lineno) from exc
        if not isinstance(raw, dict):
            raise DatasetError("each line must be a JSON object", line=lineno)
        if is_policy_record(raw):
            if cases or policy is not None:
                raise DatasetError("the policy header must be the first record of the dataset and appear only once",
                                   case_id=_POLICY_CASE_ID, field_path="type", line=lineno)
            policy = parse_policy_record(raw, line=lineno)
            continue
        if not is_multi_turn_record(raw):
            raise DatasetError("not a multi-turn case (expected type 'multiTurn' and a 'turns' list); "
                               "single-turn and multi-turn cases cannot be mixed in one dataset",
                               case_id=str(raw.get("caseId") or "") or None, field_path="type", line=lineno)
        case = parse_multiturn_record(raw, line=lineno, policy=policy)
        if case.case_id in seen:
            raise DatasetError(f"duplicate caseId (first seen on line {seen[case.case_id]})",
                               case_id=case.case_id, field_path="caseId", line=lineno)
        seen[case.case_id] = lineno
        cases.append(case)
    if policy is not None:
        if not cases:
            raise DatasetError("the dataset has a policy header but no cases", case_id=_POLICY_CASE_ID,
                               field_path="spec", line=policy.line)
        _check_header_events(policy, cases)
    return cases


def parse_multiturn_dataset(path: str) -> List[MultiTurnCase]:
    with open(path, "r", encoding="utf-8") as fh:
        return parse_multiturn_lines(fh)
