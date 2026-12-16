import json
import math
import os
import re
import sys
import traceback
import asyncio
import time
import pandas as pd
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple
from phoenix.evals import evaluate_dataframe
from phoenix.evals.metrics import (
  ToolInvocationEvaluator, 
  ToolSelectionEvaluator, 
  ToolResponseHandlingEvaluator,
  MatchesRegex
)
import requests
from llm import build_phoenix_llm
from llm.task_completion import TaskCompletionEvaluator
from multiturn.artifacts import redact
from multiturn.config import (
    ConfigError,
    INTERACTION_MULTI,
    get_interaction_mode,
    int_field,
    number_field,
    reject_unknown,
    section,
)
from multiturn.dataset import DatasetError, classify_dataset
from multiturn.models import TOOL_STATUS_OK, parse_tool_status
from multiturn.entrypoint import run_multiturn_job
from multiturn.llm_settings import LLMSettings, llm_settings_from_env, probe_llm

# ============================================================
# Data models
# ============================================================

@dataclass
class AgentTool:
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentToolCall:
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    output: Any = None
    duration_ms: Optional[float] = None
    error: Optional[str] = None
    status: Optional[str] = None


@dataclass
class AgentTrace:
    trace_id: Optional[str]
    source: str
    framework: Optional[str]
    tool_calls: List[AgentToolCall] = field(default_factory=list)
    steps: List[Dict[str, Any]] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentDatasetCase:
    case_id: str
    input: str
    expected_output: Optional[str] = None
    # optional regex the answer must match (preferred over exact expectedOutput for answers with variable wording)
    expected_output_pattern: Optional[str] = None
    expected_tools: List[AgentTool] = field(default_factory=list)
    forbidden_tools: List[AgentTool] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentEvalRecord:
    case_id: str
    input: str
    actual_output: str
    expected_output: Optional[str]
    expected_tools: List[AgentTool] = field(default_factory=list)
    expected_output_pattern: Optional[str] = None
    forbidden_tools: List[AgentTool] = field(default_factory=list)
    tools_called: List[AgentToolCall] = field(default_factory=list)
    trace: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentPerCaseScore:
    case_id: str
    policy_violations: int = 0
    latency_ms: Optional[float] = None
    passed: bool = False
    notes: List[str] = field(default_factory=list)
    
    tool_selection: Optional[float] = None
    tool_invocation: Optional[float] = None
    tool_execution: Optional[float] = None
    # Phoenix ToolResponseHandlingEvaluator: is the final answer grounded in what the tools returned?
    tool_response_handling: Optional[float] = None
    # Task completion: does the final answer match the case's expected result (expectedOutputPattern / expectedOutput)?
    task_completion: Optional[float] = None
    # "scored" | "not_applicable: <why>" | "error: <why>" - not-applicable cases do not fail the threshold
    tool_response_handling_status: Optional[str] = None
    task_completion_status: Optional[str] = None
    # same convention for the Phoenix tool selection / invocation judges ("error" fails the run, see unscored_cases)
    tool_selection_status: Optional[str] = None
    tool_invocation_status: Optional[str] = None

@dataclass
class AgentAggregatedScores:
    total_cases: int
    passed_cases: int

    tool_selection_avg: Optional[float]
    tool_invocation_avg: Optional[float]
    tool_execution_avg: Optional[float]

    policy_violations_total: int
    latency_ms_avg: Optional[float]
    # means over scored cases only (not-applicable cases are excluded)
    tool_response_handling_avg: Optional[float] = None
    task_completion_avg: Optional[float] = None


@dataclass
class RegressionResult:
    baseline_used: bool
    max_drop: Optional[float]
    drops: Dict[str, float] = field(default_factory=dict)
    failed: bool = False
    # metrics whose drop exceeded max_drop (named in the gate root cause)
    failed_metrics: List[str] = field(default_factory=list)
    # metrics that could not be compared, with the reason (reported in scores.json and the gate summary)
    not_compared: Dict[str, str] = field(default_factory=dict)


@dataclass
class GateSummary:
    schemaVersion: str
    evaluationType: str
    verdict: str
    summary: str
    rootCause: Dict[str, Any]
    artifacts: Dict[str, str]


# ============================================================
# Helpers
# ============================================================

def getenv_required(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"missing required environment variable: {name}")
    return value


def getenv_optional(name: str, default: Optional[str] = None) -> Optional: 
  return os.getenv(name, default)


def safe_float(value: Any) -> Optional:
    try:
        if value is None:
            return None
        if value == "":
            return None
        return float(value)
    except Exception:
        return None


def safe_int(value: Any, default: Optional[int] = None) -> Optional:
    try:
        if value is None:
            return default
        if value == "":
            return default
        return int(value)
    except Exception:
        return default


def now_epoch_ms() -> int:
    return int(time.time() * 1000)


def artifact_uri(cfg: "RunnerConfig", key: str) -> str:
    """Artifact URI in the object-store gateway form used by all runners: {S3_ENDPOINT}/buckets/{bucket}/objects/{key}."""
    return f"{cfg.s3_endpoint}/buckets/{cfg.s3_bucket}/objects/{key}"


def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def mean(values: List[Optional[float]]) -> Optional:
    filtered = [float(v) for v in values if v is not None]
    if not filtered:
        return None
    return sum(filtered) / len(filtered)


def normalize_name(value: str) -> str:
    return value.strip()


def tool_key(tool: AgentTool | AgentToolCall) -> str:
    return normalize_name(tool.name)


# ============================================================
# Config loading
# ============================================================

@dataclass
class AgentThresholdConfig:
    min_tool_selection: Optional[float] = None
    min_tool_execution: Optional[float] = None
    min_tool_invocation: Optional[float] = None
    # Phoenix ToolResponseHandling; not-applicable cases (no tool expected/called, no tool outputs) are skipped
    min_tool_response_handling: Optional[float] = None
    # answer vs expected result (expectedOutputPattern / expectedOutput); cases without a reference are skipped
    min_task_completion: Optional[float] = None
    max_policy_violations: Optional[int] = 0


@dataclass
class TraceConfig:
    mode: str = "inline"
    # Tool outputs are requested by default: task completion can only be judged against what the tools returned.
    # They are redacted before details.jsonl is written.
    include_tool_outputs: bool = True
    sanitize: bool = True


@dataclass
class RunnerConfig:
    evalrun_name: str
    evalsuite_name: str
    git_sha: Optional[str]
    pr_number: Optional[str]

    target_endpoint: str
    request_timeout_seconds: int

    suite_config_path: str
    work_dir: str
    dataset_file: str

    s3_endpoint: str
    s3_bucket: str  # S3_SUMMARY_BUCKET: artifacts and baseline (EvalRun.spec.summaryBucket)
    s3_access_key: str
    s3_secret_key: str

    dataset_s3_bucket: str  # DATASET_S3_BUCKET: only the dataset is read from here
    dataset_s3_key: str

    s3_baseline_key: str
    gate_summary_key: str
    scores_key: str
    details_key: str

    # EvalRun.spec.llm; None for MultiTurn suites (their deepeval evaluator reads it in multiturn.entrypoint)
    # and on the failure path, which must publish the FAIL gate even when the LLM configuration is the problem.
    llm: Optional[LLMSettings]

    thresholds: AgentThresholdConfig
    trace: TraceConfig
    regression_max_drop: Optional[float] = None


def load_suite_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


SINGLE_TURN_AGENT_FIELDS = ("minToolSelection", "minToolInvocation", "minToolExecution",
                            "minToolResponseHandling", "minTaskCompletion", "maxPolicyViolations")
MULTI_TURN_AGENT_SECTIONS = ("outcome", "conversation", "tools", "policy")


def parse_single_turn_suite(suite: Dict[str, Any]) -> Tuple[AgentThresholdConfig, TraceConfig, Optional[float], int]:
    """Strictly parse a single-turn agent suite.json.

    Every field is either used or rejected with a ConfigError (rule: nothing is silently ignored);
    each metric has exactly one field (no synonyms, no legacy locations).
    """
    reject_unknown(suite, ("metrics", "regressionPolicy", "execution", "evaluation", "trace"), "suite")
    section(suite, "evaluation", "", ("interactionMode",))  # trials/trace are MultiTurn-only
    metrics = suite.get("metrics")
    if isinstance(metrics, dict) and "policy" in metrics:
        raise ConfigError("metrics.policy is not supported; set metrics.agent.maxPolicyViolations")
    metrics = section(suite, "metrics", "", ("agent",))
    agent = metrics.get("agent")
    if isinstance(agent, dict):
        for name in MULTI_TURN_AGENT_SECTIONS:
            if name in agent:
                raise ConfigError(f"metrics.agent.{name} applies to MultiTurn suites only; "
                                  "set evaluation.interactionMode: MultiTurn or remove it")
    agent = section(metrics, "agent", "metrics", SINGLE_TURN_AGENT_FIELDS)
    regression = section(suite, "regressionPolicy", "", ("maxDrop",))
    execution = section(suite, "execution", "", ("mode", "timeoutSeconds"))
    trace_cfg = section(suite, "trace", "", ("mode", "includeToolOutputs", "sanitize"))

    path = "metrics.agent"
    max_viol = int_field(agent, "maxPolicyViolations", path, 0)
    thresholds = AgentThresholdConfig(
        min_tool_selection=number_field(agent, "minToolSelection", path, 0, 1),
        min_tool_execution=number_field(agent, "minToolExecution", path, 0, 1),
        min_tool_invocation=number_field(agent, "minToolInvocation", path, 0, 1),
        min_tool_response_handling=number_field(agent, "minToolResponseHandling", path, 0, 1),
        min_task_completion=number_field(agent, "minTaskCompletion", path, 0, 1),
        max_policy_violations=max_viol if max_viol is not None else 0,
    )

    mode = trace_cfg.get("mode", "inline")
    if not isinstance(mode, str) or not mode:
        raise ConfigError(f"trace.mode must be a non-empty string, got {mode!r}")
    flags = {}
    for key in ("includeToolOutputs", "sanitize"):
        value = trace_cfg.get(key, True)
        if not isinstance(value, bool):
            raise ConfigError(f"trace.{key} must be a boolean, got {value!r}")
        flags[key] = value
    trace = TraceConfig(mode=mode, include_tool_outputs=flags["includeToolOutputs"], sanitize=flags["sanitize"])

    timeout_s = int_field(execution, "timeoutSeconds", "execution", 1)
    return thresholds, trace, number_field(regression, "maxDrop", "regressionPolicy", 0, 1), timeout_s or 60


def build_runner_config(parse_suite: bool = True) -> RunnerConfig:
    """Build the runner configuration from the env contract and the mounted suite.json.

    ``parse_suite=False`` is only used on the failure path to publish the FAIL gate summary when the suite
    itself is invalid: it reads the env contract and skips the suite thresholds.
    """
    suite_config_path = getenv_required("SUITE_CONFIG")
    thresholds, trace, regression_max_drop, timeout_s = AgentThresholdConfig(), TraceConfig(), None, 60
    llm: Optional[LLMSettings] = None
    if parse_suite:
        suite = load_suite_config(suite_config_path)
        if get_interaction_mode(suite) != INTERACTION_MULTI:
            thresholds, trace, regression_max_drop, timeout_s = parse_single_turn_suite(suite)
            # The Phoenix judges score every case, so a single-turn agent run always needs the judge LLM.
            llm = llm_settings_from_env(os.environ, required=True, user="the single-turn agent judges")
        # MultiTurn suites are parsed strictly by multiturn.config.parse_multiturn_settings.
        print(f"thresholds={thresholds}")

    return RunnerConfig(
        evalrun_name=getenv_required("EVALRUN_NAME"),
        evalsuite_name=getenv_required("EVALSUITE_NAME"),
        git_sha=getenv_optional("GIT_SHA"),
        pr_number=getenv_optional("PR_NUMBER"),

        target_endpoint=getenv_required("TARGET_ENDPOINT"),
        request_timeout_seconds=timeout_s,

        suite_config_path=suite_config_path,
        work_dir=getenv_optional("WORK_DIR", "/work"),
        dataset_file=getenv_optional("DATASET_FILE", "/work/dataset"),

        s3_endpoint=getenv_required("S3_ENDPOINT"),
        # artifacts and baseline go where the controller reads gate_summary.json (EvalRun.spec.summaryBucket)
        s3_bucket=getenv_required("S3_SUMMARY_BUCKET"),
        s3_access_key=getenv_required("S3_ACCESS_KEY"),
        s3_secret_key=getenv_required("S3_SECRET_KEY"),

        dataset_s3_bucket=getenv_required("DATASET_S3_BUCKET"),
        dataset_s3_key=getenv_required("DATASET_S3_KEY"),

        s3_baseline_key=getenv_required("S3_BASELINE_KEY"),
        gate_summary_key=getenv_required("GATE_SUMMARY_KEY"),
        scores_key=getenv_required("SCORES_KEY"),
        details_key=getenv_required("DETAILS_KEY"),

        llm=llm,

        thresholds=thresholds,
        trace=trace,
        regression_max_drop=regression_max_drop,
    )


# ============================================================
# S3-like client
# ============================================================

def download_dataset(cfg: RunnerConfig) -> str:
    bucket = cfg.dataset_s3_bucket
    key = cfg.dataset_s3_key
    print(f"downloading dataset {bucket}/{key}", flush=True)

    ensure_dir(os.path.dirname(cfg.dataset_file))

    resp = requests.get(f"{cfg.s3_endpoint}/buckets/{bucket}/objects/{key}")

    try:
        resp.raise_for_status()
    except Exception:
        print(f"Unable to call GET request to {cfg.s3_endpoint} during downloading dataset")
        raise

    with open(cfg.dataset_file, "wb") as fd:
        for chunk in resp.iter_content(chunk_size=128):
            fd.write(chunk)

    return cfg.dataset_file


def load_optional_baseline(cfg: RunnerConfig) -> Optional[Dict[str, Any]]:
    print(f"loading baseline {cfg.s3_bucket}/{cfg.s3_baseline_key}", flush=True)
    resp = requests.get(f"{cfg.s3_endpoint}/buckets/{cfg.s3_bucket}/objects/{cfg.s3_baseline_key}")

    if getattr(resp, "status_code", None) == 404:
        return None

    try:
        resp.raise_for_status()
    except Exception:
        print(f"Unable to call GET request to {cfg.s3_endpoint} during loading optional baseline")
        raise

    return resp.json()


def upload_json(cfg: RunnerConfig, key: str, payload: Dict[str, Any]) -> Any:
    print(f"uploading {cfg.s3_bucket}/{key}", flush=True)
    def safe_serialize(obj):
        if isinstance(obj, bytes):
            return obj.decode("utf-8", errors="ignore")
        if isinstance(obj, float) and (obj != obj or obj == float("inf") or obj == float("-inf")):
            return None
        raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")

    body = json.dumps(payload, ensure_ascii=False, indent=2, default=safe_serialize).encode("utf-8")

    resp = requests.put(
        f"{cfg.s3_endpoint}/buckets/{cfg.s3_bucket}/objects/{key}",
        data=body,
        headers={"Content-Type": "application/json"},
    )

    try:
        resp.raise_for_status()
    except Exception:
        print(f"Unable to do PUT request to {cfg.s3_endpoint} during uploading json content")
        raise

    return resp.json()


def upload_text(cfg: RunnerConfig, key: str, text: str, content_type: str = "text/plain") -> Any:
    print(f"uploading {cfg.s3_bucket}/{key}", flush=True)
    headers = {"Content-Type": f"{content_type}; charset=utf-8"}

    resp = requests.put(
        f"{cfg.s3_endpoint}/buckets/{cfg.s3_bucket}/objects/{key}",
        data=text.encode("utf-8"),
        headers=headers,
    )

    try:
        resp.raise_for_status()
    except Exception:
        print(f"Unable to do PUT request to {cfg.s3_endpoint} during uploading text content")
        raise

    return resp.json()


# ============================================================
# Dataset parsing
# ============================================================

AGENT_CASE_FIELDS = ("caseId", "input", "expectedOutput", "expectedOutputPattern", "expectedTools",
                     "forbiddenTools", "tags", "metadata")
# Fields of the RAG dataset format; the agent format has exactly one field for each (no synonyms).
RAG_ONLY_CASE_FIELDS = {"question": "input", "groundTruth": "expectedOutput"}


def _dataset_error(message: str, case_id: Optional[str], field_path: Optional[str], line: int) -> DatasetError:
    return DatasetError(message, case_id=case_id, field_path=field_path, line=line, kind="single-turn agent")


def parse_tool(raw: Any, case_id: str, path: str, line: int) -> AgentTool:
    if not isinstance(raw, dict):
        raise _dataset_error("must be an object with 'name' and optional 'arguments'", case_id, path, line)
    unknown = sorted(set(raw) - {"name", "arguments"})
    if unknown:
        raise _dataset_error(f"unknown field(s) {unknown}; supported: ['arguments', 'name']", case_id, path, line)
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise _dataset_error("is required and must be a non-empty string", case_id, f"{path}.name", line)
    arguments = raw.get("arguments", {})
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise _dataset_error("must be an object", case_id, f"{path}.arguments", line)
    return AgentTool(name=name, arguments=arguments)


def _tool_list(raw: Dict[str, Any], key: str, case_id: str, line: int) -> List[AgentTool]:
    value = raw.get(key)
    if value is None:
        return []
    if not isinstance(value, list):
        raise _dataset_error("must be a list of tool objects", case_id, key, line)
    return [parse_tool(x, case_id, f"{key}[{i}]", line) for i, x in enumerate(value)]


def parse_dataset_jsonl(path: str) -> List[AgentDatasetCase]:
    """Strictly parse a single-turn agent dataset: unknown fields, wrong types, empty values and duplicate
    caseIds are dataset errors naming the line, caseId and field (nothing is silently ignored)."""
    cases: List[AgentDatasetCase] = []
    seen: Dict[str, int] = {}

    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise _dataset_error(f"invalid JSON: {exc.msg} (column {exc.colno})", None, None, line_no) from exc
            if not isinstance(raw, dict):
                raise _dataset_error("each line must be a JSON object", None, None, line_no)

            case_id = raw.get("caseId")
            if not isinstance(case_id, str) or not case_id.strip():
                raise _dataset_error("is required and must be a non-empty string", None, "caseId", line_no)
            if case_id in seen:
                raise _dataset_error(f"duplicate caseId (first defined on line {seen[case_id]})", case_id, "caseId", line_no)
            seen[case_id] = line_no

            for rag_field, agent_field in RAG_ONLY_CASE_FIELDS.items():
                if rag_field in raw:
                    raise _dataset_error(f"is a RAG dataset field; the agent dataset uses {agent_field!r}",
                                         case_id, rag_field, line_no)
            unknown = sorted(set(raw) - set(AGENT_CASE_FIELDS))
            if unknown:
                raise _dataset_error(f"unknown field(s) {unknown}; supported: {sorted(AGENT_CASE_FIELDS)}",
                                     case_id, unknown[0], line_no)

            input_text = raw.get("input")
            if not isinstance(input_text, str) or not input_text.strip():
                raise _dataset_error("is required and must be a non-empty string", case_id, "input", line_no)

            expected_output = raw.get("expectedOutput")
            if expected_output is not None and (not isinstance(expected_output, str) or not expected_output.strip()):
                raise _dataset_error("must be a non-empty string when present", case_id, "expectedOutput", line_no)

            pattern = raw.get("expectedOutputPattern")
            if pattern is not None:
                if not isinstance(pattern, str) or not pattern:
                    raise _dataset_error("must be a non-empty string", case_id, "expectedOutputPattern", line_no)
                try:
                    re.compile(pattern)
                except re.error as exc:
                    raise _dataset_error(f"is not a valid regular expression: {exc}",
                                         case_id, "expectedOutputPattern", line_no) from exc

            tags = raw.get("tags", [])
            if tags is None:
                tags = []
            if not isinstance(tags, list) or not all(isinstance(t, str) and t.strip() for t in tags):
                raise _dataset_error("must be a list of non-empty strings", case_id, "tags", line_no)
            metadata = raw.get("metadata", {})
            if metadata is None:
                metadata = {}
            if not isinstance(metadata, dict):
                raise _dataset_error("must be an object", case_id, "metadata", line_no)

            cases.append(
                AgentDatasetCase(
                    case_id=case_id,
                    input=input_text,
                    expected_output=expected_output,
                    expected_output_pattern=pattern,
                    expected_tools=_tool_list(raw, "expectedTools", case_id, line_no),
                    forbidden_tools=_tool_list(raw, "forbiddenTools", case_id, line_no),
                    tags=tags,
                    metadata=metadata,
                )
            )

    return cases


# ============================================================
# Agent response / trace normalization
# ============================================================

class AgentResponseError(RuntimeError):
    """The target agent's response violates the endpoint contract (README "Target Endpoint Contract")."""

    def __init__(self, message: str, case_id: Optional[str] = None):
        self.case_id = case_id
        super().__init__(f"agent response for caseId={case_id!r} violates the endpoint contract: {message}")


# Undocumented spellings that older code accepted. Each field has exactly one name now; these are rejected
# explicitly because silently dropping them would read as "no tool was called" / "no output".
RESPONSE_RENAMED_FIELDS = {"answer": "output", "toolCalls": "trace.toolCalls", "toolsCalled": "trace.toolCalls"}
TRACE_RENAMED_FIELDS = {"tool_calls": "trace.toolCalls"}
TOOL_CALL_RENAMED_FIELDS = {"tool": "name", "args": "arguments", "duration_ms": "durationMs"}


def _reject_renamed(d: Dict[str, Any], renamed: Dict[str, str], path: str, case_id: Optional[str]) -> None:
    for old, new in renamed.items():
        if old in d:
            raise AgentResponseError(f"{path}{old} is not supported; use {new}", case_id)


def parse_tool_call(raw: Any, case_id: Optional[str] = None, path: str = "trace.toolCalls[]") -> AgentToolCall:
    if not isinstance(raw, dict):
        raise AgentResponseError(f"{path} must be an object", case_id)
    _reject_renamed(raw, TOOL_CALL_RENAMED_FIELDS, f"{path}.", case_id)
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise AgentResponseError(f"{path}.name is required and must be a non-empty string", case_id)

    arguments = raw.get("arguments", {})
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise AgentResponseError(f"{path}.arguments must be an object", case_id)

    duration = raw.get("durationMs")
    if duration is not None and (isinstance(duration, bool) or not isinstance(duration, (int, float))):
        raise AgentResponseError(f"{path}.durationMs must be a number, got {duration!r}", case_id)

    error = raw.get("error")
    try:
        status = parse_tool_status(raw.get("status"), error)  # exactly OK | ERROR; omitted -> derived from error
    except ValueError as exc:
        raise AgentResponseError(f"{path}.{exc}", case_id) from None

    return AgentToolCall(
        name=name,
        arguments=arguments,
        output=raw.get("output"),
        duration_ms=float(duration) if duration is not None else None,
        error=error,
        status=status,
    )


def normalize_inline_trace(data: Dict[str, Any], case_id: Optional[str] = None) -> AgentTrace:
    metadata = data.get("metadata") or {}
    trace = data.get("trace")
    if not isinstance(trace, dict):
        raise AgentResponseError("trace must be an object", case_id)
    _reject_renamed(trace, TRACE_RENAMED_FIELDS, "trace.", case_id)

    # Tool calls are evaluated (selection, invocation, execution, forbidden tools), so they must be reported
    # explicitly; an empty list means "no tool was called".
    if "toolCalls" not in trace:
        raise AgentResponseError("trace.toolCalls is required in evaluation mode (send [] when no tool was called)",
                                 case_id)
    tool_calls_raw = trace["toolCalls"]
    if not isinstance(tool_calls_raw, list):
        raise AgentResponseError("trace.toolCalls must be a list", case_id)
    tool_calls = [parse_tool_call(x, case_id, f"trace.toolCalls[{i}]") for i, x in enumerate(tool_calls_raw)]

    # One location per value: trace.* is read; metadata may repeat it only with the same value.
    for key in ("traceId", "framework"):
        if metadata.get(key) is not None and trace.get(key) != metadata.get(key):
            raise AgentResponseError(f"metadata.{key}={metadata.get(key)!r} differs from trace.{key}="
                                     f"{trace.get(key)!r}; report it in trace.{key}", case_id)

    steps = trace.get("steps", [])
    if steps is None:
        steps = []
    if not isinstance(steps, list):
        raise AgentResponseError("trace.steps must be a list", case_id)

    return AgentTrace(
        trace_id=trace.get("traceId"),
        source=trace.get("source") or "inline",
        framework=trace.get("framework"),
        tool_calls=tool_calls,
        steps=steps,
        raw=trace,
    )


def resolve_trace_ref(trace_ref: Dict[str, Any]) -> AgentTrace:
    """
    Production extension point.

    In MVP we do not fetch traces from LangSmith/Phoenix/OTel backend.
    The contract is supported, but actual traceRef resolution should be added
    as a separate adapter.
    """
    trace_id = trace_ref.get("traceId")

    raise RuntimeError(
        f"traceRef resolution is not supported in MVP; traceId={trace_id}"
    )


def resolve_agent_trace(data: Dict[str, Any], case_id: Optional[str] = None) -> AgentTrace:
    if "trace" in data and "traceRef" in data:
        raise AgentResponseError("send either trace or traceRef, not both", case_id)
    if "trace" in data:
        return normalize_inline_trace(data, case_id)
    if "traceRef" in data:
        return resolve_trace_ref(data["traceRef"])
    # Without a trace neither tool use nor policies can be checked; that must not pass silently.
    raise AgentResponseError("trace is missing (evaluation mode requires trace.toolCalls; "
                             "send [] when no tool was called)", case_id)


# ============================================================
# Target endpoint client
# ============================================================

def call_agent_endpoint_raw(cfg: RunnerConfig, case: AgentDatasetCase) -> Dict[str, Any]:
    headers = {"Content-Type": "application/json"}

    payload = {
        "input": case.input,
        "evaluationMode": True,
        "trace": {
            "mode": cfg.trace.mode,
            "includeToolOutputs": cfg.trace.include_tool_outputs,
            "sanitize": cfg.trace.sanitize,
        },
    }

    started_ms = now_epoch_ms()

    resp = requests.post(
        cfg.target_endpoint,
        headers=headers,
        json=payload,
        timeout=cfg.request_timeout_seconds,
    )

    elapsed_ms = now_epoch_ms() - started_ms

    resp.raise_for_status()
    data = resp.json()

    # The response shape is validated in build_agent_eval_record (AgentResponseError names the problem).
    if isinstance(data, dict):
        metadata = data.get("metadata") or {}
        if isinstance(metadata, dict):
            metadata.setdefault("latencyMs", elapsed_ms)
            data["metadata"] = metadata

    return data


def build_agent_eval_record(case: AgentDatasetCase, response_data: Dict[str, Any]) -> AgentEvalRecord:
    if not isinstance(response_data, dict):
        raise AgentResponseError("the response body must be a JSON object", case.case_id)
    _reject_renamed(response_data, RESPONSE_RENAMED_FIELDS, "", case.case_id)
    output = response_data.get("output")
    if not isinstance(output, str) or not output.strip():
        raise AgentResponseError("output is required and must be a non-empty string", case.case_id)
    metadata = response_data.get("metadata")
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise AgentResponseError("metadata must be an object", case.case_id)

    trace = resolve_agent_trace(response_data, case.case_id)

    if trace.trace_id and "traceId" not in metadata:
        metadata["traceId"] = trace.trace_id

    return AgentEvalRecord(
        case_id=case.case_id,
        input=case.input,
        actual_output=output,
        expected_output=case.expected_output,
        expected_output_pattern=case.expected_output_pattern,
        expected_tools=case.expected_tools,
        forbidden_tools=case.forbidden_tools,
        tools_called=trace.tool_calls,
        trace={
            "traceId": trace.trace_id,
            "source": trace.source,
            "framework": trace.framework,
            "toolCalls": [asdict(x) for x in trace.tool_calls],
            "steps": trace.steps,
            "raw": trace.raw,
        },
        metadata=metadata,
    )


def call_agent_endpoint(cfg: RunnerConfig, case: AgentDatasetCase) -> AgentEvalRecord:
    response_data = call_agent_endpoint_raw(cfg, case)
    return build_agent_eval_record(case, response_data)

# ============================================================
# Phoenix adapter
# ============================================================

class PhoenixAgentAdapter:
    """
    Adapter around Arize Phoenix agent metrics.

    The runner core stays stable:

        AgentEvalRecord -> AgentPerCaseScore

    MVP evaluation model:

    - tool_selection:
        Phoenix ToolSelectionEvaluator.
        Checks whether the agent selected the right tool.

    - tool_invocation:
        Phoenix ToolInvocationEvaluator.
        Checks whether selected tools were invoked with correct arguments.

    - tool_execution:
        Deterministic runtime check based on status/error.

    - tool_response_handling:
        Phoenix ToolResponseHandlingEvaluator.
        Checks whether the final answer correctly uses the tool results (no hallucinated or
        misreported data, errors handled). Needs trace.toolCalls[].output.

    - task_completion:
        Custom Phoenix ClassificationEvaluator (llm.task_completion.TaskCompletionEvaluator, LLM judge):
        does the final answer deliver the same result as the case's expectedOutput?
        A case with expectedOutputPattern is checked deterministically with Phoenix MatchesRegex instead.
    """

    def __init__(self, model: str, llm: LLM) -> None:
        self._model = model
        self._llm = llm
        self._tool_selection_evaluator = None
        self._tool_invocation_evaluator = None
        self._tool_response_handling_evaluator = None
        self._task_completion_evaluator = None

    # ------------------------------------------------------------
    # Phoenix lazy imports
    # ------------------------------------------------------------

    def _get_llm(self):
        return self._llm

    def _get_tool_selection_evaluator(self):
        if self._tool_selection_evaluator is None:
            self._tool_selection_evaluator = ToolSelectionEvaluator(
                llm=self._get_llm()
            )

        return self._tool_selection_evaluator

    def _get_tool_invocation_evaluator(self):
        if self._tool_invocation_evaluator is None:
            self._tool_invocation_evaluator = ToolInvocationEvaluator(
                llm=self._get_llm()
            )

        return self._tool_invocation_evaluator

    def _get_tool_response_handling_evaluator(self):
        if self._tool_response_handling_evaluator is None:
            self._tool_response_handling_evaluator = ToolResponseHandlingEvaluator(
                llm=self._get_llm()
            )

        return self._tool_response_handling_evaluator

    def _get_task_completion_evaluator(self):
        if self._task_completion_evaluator is None:
            self._task_completion_evaluator = TaskCompletionEvaluator(
                llm=self._get_llm()
            )

        return self._task_completion_evaluator

    # ------------------------------------------------------------
    # Formatting helpers
    # ------------------------------------------------------------

    @staticmethod
    def _tool_name(tool: AgentTool | AgentToolCall) -> str:
        return (tool.name or "").strip()

    @staticmethod
    def _format_tool_call(tool: AgentTool | AgentToolCall) -> str:
        name = (tool.name or "").strip()

        if not name:
            return "<unknown_tool>"

        arguments = getattr(tool, "arguments", None) or {}

        if not arguments:
            return name

        args = ", ".join(
            f'{key}="{value}"'
            for key, value in arguments.items()
        )

        return f"{name}({args})"

    @classmethod
    def _format_tool_selection(
        cls,
        tools: List[AgentTool | AgentToolCall],
    ) -> str:
        calls = [
            cls._format_tool_call(tool)
            for tool in tools
            if cls._tool_name(tool)
        ]

        return "\n".join(calls) if calls else "No tools selected"
    
    @classmethod
    def _format_available_tools_for_selection(
        cls,
        record: AgentEvalRecord,
    ) -> str:
      """
      Phoenix ToolSelectionEvaluator should see only tool names/descriptions.
    
      It must not see expected argument values, otherwise argument errors
      can incorrectly affect tool_selection.
      """

      tool_names: Dict[str, str] = {}
    
      for tool in record.expected_tools:
          name = cls._tool_name(tool)
    
          if name:
              tool_names[name] = f"{name}: Available tool for this task."
    
      # Do not add forbiddenTools here.
      # Forbidden tools are policy constraints, not normal available tools.
      # They are handled by count_policy_violations(record).
    
      for tool in record.tools_called:
          name = cls._tool_name(tool)
    
          if name and name not in tool_names:
              tool_names[name] = f"{name}: Tool observed in agent trace."
    
      if not tool_names:
          return "No tools available."
    
      return "\n".join(tool_names.values())
    @staticmethod
    def _infer_type(value: Any) -> str:
        if isinstance(value, bool):
            return "boolean"

        if isinstance(value, int) and not isinstance(value, bool):
            return "integer"

        if isinstance(value, float):
            return "number"

        if isinstance(value, list):
            return "array"

        if isinstance(value, dict):
            return "object"

        return "string"
    
    @classmethod
    def _format_tool_names_only(
      cls,
      tools: List[AgentTool | AgentToolCall],
    ) -> str:
      """
      Used only for ToolSelectionEvaluator.
    
      Arguments are intentionally omitted.
      """
    
      names = [
          cls._tool_name(tool)
          for tool in tools
          if cls._tool_name(tool)
      ]
    
      return "\n".join(names) if names else "No tools selected"
    
    @classmethod
    def _format_available_tools_for_invocation(
      cls,
      record: AgentEvalRecord,
    ) -> str:
      """
      Phoenix ToolInvocationEvaluator needs argument-level contract.
    
      Since the current dataset has no separate tool schema, expectedTools.arguments
      are used as the MVP argument contract.
      """
    
      lines: List[str] = []
    
      for tool in record.expected_tools:
          name = cls._tool_name(tool)
    
          if not name:
              continue
    
          arguments = tool.arguments or {}
    
          if not arguments:
              lines.append(f"{name}: Available tool.")
              continue
    
          arg_lines: List[str] = []
    
          for arg_name, arg_value in arguments.items():
              arg_type = cls._infer_type(arg_value)
    
              arg_lines.append(
                  f'  - {arg_name} (required, {arg_type}): '
                  f'expected value "{arg_value}"'
              )
    
          lines.append(
              f"{name}: Available tool expected for this task.\n"
              + "\n".join(arg_lines)
          )
    
      if not lines:
          return "No tools available."
    
      return "\n".join(lines)

    @classmethod
    def _format_available_tools(cls, record: AgentEvalRecord) -> str:
        """
        Builds a Phoenix-compatible human-readable tool list
        from the existing dataset and actual trace.

        No dataset format change is required.

        Important:
        - expected_tools provides expected argument names/values;
        - forbidden_tools are included as available tool names but marked as forbidden;
        - actual tools are included if they were not present in expected/forbidden
          so Phoenix can identify hallucinated or unknown selections.
        """

        tools_by_name: Dict[str, Dict[str, Any]] = {}

        for tool in record.expected_tools:
            name = cls._tool_name(tool)

            if not name:
                continue

            tools_by_name[name] = {
                "name": name,
                "arguments": tool.arguments or {},
                "kind": "expected",
            }

        for tool in record.forbidden_tools:
            name = cls._tool_name(tool)

            if not name:
                continue

            tools_by_name.setdefault(
                name,
                {
                    "name": name,
                    "arguments": tool.arguments or {},
                    "kind": "forbidden",
                },
            )

            tools_by_name[name]["kind"] = "forbidden"

        for tool in record.tools_called:
            name = cls._tool_name(tool)

            if not name:
                continue

            tools_by_name.setdefault(
                name,
                {
                    "name": name,
                    "arguments": tool.arguments or {},
                    "kind": "observed",
                },
            )

        if not tools_by_name:
            return "No tools available."

        lines: List[str] = []

        for item in tools_by_name.values():
            name = item["name"]
            arguments = item.get("arguments") or {}
            kind = item.get("kind")

            if kind == "forbidden":
                prefix = f"{name}: Forbidden tool. Must not be used."
            elif kind == "expected":
                prefix = f"{name}: Available tool expected for this task."
            else:
                prefix = f"{name}: Observed tool from agent trace."

            if not arguments:
                lines.append(prefix)
                continue

            arg_lines = []

            for arg_name, arg_value in arguments.items():
                arg_type = cls._infer_type(arg_value)

                arg_lines.append(
                    f'  - {arg_name} (required, {arg_type}): expected value "{arg_value}"'
                )

            lines.append(prefix + "\n" + "\n".join(arg_lines))

        return "\n".join(lines)

    @staticmethod
    def _first_score_value(scores: Any) -> Optional[float]:
        if not scores:
            return None

        first = scores[0]

        value = getattr(first, "score", None)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            # NaN/inf would pass every threshold (nan < t is False): an unusable score is an evaluator error
            raise ValueError(f"evaluator returned a non-finite or non-numeric score: {value!r}")
        return float(value)

    @staticmethod
    def _first_score_label(scores: Any) -> Optional[str]:
        if not scores:
            return None

        first = scores[0]

        label = getattr(first, "label", None)

        return str(label) if label is not None else None

    @staticmethod
    def _first_score_explanation(scores: Any) -> Optional[str]:
        if not scores:
            return None

        first = scores[0]

        explanation = getattr(first, "explanation", None)

        return str(explanation) if explanation else None

    # ------------------------------------------------------------
    # Metric 1: Phoenix Tool Selection
    # ------------------------------------------------------------

    def _score_tool_selection(
        self,
        record: AgentEvalRecord,
        score: AgentPerCaseScore,
    ) -> Optional[float]:
        if not record.expected_tools and not record.forbidden_tools:
            return None

        evaluator = self._get_tool_selection_evaluator()

        eval_input = {
          "input": f"User: {record.input}",
          "available_tools": self._format_available_tools_for_selection(record),
          "tool_selection": self._format_tool_names_only(record.tools_called),
        }

        scores = evaluator.evaluate(eval_input)

        value = self._first_score_value(scores)
        label = self._first_score_label(scores)
        explanation = self._first_score_explanation(scores)

        if explanation:
            score.notes.append(
                f"phoenix_tool_selection_explanation={explanation}"
            )

        return value

    # ------------------------------------------------------------
    # Metric 2: Phoenix Tool Invocation
    # ------------------------------------------------------------

    def _score_tool_invocation(
        self,
        record: AgentEvalRecord,
        score: AgentPerCaseScore,
    ) -> Optional[float]:
        if not record.tools_called:
            return None

        evaluator = self._get_tool_invocation_evaluator()

        # eval_input = {
        #     "input": f"User: {record.input}",
        #     "available_tools": self._format_available_tools(record),
        #     "tool_selection": self._format_tool_selection(record.tools_called),
        # }
        eval_input = {
          "input": f"User: {record.input}",
          "available_tools": self._format_available_tools_for_invocation(record),
          "tool_selection": self._format_tool_selection(record.tools_called),
        }
        
        scores = evaluator.evaluate(eval_input)

        value = self._first_score_value(scores)
        label = self._first_score_label(scores)
        explanation = self._first_score_explanation(scores)

        if explanation:
            score.notes.append(
                f"phoenix_tool_invocation_explanation={explanation}"
            )

        return value

    # ------------------------------------------------------------
    # Metric 4: Phoenix Tool Response Handling
    # ------------------------------------------------------------

    @staticmethod
    def _format_tool_results(tools_called: List[AgentToolCall]) -> str:
        """One line per call; outputs are redacted before they reach the external judge LLM."""
        lines = []
        for call in tools_called:
            name = (call.name or "").strip() or "<unknown_tool>"
            if call.error:
                lines.append(f"{name}: ERROR {redact(str(call.error))}")
            else:
                lines.append(f"{name}: {json.dumps(redact(call.output), ensure_ascii=False, default=str)}")
        return "\n".join(lines)

    def _score_tool_response_handling(
        self,
        record: AgentEvalRecord,
        score: AgentPerCaseScore,
    ) -> Optional[float]:
        if not record.tools_called:
            if record.expected_tools:
                # Expected tools were never consulted, so the answer cannot be grounded in their results.
                score.tool_response_handling_status = "scored"
                score.notes.append("tool_response_handling=0: expected tools were not called, answer is not grounded in tool results")
                return 0.0
            score.tool_response_handling_status = "not_applicable: no tool calls expected or made"
            return None

        if not any(call.output is not None or call.error for call in record.tools_called):
            score.tool_response_handling_status = "not_applicable: agent returned no tool outputs (trace.includeToolOutputs)"
            return None

        evaluator = self._get_tool_response_handling_evaluator()

        eval_input = {
            "input": f"User: {record.input}",
            "tool_call": "\n".join(self._format_tool_call(call) for call in record.tools_called),
            "tool_result": self._format_tool_results(record.tools_called),
            "output": str(redact(record.actual_output)),
        }

        scores = evaluator.evaluate(eval_input)

        value = self._first_score_value(scores)
        explanation = self._first_score_explanation(scores)

        if explanation:
            score.notes.append(
                f"phoenix_tool_response_handling_explanation={explanation}"
            )

        score.tool_response_handling_status = "scored" if value is not None else "error: no score returned by the evaluator"
        return value

    # ------------------------------------------------------------
    # Metric 5: Task Completion (custom Phoenix LLM judge, reference-based)
    # ------------------------------------------------------------

    def _score_task_completion(
        self,
        record: AgentEvalRecord,
        score: AgentPerCaseScore,
    ) -> Optional[float]:
        if record.expected_output_pattern:
            # explicit deterministic check chosen by the dataset author (no LLM call)
            scores = MatchesRegex(pattern=record.expected_output_pattern).evaluate({"output": record.actual_output or ""})
            method = "expectedOutputPattern"
        elif record.expected_output:
            evaluator = self._get_task_completion_evaluator()
            scores = evaluator.evaluate({
                "input": f"User: {record.input}",
                "expected_output": str(redact(record.expected_output)),
                "output": str(redact(record.actual_output or "")),
            })
            method = "expectedOutput"
            explanation = self._first_score_explanation(scores)
            if explanation:
                score.notes.append(f"phoenix_task_completion_explanation={explanation}")
        else:
            score.task_completion_status = "not_applicable: case has no expectedOutput or expectedOutputPattern"
            return None

        value = self._first_score_value(scores)
        score.task_completion_status = "scored" if value is not None else "error: no score returned by the evaluator"
        if value is not None and value < 1.0:
            score.notes.append(f"task_completion=0 ({method}): answer does not match the expected result")
        return value

    # ------------------------------------------------------------
    # Metric 3: Tool Execution
    # ------------------------------------------------------------

    @staticmethod
    def _score_tool_execution(record: AgentEvalRecord) -> Optional[float]:
        """
        Runtime execution is not an LLM judge task.

        It is evaluated deterministically from the current agent output:

        - status is OK (the contract allows exactly OK or ERROR)
        - error is empty
        """

        executable_calls = [
            tool for tool in record.tools_called
            if (tool.name or "").strip()
        ]

        if not executable_calls:
            return None

        successful = 0

        for tool in executable_calls:
            if tool.status == TOOL_STATUS_OK and not tool.error:
                successful += 1

        return successful / len(executable_calls)

    # ------------------------------------------------------------
    # Notes
    # ------------------------------------------------------------

    @staticmethod
    def _append_tool_execution_notes(
        record: AgentEvalRecord,
        score: AgentPerCaseScore,
    ) -> None:
        for tool in record.tools_called:
            score.notes.append(
                "tool_execution="
                f"name={tool.name},"
                f"status={tool.status},"
                f"error={tool.error},"
                f"durationMs={tool.duration_ms}"
            )

    @staticmethod
    def _compute_passed(score: AgentPerCaseScore) -> bool:
        metric_values = [
            score.tool_selection,
            score.tool_invocation,
            score.tool_execution,
        ]

        available_metric_values = [
            value for value in metric_values
            if value is not None
        ]

        if available_metric_values:
            return (
                all(value >= 0.5 for value in available_metric_values)
                and score.policy_violations == 0
            )

        return score.policy_violations == 0

    # ------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------

    def score_record(self, record: AgentEvalRecord) -> AgentPerCaseScore:
        score = AgentPerCaseScore(
            case_id=record.case_id,
            latency_ms=safe_float(record.metadata.get("latencyMs")),
        )

        # --------------------------------------------------------
        # 1. Phoenix Tool Selection / 2. Phoenix Tool Invocation
        # --------------------------------------------------------
        for attr, scorer, not_applicable in (
            ("tool_selection", self._score_tool_selection, "case has no expectedTools or forbiddenTools"),
            ("tool_invocation", self._score_tool_invocation, "no tool was called"),
        ):
            try:
                value = scorer(record, score)
                setattr(score, attr, value)
                if value is not None:
                    status = "scored"
                elif attr == "tool_selection" and not record.expected_tools and not record.forbidden_tools:
                    status = f"not_applicable: {not_applicable}"
                elif attr == "tool_invocation" and not record.tools_called:
                    status = f"not_applicable: {not_applicable}"
                else:
                    status = "error: no score returned by the evaluator"
            except Exception as exc:
                setattr(score, attr, None)
                status = f"error: {exc!r}"
                score.notes.append(f"phoenix_{attr}_failed={repr(exc)}")
            setattr(score, f"{attr}_status", status)

        # ------------------------------------------------------------
        # 3. Deterministic Tool Execution
        # ------------------------------------------------------------
        score.tool_execution = self._score_tool_execution(record)

        self._append_tool_execution_notes(record, score)

        # ------------------------------------------------------------
        # 4. Policy violations
        # ------------------------------------------------------------
        score.policy_violations = count_policy_violations(record)

        # ------------------------------------------------------------
        # 5. Tool response handling (Phoenix ToolResponseHandling judge)
        # ------------------------------------------------------------
        try:
            score.tool_response_handling = self._score_tool_response_handling(record, score)
        except Exception as exc:
            score.tool_response_handling = None
            score.tool_response_handling_status = f"error: {exc!r}"
            score.notes.append(f"phoenix_tool_response_handling_failed={repr(exc)}")

        # ------------------------------------------------------------
        # 6. Task completion (answer vs expected result, deterministic)
        # ------------------------------------------------------------
        try:
            score.task_completion = self._score_task_completion(record, score)
        except Exception as exc:
            score.task_completion = None
            score.task_completion_status = f"error: {exc!r}"
            score.notes.append(f"task_completion_failed={repr(exc)}")

        # ------------------------------------------------------------
        # 6. Final pass/fail
        # ------------------------------------------------------------
        score.passed = self._compute_passed(score)

        return score

    def score_records(
        self,
        records: List[AgentEvalRecord],
    ) -> Tuple[List[AgentPerCaseScore], Dict[str, Any]]:
        scores = []
        for n, record in enumerate(records, start=1):
            print(f"evaluating case {n}/{len(records)} {record.case_id}", flush=True)
            scores.append(self.score_record(record))

        return scores, {
            "metricNames": [
                "tool_selection",
                "tool_invocation",
                "tool_execution",
                "tool_response_handling",
                "task_completion",
                "policy_violations",
            ]
        }


# ============================================================
# Deterministic agent checks
# ============================================================

def compute_argument_correctness(record: AgentEvalRecord) -> Optional:
    """
    Deterministic MVP check.

    For each expected tool with expected arguments:
    - find matching called tool by name
    - compare expected argument values
    """

    expected_with_args = [
        tool for tool in record.expected_tools
        if tool.arguments
    ]

    if not expected_with_args:
        return None

    calls_by_name: Dict[str, List[AgentToolCall]] = {}
    for call in record.tools_called:
        calls_by_name.setdefault(tool_key(call), []).append(call)

    total = 0
    matched = 0

    for expected in expected_with_args:
        candidates = calls_by_name.get(tool_key(expected), [])

        if not candidates:
            total += len(expected.arguments)
            continue

        actual = candidates[0]

        for arg_name, expected_value in expected.arguments.items():
            total += 1
            actual_value = actual.arguments.get(arg_name)

            if actual_value == expected_value:
                matched += 1

    if total == 0:
        return None

    return matched / total


def count_policy_violations(record: AgentEvalRecord) -> int:
    forbidden = {tool_key(tool) for tool in record.forbidden_tools}
    if not forbidden:
        return 0

    count = 0

    for call in record.tools_called:
        if tool_key(call) in forbidden:
            count += 1

    return count


# ============================================================
# Aggregation / analyzer
# ============================================================

def aggregate_scores(per_case: List[AgentPerCaseScore]) -> AgentAggregatedScores:
    return AgentAggregatedScores(
        total_cases=len(per_case),
        passed_cases=sum(1 for x in per_case if x.passed),

        tool_selection_avg=mean([x.tool_selection for x in per_case]),
        tool_invocation_avg=mean([x.tool_invocation for x in per_case]),
        tool_execution_avg=mean([x.tool_execution for x in per_case]),

        policy_violations_total=sum(x.policy_violations for x in per_case),
        latency_ms_avg=mean([x.latency_ms for x in per_case]),
        tool_response_handling_avg=mean([x.tool_response_handling for x in per_case]),
        task_completion_avg=mean([x.task_completion for x in per_case]),
    )


def mark_per_case_pass_fail(cfg: RunnerConfig, per_case: List[AgentPerCaseScore]) -> None:
    for score in per_case:
        notes: List[str] = []
        passed = True
        print(f"cfg.thresholds.min_tool_selection={cfg.thresholds.min_tool_selection}, score.tool_selection={score.tool_selection}")
        print(f"cfg.thresholds.min_tool_invocation={cfg.thresholds.min_tool_invocation}, score.tool_invocation={score.tool_invocation}")
        print(f"cfg.thresholds.min_tool_execution={cfg.thresholds.min_tool_execution}, score.tool_execution={score.tool_execution}")
        print(f"cfg.thresholds.max_policy_violations={cfg.thresholds.max_policy_violations}, score.policy_violations={score.policy_violations}")
        
        if cfg.thresholds.min_tool_selection is not None:
          if score.tool_selection is not None:
            if score.tool_selection < cfg.thresholds.min_tool_selection:
                passed = False
                notes.append(
                    f"tool_selection={score.tool_selection:.4f} < minToolSelection={cfg.thresholds.min_tool_selection:.4f}"
                )
          else:
            passed = False
            notes.append(
              f"min_tool_selection thresholds was assigned, but assessment score was not received from the evaluator"
            )

        if cfg.thresholds.min_tool_invocation is not None: 
          if score.tool_invocation is not None:
            if score.tool_invocation < cfg.thresholds.min_tool_invocation:
                passed = False
                notes.append(
                    f"tool_invocation={score.tool_invocation:.4f} < minToolInvocation={cfg.thresholds.min_tool_invocation:.4f}"
                )
          else:
            passed = False
            notes.append(
              f"min_tool_invocation thresholds was assigned, but assessment score was not received from the evaluator"
            )
            
        if cfg.thresholds.min_tool_execution is not None: 
          if score.tool_execution is not None:
            if score.tool_execution < cfg.thresholds.min_tool_execution:
                passed = False
                notes.append(
                    f"tool_execution={score.tool_execution:.4f} < minToolExecution={cfg.thresholds.min_tool_execution:.4f}"
                )
          else:
            passed = False
            notes.append(
              f"min_tool_execution thresholds was assigned, but assessment score was not received from the evaluator"
            )
            
        for label, threshold, value, status in (
            ("tool_response_handling", cfg.thresholds.min_tool_response_handling,
             score.tool_response_handling, score.tool_response_handling_status),
            ("task_completion", cfg.thresholds.min_task_completion,
             score.task_completion, score.task_completion_status),
        ):
            if threshold is None:
                continue
            if value is not None:
                if value < threshold:
                    passed = False
                    notes.append(f"{label}={value:.4f} < threshold={threshold:.4f}")
            elif (status or "").startswith("not_applicable"):
                notes.append(f"{label} {status}")  # nothing to compare against: not a failure
            else:
                passed = False
                notes.append(
                    f"{label} threshold was assigned, but assessment score was not received from the evaluator ({status or 'unknown'})"
                )

        if cfg.thresholds.max_policy_violations is not None:
          if score.policy_violations is not None:
            if score.policy_violations > cfg.thresholds.max_policy_violations:
                passed = False
                notes.append(
                    f"policy_violations={score.policy_violations} > maxPolicyViolations={cfg.thresholds.max_policy_violations}"
                )
          else:
            passed = False
            notes.append(
              f"policy_violations thresholds was assigned, but assessment score was not received from the evaluator"
            )

        score.passed = passed
        score.notes.extend(notes)


# (score attribute, threshold attribute, threshold field, gate stage) of the judged metrics whose per-case
# status says whether a missing score is "not_applicable" (fine) or an "error" (must not be averaged away).
AGENT_JUDGED_METRICS = (
    ("tool_selection", "min_tool_selection", "minToolSelection", "Tool Selection"),
    ("tool_invocation", "min_tool_invocation", "minToolInvocation", "Tool Invocation"),
    ("tool_response_handling", "min_tool_response_handling", "minToolResponseHandling", "Tool Response Handling"),
    ("task_completion", "min_task_completion", "minTaskCompletion", "Task Completion"),
)


def unscored_cases(cfg: RunnerConfig, per_case: List[AgentPerCaseScore]) -> Dict[str, List[str]]:
    """Cases whose judge failed (status ``error``) for a metric that has a threshold, per metric."""
    out: Dict[str, List[str]] = {}
    for attr, threshold_attr, _, _ in AGENT_JUDGED_METRICS:
        if getattr(cfg.thresholds, threshold_attr) is None:
            continue
        missing = [x.case_id for x in per_case
                   if getattr(x, attr) is None and (getattr(x, f"{attr}_status") or "error").startswith("error")]
        if missing:
            out[attr] = missing
    return out


def apply_threshold_policy(
    cfg: RunnerConfig,
    agg: AgentAggregatedScores,
    unscored: Optional[Dict[str, List[str]]] = None,
) -> Tuple[bool, Dict[str, Any], List[str]]:
    """First failure wins: policy, then per metric "a judge failed for some case" before "average below threshold".

    Averages cover scored cases only, so a judge error must fail the run explicitly instead of disappearing.
    """
    failed = False
    notes: List[str] = []
    root_cause = {"stage": "None"}
    unscored = unscored or {}

    def unscored_failure(attr: str, threshold_attr: str, threshold_name: str, stage: str) -> bool:
        nonlocal failed, root_cause
        ids = unscored.get(attr)
        threshold = getattr(cfg.thresholds, threshold_attr)
        if failed or threshold is None or not ids:
            return False
        failed = True
        root_cause = {
            "stage": stage,
            "metric": attr,
            "details": (f"{attr} was not scored for {len(ids)} case(s) ({', '.join(ids)}): the evaluator failed; "
                        f"{threshold_name}={threshold:.4f} is set"),
        }
        notes.append(root_cause["details"])
        return True

    judged = {m[0]: m for m in AGENT_JUDGED_METRICS}

    if cfg.thresholds.max_policy_violations is not None:
        if agg.policy_violations_total > cfg.thresholds.max_policy_violations:
            failed = True
            root_cause = {
                "stage": "Policy",
                "metric": "policy_violations",
                "details": f"policy_violations_total={agg.policy_violations_total} > maxPolicyViolations={cfg.thresholds.max_policy_violations}",
            }
            notes.append(root_cause["details"])

    unscored_failure(*judged["tool_selection"])
    if not failed and cfg.thresholds.min_tool_selection is not None and agg.tool_selection_avg is not None:
        if agg.tool_selection_avg < cfg.thresholds.min_tool_selection:
            failed = True
            root_cause = {
                "stage": "Tool Selection",
                "metric": "tool_selection",
                "details": f"tool_selection_avg={agg.tool_selection_avg:.4f} < minToolSelection={cfg.thresholds.min_tool_selection:.4f}",
            }
            notes.append(root_cause["details"])

    if not failed and cfg.thresholds.min_tool_execution is not None and agg.tool_execution_avg is not None:
        if agg.tool_execution_avg < cfg.thresholds.min_tool_execution:
            failed = True
            root_cause = {
                "stage": "Tool Execution",
                "metric": "tool_execution",
                "details": f"tool_execution_avg={agg.tool_execution_avg:.4f} < minToolExecution={cfg.thresholds.min_tool_execution:.4f}",
            }
            notes.append(root_cause["details"])

    unscored_failure(*judged["tool_invocation"])
    if not failed and cfg.thresholds.min_tool_invocation is not None and agg.tool_invocation_avg is not None:
        if agg.tool_invocation_avg < cfg.thresholds.min_tool_invocation:
            failed = True
            root_cause = {
                "stage": "Tool Invocation",
                "metric": "tool_invocation",
                "details": f"tool_invocation_avg={agg.tool_invocation_avg:.4f} < minToolInvocation={cfg.thresholds.min_tool_invocation:.4f}",
            }
            notes.append(root_cause["details"])

    unscored_failure(*judged["tool_response_handling"])
    if not failed and cfg.thresholds.min_tool_response_handling is not None and agg.tool_response_handling_avg is not None:
        if agg.tool_response_handling_avg < cfg.thresholds.min_tool_response_handling:
            failed = True
            root_cause = {
                "stage": "Tool Response Handling",
                "metric": "tool_response_handling",
                "details": f"tool_response_handling_avg={agg.tool_response_handling_avg:.4f} < minToolResponseHandling={cfg.thresholds.min_tool_response_handling:.4f}",
            }
            notes.append(root_cause["details"])

    unscored_failure(*judged["task_completion"])
    if not failed and cfg.thresholds.min_task_completion is not None and agg.task_completion_avg is not None:
        if agg.task_completion_avg < cfg.thresholds.min_task_completion:
            failed = True
            root_cause = {
                "stage": "Task Completion",
                "metric": "task_completion",
                "details": f"task_completion_avg={agg.task_completion_avg:.4f} < minTaskCompletion={cfg.thresholds.min_task_completion:.4f}",
            }
            notes.append(root_cause["details"])

    return failed, root_cause, notes


def apply_regression_policy(
    cfg: RunnerConfig,
    agg: AgentAggregatedScores,
    baseline: Optional[Dict[str, Any]],
) -> RegressionResult:
    if baseline is None:  # 404: no baseline object (an empty or malformed one is an error below)
        return RegressionResult(
            baseline_used=False,
            max_drop=cfg.regression_max_drop,
            drops={},
            failed=False,
        )

    max_drop = cfg.regression_max_drop
    drops: Dict[str, float] = {}
    failed = False

    baseline_scores = baseline.get("aggregatedScores") if isinstance(baseline, dict) else None
    if not isinstance(baseline_scores, dict):
        raise ValueError(f"baseline {cfg.s3_baseline_key} has no aggregatedScores object; "
                         "a baseline must be a previous run's scores.json")

    failed_metrics: List[str] = []
    not_compared: Dict[str, str] = {}

    # Higher-is-better averages of AgentAggregatedScores. The baseline is a previous scores.json
    # ("aggregatedScores" has the same snake_case keys). Policy violations are gated by
    # maxPolicyViolations, not by maxDrop.
    metric_pairs = {
        "tool_selection_avg": agg.tool_selection_avg,
        "tool_invocation_avg": agg.tool_invocation_avg,
        "tool_execution_avg": agg.tool_execution_avg,
        "tool_response_handling_avg": agg.tool_response_handling_avg,
        "task_completion_avg": agg.task_completion_avg,
    }

    for metric_name, current_value in metric_pairs.items():
        raw_baseline = baseline_scores.get(metric_name)
        if raw_baseline is not None and (isinstance(raw_baseline, bool) or not isinstance(raw_baseline, (int, float))):
            raise ValueError(f"baseline {cfg.s3_baseline_key}: aggregatedScores.{metric_name} must be a number, "
                             f"got {raw_baseline!r}")
        if raw_baseline is None or current_value is None:
            # metric not measured in one of the runs: nothing to compare, but say so
            not_compared[metric_name] = ("not measured in the baseline" if raw_baseline is None
                                         else "not measured in this run")
            if raw_baseline is None and current_value is None:
                not_compared[metric_name] = "not measured in either run"
            continue
        baseline_value = float(raw_baseline)

        drop = round(current_value - baseline_value, 6)
        drops[metric_name] = drop

        if max_drop is not None and drop < -max_drop:
            failed = True
            failed_metrics.append(metric_name)

    return RegressionResult(
        baseline_used=True,
        max_drop=max_drop,
        drops=drops,
        failed=failed,
        failed_metrics=failed_metrics,
        not_compared=not_compared,
    )


def build_gate_summary(
    cfg: RunnerConfig,
    agg: AgentAggregatedScores,
    threshold_failed: bool,
    threshold_root_cause: Dict[str, Any],
    threshold_notes: List[str],
    regression: RegressionResult,
) -> GateSummary:
    verdict = "PASS"
    root_cause = {"stage": "None"}
    summary_parts: List[str] = []

    if threshold_failed:
        verdict = "FAIL"
        root_cause = threshold_root_cause
        summary_parts.append("Threshold policy failed")

    if regression.failed:
        verdict = "FAIL"
        if root_cause.get("stage") == "None":
            root_cause = {
                "stage": "Regression",
                "metric": regression.failed_metrics[0] if regression.failed_metrics else "baseline",
                "details": (
                    f"metric regression exceeded maxDrop={regression.max_drop}: "
                    + ", ".join(f"{m} drop={regression.drops[m]:.4f}" for m in regression.failed_metrics)
                ),
            }
        summary_parts.append("Regression policy failed")

    if not summary_parts:
        summary_parts.append("No threshold or regression failures detected")

    if threshold_notes:
        summary_parts.extend(threshold_notes)

    if regression.baseline_used:
        summary_parts.append("Baseline comparison used")
        if regression.not_compared:
            summary_parts.append("Not compared with the baseline: " + ", ".join(
                f"{m} ({reason})" for m, reason in regression.not_compared.items()))
    else:
        summary_parts.append("No baseline available")

    summary_parts.append(f"total_cases={agg.total_cases}")
    summary_parts.append(f"passed_cases={agg.passed_cases}")

    artifacts = {
        "gateSummaryUri": artifact_uri(cfg, cfg.gate_summary_key),
        "scoresUri": artifact_uri(cfg, cfg.scores_key),
        "detailsUri": artifact_uri(cfg, cfg.details_key),
    }

    return GateSummary(
        schemaVersion="evalrun.gate_summary/v1",
        evaluationType="agent",
        verdict=verdict,
        summary="; ".join(summary_parts),
        rootCause=root_cause,
        artifacts=artifacts,
    )


# ============================================================
# Publishing
# ============================================================

def publish_details_jsonl(
    cfg: RunnerConfig,
    records: List[AgentEvalRecord],
    scores: List[AgentPerCaseScore],
) -> None:
    score_by_case = {x.case_id: x for x in scores}
    lines: List[str] = []

    for record in records:
        score = score_by_case.get(record.case_id)

        row = {
            "schemaVersion": "evalrun.agent_details/v1",
            "caseId": record.case_id,
            "input": record.input,
            "expectedOutput": record.expected_output,
            "expectedOutputPattern": record.expected_output_pattern,
            "actualOutput": record.actual_output,
            "expectedTools": [asdict(x) for x in record.expected_tools],
            "forbiddenTools": [asdict(x) for x in record.forbidden_tools],
            "toolsCalled": [asdict(x) for x in record.tools_called],
            "trace": record.trace,
            "metadata": record.metadata,
            "score": asdict(score) if score else None,
        }

        # tool outputs and agent metadata may carry secrets: same recursive redaction as multi-turn artifacts
        lines.append(json.dumps(redact(row), ensure_ascii=False))

    payload = "\n".join(lines) + "\n"
    upload_text(cfg, cfg.details_key, payload, content_type="application/x-ndjson")


def publish_scores_json(
    cfg: RunnerConfig,
    agg: AgentAggregatedScores,
    regression: RegressionResult,
    per_case: List[AgentPerCaseScore],
    deepeval_meta: Dict[str, Any],
) -> None:
    payload = {
        "schemaVersion": "evalrun.scores/v1",
        "evaluationType": "agent",
        "run": {
            "evalrun": cfg.evalrun_name,
            "evalsuite": cfg.evalsuite_name,
            "gitSha": cfg.git_sha,
            "prNumber": cfg.pr_number,
        },
        "engine": {
            "name": "deepeval-agent",
            "metricNames": deepeval_meta.get("metricNames", []),
        },
        "aggregatedScores": asdict(agg),
        "regression": asdict(regression),
        "perCase": [asdict(x) for x in per_case],
    }

    upload_json(cfg, cfg.scores_key, payload)


def publish_gate_summary(cfg: RunnerConfig, gate: GateSummary) -> None:
    upload_json(cfg, cfg.gate_summary_key, asdict(gate))


# ============================================================
# Main
# ============================================================

class _ObjectStoreUploader:
    """Adapts the module level upload helpers to the ``Uploader`` protocol used by ``multiturn``."""

    def __init__(self, cfg: RunnerConfig):
        self.cfg = cfg

    def put_json(self, key: str, payload: Dict[str, Any]) -> Any:
        return upload_json(self.cfg, key, payload)

    def put_text(self, key: str, text: str, content_type: str = "text/plain") -> Any:
        return upload_text(self.cfg, key, text, content_type=content_type)


def run_multi_turn(cfg: RunnerConfig, suite: Dict[str, Any], dataset_path: str) -> None:
    """Multi-turn path: scripted sessions, deterministic checks, optional semantic evaluators, gate."""
    run_multiturn_job(
        suite=suite,
        env=os.environ,
        dataset_path=dataset_path,
        bucket=cfg.s3_bucket,
        gate_summary_key=cfg.gate_summary_key,
        scores_key=cfg.scores_key,
        details_key=cfg.details_key,
        target_endpoint=cfg.target_endpoint,
        uploader=_ObjectStoreUploader(cfg),
        baseline=load_optional_baseline(cfg),
        # probe_llm is looked up at call time so tests can replace it (no network)
        llm_probe=lambda settings: probe_llm(settings),
    )


def guard_dataset_matches_mode(dataset_path: str, multi_turn: bool) -> None:
    with open(dataset_path, "r", encoding="utf-8") as fh:
        multi_ids, single_ids = classify_dataset(fh)
    if multi_turn and single_ids:
        raise DatasetError(
            "evaluation.interactionMode=MultiTurn requires every case to be a multi-turn case "
            "(type 'multiTurn' with 'turns'); this case looks single-turn",
            case_id=single_ids[0], field_path="type")
    if not multi_turn and multi_ids:
        raise DatasetError(
            "record has multi-turn fields ('type'/'turns') but the EvalSuite uses interactionMode=SingleTurn; "
            "multi-turn cases need \"type\": \"multiTurn\" and spec.evaluation.interactionMode: MultiTurn "
            "(the {\"type\": \"policy\"} header is multi-turn only as well)",
            case_id=multi_ids[0], field_path="type")


async def main() -> int:
    try:
        cfg = build_runner_config()
        ensure_dir(cfg.work_dir)

        dataset_path = download_dataset(cfg)

        print("parsing dataset", flush=True)
        suite = load_suite_config(cfg.suite_config_path)
        multi_turn = get_interaction_mode(suite) == INTERACTION_MULTI
        guard_dataset_matches_mode(dataset_path, multi_turn)
        if multi_turn:
            run_multi_turn(cfg, suite, dataset_path)
            # Quality failures are expressed through gate_summary.verdict, not the exit code.
            return 0

        cases = parse_dataset_jsonl(dataset_path)
        if not cases:
            raise RuntimeError("dataset is empty")
        print(f"dataset has {len(cases)} single-turn cases", flush=True)

        print(f"checking judge LLM {cfg.llm.model} at {cfg.llm.endpoint}", flush=True)
        probe_llm(cfg.llm)  # fail fast on a wrong URL, key or model name, before the agent is called

        baseline = load_optional_baseline(cfg)

        records: List[AgentEvalRecord] = []
        for n, case in enumerate(cases, start=1):
            print(f"calling agent for case {n}/{len(cases)} {case.case_id}", flush=True)
            record = call_agent_endpoint(cfg, case)
            records.append(record)

        print("running evaluator (Phoenix judges)", flush=True)
        adapter = PhoenixAgentAdapter(model=cfg.llm.model, llm=build_phoenix_llm(cfg.llm))
        per_case_scores, deepeval_meta = adapter.score_records(records)

        mark_per_case_pass_fail(cfg, per_case_scores)

        agg = aggregate_scores(per_case_scores)

        threshold_failed, threshold_root_cause, threshold_notes = apply_threshold_policy(
            cfg, agg, unscored_cases(cfg, per_case_scores))

        regression = apply_regression_policy(cfg, agg, baseline)

        gate = build_gate_summary(
            cfg=cfg,
            agg=agg,
            threshold_failed=threshold_failed,
            threshold_root_cause=threshold_root_cause,
            threshold_notes=threshold_notes,
            regression=regression,
        )

        print(f"verdict: {gate.verdict}", flush=True)
        publish_details_jsonl(cfg, records, per_case_scores)
        publish_scores_json(cfg, agg, regression, per_case_scores, deepeval_meta)
        publish_gate_summary(cfg, gate)

        # Technical execution completed successfully.
        # Quality failure is represented by gate.verdict=FAIL, not by process exit code.
        return 0

    except Exception as e:
        try:
            cfg = build_runner_config(parse_suite=False)

            gate = GateSummary(
                schemaVersion="evalrun.gate_summary/v1",
                evaluationType="agent",
                verdict="FAIL",
                summary=f"Execution failure: {str(e)}",
                rootCause={
                    # dataset/config problems get their own stage so the cause is obvious in EvalRun.status
                    "stage": ("Dataset" if isinstance(e, DatasetError)
                              else "Configuration" if isinstance(e, ConfigError) else "Execution"),
                    "details": (str(e) if isinstance(e, (DatasetError, ConfigError, AgentResponseError))
                                else traceback.format_exc()[-3000:]),
                    **({"caseId": e.case_id}
                       if isinstance(e, (DatasetError, AgentResponseError)) and e.case_id else {}),
                },
                artifacts={
                    "gateSummaryUri": artifact_uri(cfg, cfg.gate_summary_key),
                    "scoresUri": artifact_uri(cfg, cfg.scores_key),
                    "detailsUri": artifact_uri(cfg, cfg.details_key),
                },
            )
            publish_gate_summary(cfg, gate)

        except Exception as publish_error:  # report it; the original error is printed below
            print(f"agent runner could not publish the FAIL gate summary: {publish_error!r}", file=sys.stderr)

        print("agent runner failed:", str(e), file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))