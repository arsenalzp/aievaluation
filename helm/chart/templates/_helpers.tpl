{{/*
Expand the name of the chart.
*/}}
{{- define "ai-eval.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Create a default fully qualified app name.
We truncate at 63 chars because some Kubernetes name fields are limited to this (by the DNS naming spec).
If release name contains chart name it will be used as a full name.
*/}}
{{- define "ai-eval.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{/*
Namespace for generated references.
Always uses the Helm release namespace.
*/}}
{{- define "ai-eval.namespaceName" -}}
{{- .Release.Namespace }}
{{- end }}

{{/*
Resource name with proper truncation for Kubernetes 63-character limit.
Takes a dict with:
  - .suffix: Resource name suffix (e.g., "metrics", "webhook")
  - .context: Template context (root context with .Values, .Release, etc.)
Dynamically calculates safe truncation to ensure total name length <= 63 chars.
*/}}
{{- define "ai-eval.resourceName" -}}
{{- $fullname := include "ai-eval.fullname" .context }}
{{- $suffix := .suffix }}
{{- $maxLen := sub 62 (len $suffix) | int }}
{{- if gt (len $fullname) $maxLen }}
{{- printf "%s-%s" (trunc $maxLen $fullname | trimSuffix "-") $suffix | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" $fullname $suffix | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}

{{/*
Gate script shared by the Argo Rollouts, Tekton and OpenShift Pipelines integrations.
Takes a dict with .cli ("kubectl" or "oc"). All parameters arrive as environment variables (never substituted into
the script text): EVALRUN_NAME, EVALSUITE_NAME, TARGET_ENDPOINT, SUMMARY_BUCKET, GIT_SHA, LLM_MODEL, LLM_EMBEDDER,
LLM_URL, LLM_API_KEY_SECRET, LLM_API_KEY_KEY, FAIL_ON_WARN, GATE_TIMEOUT_SECONDS.
Exit 0: verdict PASS (or WARN with fail-on-warn=false). Exit 1: anything else.
*/}}
{{- define "ai-eval.gateScript" -}}
#!/bin/sh
set -eu
CLI={{ .cli }}

fail() { echo "ERROR: $*" >&2; exit 1; }
require() { [ -n "$2" ] || fail "parameter '$1' is required"; }
# Values are written into double-quoted YAML scalars: reject what would break the manifest.
single_line() {
  case "$2" in *'"'*|*'\'*) fail "parameter '$1' must not contain '\"' or '\\'" ;; esac
  case "$2" in *"
"*) fail "parameter '$1' must be a single line" ;; esac
}

EVALRUN_NAME=${EVALRUN_NAME:-}; EVALSUITE_NAME=${EVALSUITE_NAME:-}; TARGET_ENDPOINT=${TARGET_ENDPOINT:-}
SUMMARY_BUCKET=${SUMMARY_BUCKET:-}; GIT_SHA=${GIT_SHA:-unknown}
LLM_MODEL=${LLM_MODEL:-}; LLM_EMBEDDER=${LLM_EMBEDDER:-}; LLM_URL=${LLM_URL:-}
LLM_API_KEY_SECRET=${LLM_API_KEY_SECRET:-}; LLM_API_KEY_KEY=${LLM_API_KEY_KEY:-apiKey}
FAIL_ON_WARN=${FAIL_ON_WARN:-false}; GATE_TIMEOUT_SECONDS=${GATE_TIMEOUT_SECONDS:-1500}

require evalrun-name "$EVALRUN_NAME"
require evalsuite-name "$EVALSUITE_NAME"
require target-endpoint "$TARGET_ENDPOINT"
require summary-bucket "$SUMMARY_BUCKET"
single_line evalrun-name "$EVALRUN_NAME"; single_line evalsuite-name "$EVALSUITE_NAME"
single_line target-endpoint "$TARGET_ENDPOINT"; single_line summary-bucket "$SUMMARY_BUCKET"; single_line git-sha "$GIT_SHA"
single_line llm-model "$LLM_MODEL"; single_line llm-embedder "$LLM_EMBEDDER"; single_line llm-url "$LLM_URL"
single_line llm-api-key-secret "$LLM_API_KEY_SECRET"; single_line llm-api-key-key "$LLM_API_KEY_KEY"
case "$FAIL_ON_WARN" in true|false) ;; *) fail "parameter 'fail-on-warn' must be true or false, got '$FAIL_ON_WARN'" ;; esac
case "$GATE_TIMEOUT_SECONDS" in ''|*[!0-9]*) fail "gate timeout must be a number of seconds, got '$GATE_TIMEOUT_SECONDS'" ;; esac

# spec.llm (judge LLM): rendered only with llm-model. The controller decides whether the suite needs it
# (EvalRun stays PENDING with condition LLMInvalid otherwise); these checks only catch inconsistent parameters early.
if [ -z "$LLM_MODEL" ]; then
  if [ -n "$LLM_EMBEDDER$LLM_URL$LLM_API_KEY_SECRET" ]; then
    fail "llm-embedder, llm-url and llm-api-key-secret need llm-model"
  fi
elif [ -z "$LLM_URL" ] && [ -z "$LLM_API_KEY_SECRET" ]; then
  fail "llm-api-key-secret is required unless llm-url points at a server without authentication"
fi

MANIFEST="apiVersion: ai.evaluation.io/v1alpha1
kind: EvalRun
metadata:
  name: \"$EVALRUN_NAME\"
spec:
  suiteRef:
    name: \"$EVALSUITE_NAME\"
  targetEndpoint: \"$TARGET_ENDPOINT\"
  summaryBucket: \"$SUMMARY_BUCKET\"
  revision:
    gitSHA: \"$GIT_SHA\""
if [ -n "$LLM_MODEL" ]; then
  MANIFEST="$MANIFEST
  llm:
    provider: openai
    model: \"$LLM_MODEL\""
  if [ -n "$LLM_EMBEDDER" ]; then
    MANIFEST="$MANIFEST
    embedder: \"$LLM_EMBEDDER\""
  fi
  if [ -n "$LLM_URL" ]; then
    MANIFEST="$MANIFEST
    url: \"$LLM_URL\""
  fi
  if [ -n "$LLM_API_KEY_SECRET" ]; then
    MANIFEST="$MANIFEST
    apiKeySecretRef:
      name: \"$LLM_API_KEY_SECRET\"
      key: \"$LLM_API_KEY_KEY\""
  fi
fi

echo "Applying EvalRun/$EVALRUN_NAME (suite $EVALSUITE_NAME, gitSHA $GIT_SHA)..."
GEN=$(printf '%s\n' "$MANIFEST" | $CLI apply -f - -o jsonpath='{.metadata.generation}')
[ -n "$GEN" ] || fail "could not read metadata.generation of EvalRun/$EVALRUN_NAME after apply"
echo "Applied generation $GEN; waiting up to ${GATE_TIMEOUT_SECONDS}s for its result..."

report() {
  echo "rootCause: $($CLI get evalrun "$EVALRUN_NAME" -o jsonpath='{.status.rootCause}' 2>/dev/null || true)"
  echo "artifacts: $($CLI get evalrun "$EVALRUN_NAME" -o jsonpath='{.status.artifacts}' 2>/dev/null || true)"
}

JP='{.metadata.generation}{"|"}{.status.observedGeneration}{"|"}{.status.phase}{"|"}{.status.verdict}{"|"}{.status.summary}'
ELAPSED=0
LAST=""
while [ "$ELAPSED" -lt "$GATE_TIMEOUT_SECONDS" ]; do
  if STATE=$($CLI get evalrun "$EVALRUN_NAME" -o jsonpath="$JP" 2>&1); then
    IFS='|' read -r CUR OBS PHASE VERDICT SUMMARY <<EOF
$STATE
EOF
    # Someone re-applied the same EvalRun with another spec: its status no longer belongs to this step.
    if [ -n "$CUR" ] && [ "$CUR" != "$GEN" ]; then
      fail "EvalRun/$EVALRUN_NAME was re-applied (generation $CUR, this step applied $GEN): superseded"
    fi
    LINE="observedGeneration=${OBS:-0}/$GEN phase=${PHASE:-PENDING} verdict=${VERDICT:-NONE} summary=${SUMMARY:-}"
  else
    LINE="cannot read EvalRun/$EVALRUN_NAME, retrying: $STATE"
    OBS=""; PHASE=""; VERDICT=""
  fi
  if [ "$LINE" != "$LAST" ]; then echo "[${ELAPSED}s] $LINE"; LAST=$LINE; fi

  # A status of an earlier generation is stale: only the applied generation counts.
  if [ "${OBS:-0}" = "$GEN" ]; then
    case "$PHASE" in
      COMPLETED)
        case "$VERDICT" in
          PASS) echo "EvalRun verdict: PASS"; exit 0 ;;
          WARN)
            report
            if [ "$FAIL_ON_WARN" = "true" ]; then fail "EvalRun verdict: WARN (fail-on-warn=true)"; fi
            echo "WARNING: EvalRun verdict is WARN (fail-on-warn=false): the gate passes, review the warnings above"
            exit 0 ;;
          FAIL) report; fail "EvalRun verdict: FAIL" ;;
          *) report; fail "EvalRun is COMPLETED with an unknown verdict '$VERDICT'" ;;
        esac ;;
      FAILED) report; fail "EvalRun execution failed" ;;
      PENDING)
        # The controller evaluated this generation and a configuration error blocks it (no Job is created): fail now
        # instead of waiting for the timeout. PendingConditionTypes in internal/controller/evalrun_controller.go minus
        # SuiteNotFound / EvalDatasetNotFound: those resources may still be created, so keep waiting for them.
        BLOCKED=$($CLI get evalrun "$EVALRUN_NAME" -o jsonpath='{range .status.conditions[?(@.status=="True")]}{.type}{"|"}{.message}{"\n"}{end}' 2>/dev/null || true)
        while IFS='|' read -r CTYPE CMSG; do
          case "$CTYPE" in
            SuiteRefMissing|DatasetRefMissing|DatasetObjectKeyMissing|SuiteInvalid|LLMInvalid)
              fail "EvalRun/$EVALRUN_NAME is blocked ($CTYPE): $CMSG" ;;
          esac
        done <<EOF
$BLOCKED
EOF
        ;;
    esac
  fi
  sleep 10
  ELAPSED=$((ELAPSED + 10))
done

echo "conditions:"
$CLI get evalrun "$EVALRUN_NAME" -o jsonpath='{range .status.conditions[*]}  {.type}={.status} {.reason}: {.message}{"\n"}{end}' 2>/dev/null || true
report
fail "EvalRun/$EVALRUN_NAME timed out after ${GATE_TIMEOUT_SECONDS}s (last state: $LAST)"
{{- end }}

{{/*
Tekton Task (tekton.dev/v1) running the gate script; used by the Tekton and OpenShift Pipelines integrations.
Takes a dict with .values (the integration's values), .cli, .component, .annotations, .context (root context).
Parameters reach the script through env, never through $(params.*) inside the script text.
*/}}
{{- define "ai-eval.gateTask" -}}
apiVersion: tekton.dev/v1
kind: Task
metadata:
  name: {{ .values.taskName | default "evalrun-ai-gate" }}
  namespace: {{ .context.Release.Namespace }}
  {{- with .annotations }}
  annotations:
    {{- toYaml . | nindent 4 }}
  {{- end }}
  labels:
    app.kubernetes.io/name: evalrun-operator
    app.kubernetes.io/component: {{ .component }}
    app.kubernetes.io/managed-by: Helm
spec:
  description: Creates (or re-applies) an EvalRun and fails unless its verdict is PASS (or WARN with fail-on-warn=false).
  params:
    - name: evalrun-name
      type: string
      description: Name of the EvalRun (unique per evaluated revision; re-applying an unchanged EvalRun returns its previous result).
    - name: evalsuite-name
      type: string
      description: Name of the EvalSuite.
    - name: target-endpoint
      type: string
      description: URL of the RAG or agent endpoint.
    - name: summary-bucket
      type: string
      description: Bucket for the run artifacts (EvalRun.spec.summaryBucket).
    - name: git-sha
      type: string
      default: "unknown"
    - name: llm-model
      type: string
      default: ""
      description: Judge model (EvalRun.spec.llm.model). Empty for suites without an LLM judge.
    - name: llm-embedder
      type: string
      default: ""
      description: Embedding model, RAG suites only.
    - name: llm-url
      type: string
      default: ""
      description: Base URL of an OpenAI-compatible server; empty for the public OpenAI API.
    - name: llm-api-key-secret
      type: string
      default: ""
      description: Secret with the judge API key; may be empty only together with llm-url.
    - name: llm-api-key-key
      type: string
      default: "apiKey"
    - name: fail-on-warn
      type: string
      default: "false"
      description: "true: a WARN verdict fails the step."
  steps:
    - name: trigger-and-wait
      image: {{ .values.image }}
      timeout: {{ printf "%ds" (add (int .values.timeoutSeconds) 120) }}
      env:
        - name: EVALRUN_NAME
          value: $(params.evalrun-name)
        - name: EVALSUITE_NAME
          value: $(params.evalsuite-name)
        - name: TARGET_ENDPOINT
          value: $(params.target-endpoint)
        - name: SUMMARY_BUCKET
          value: $(params.summary-bucket)
        - name: GIT_SHA
          value: $(params.git-sha)
        - name: LLM_MODEL
          value: $(params.llm-model)
        - name: LLM_EMBEDDER
          value: $(params.llm-embedder)
        - name: LLM_URL
          value: $(params.llm-url)
        - name: LLM_API_KEY_SECRET
          value: $(params.llm-api-key-secret)
        - name: LLM_API_KEY_KEY
          value: $(params.llm-api-key-key)
        - name: FAIL_ON_WARN
          value: $(params.fail-on-warn)
        - name: GATE_TIMEOUT_SECONDS
          value: {{ .values.timeoutSeconds | quote }}
      script: |
        {{- include "ai-eval.gateScript" (dict "cli" .cli) | nindent 8 }}
{{- end }}
