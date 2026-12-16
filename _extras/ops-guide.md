---
layout: extra
title: "The Ops Universe: DevOps, MLOps, LLMOps and AgentOps"
order: 23
description: "The long version of the ops chapter: the Ops family tree, DevOps, MLOps, LLMOps, AgentOps, and the practices, tools and numbers behind each."
---

# The "Ops" Universe: DevOps → MLOps → LLMOps → AgentOps (and every other Ops)

A companion to §10 that goes deeper than the chapter: the whole operations stack from the bottom up - what DevOps already does, what data and models add, what LLMs add, and what autonomy adds on top - with the practices, the tooling, the failure modes and the numbers.

> **On fast-moving facts:** version numbers, acquisitions and project statuses come from December 2026 sources and are marked *verify* where they may have changed. Concepts, patterns, code and rules of thumb are stable.

---

## Table of contents

- [Part 1 — The Ops family tree and a catalogue of every Ops](#part-1--the-ops-family-tree-and-a-catalogue-of-every-ops)
- [Part 2 — DevOps in depth](#part-2--devops-in-depth)
- [Part 3 — DevSecOps, GitOps, SRE, Platform Engineering, FinOps](#part-3--devsecops-gitops-sre-platform-engineering-finops)
- [Part 4 — DataOps and MLOps in depth](#part-4--dataops-and-mlops-in-depth)
- [Part 5 — LLMOps in depth](#part-5--llmops-in-depth)
- [Part 6 — AgentOps in depth](#part-6--agentops-in-depth)
- [Part 7 — AIOps and the long tail of other Ops](#part-7--aiops-and-the-long-tail-of-other-ops)
- [Part 8 — Putting it all together: one system, every Ops](#part-8--putting-it-all-together-one-system-every-ops)
- [Part 9 — Side-by-side comparison tables](#part-9--side-by-side-comparison-tables)
- [Part 10 — Questions and answers](#part-10--questions-and-answers)
- [Part 11 — Quick reference: formulas, commands, checklist](#part-11--quick-reference-formulas-commands-checklist)

---

# Part 1 — The Ops family tree and a catalogue of every Ops

## 1.1 The family tree (layers)

```
                      ┌─────────────────────────────────────────────┐
   Governance layer   │  AI governance / compliance / risk (ModelOps)│
                      ├─────────────────────────────────────────────┤
   Autonomy layer     │  AgentOps   agents, tools, state, actions    │
                      ├─────────────────────────────────────────────┤
   Generative layer   │  LLMOps     prompts, RAG, guardrails, tokens │
                      ├─────────────────────────────────────────────┤
   Model layer        │  MLOps      data→train→registry→serve→drift  │
                      ├─────────────────────────────────────────────┤
   Data layer         │  DataOps    pipelines, quality, lineage      │
                      ├─────────────────────────────────────────────┤
   Delivery layer     │  DevOps     CI/CD, IaC, containers, K8s      │
                      │  + DevSecOps, GitOps, SRE, Platform Eng,     │
                      │    FinOps (cost)                             │
                      ├─────────────────────────────────────────────┤
   Operations layer   │  AIOps (AI *for* IT operations)              │
                      │  watches all the layers above                │
                      └─────────────────────────────────────────────┘
```

Why this matters: a claim that "LLMOps is just MLOps with a new name" sounds shallow; one who says "LLMOps inherits MLOps' pipelines and monitoring but adds new operational objects (prompts, retrieval configs, eval sets, guardrails) and new cost and safety problems" sounds senior.

## 1.2 A critical terminology trap: AIOps has two meanings

- **Meaning 1 (the original, still the most common):** **AIOps = Artificial Intelligence *for* IT Operations.** Using ML to detect anomalies, correlate alerts, find root cause, predict outages and automate remediation. It *consumes* telemetry. Tools: Dynatrace, Datadog Watchdog, BigPanda, Moogsoft, PagerDuty AIOps, ServiceNow, Splunk ITSI, Elastic ML.
- **Meaning 2 (some 2026 writers):** an umbrella "AI operations layer" covering governance and reliability across MLOps, LLMOps and AgentOps.

**What to do:** state both meanings - "AIOps usually means AI for IT operations; some vendors now use it as an umbrella term" - and clarify which one the team means. Asking is a strength, not a weakness.

## 1.3 Catalogue: every Ops in the family

| Ops | Expands to / means | What it manages | Key problems it solves | Typical tools | One-line summary |
|---|---|---|---|---|---|
| **DevOps** | Development + Operations | Build, test, release, run software | Slow, risky, siloed delivery | Git, GitHub Actions/GitLab CI/Jenkins, Docker, Kubernetes, Terraform, Prometheus | Culture + automation that shortens the path from commit to reliable production |
| **DevSecOps** | DevOps + Security | Security inside the pipeline | Late-found vulnerabilities, supply-chain risk | SAST/DAST/SCA, Trivy, Snyk, Sigstore/cosign, OPA/Kyverno, Vault | "Shift left": automate security checks and policy at every stage |
| **GitOps** | Git as source of truth | Declarative infra/app state reconciled from Git | Config drift, manual changes, poor audit | Argo CD, Flux | Desired state in Git; an in-cluster controller continuously reconciles reality to it |
| **SRE** | Site Reliability Engineering | Reliability as an engineering discipline | Unreliable services; ops toil | Prometheus, Grafana, PagerDuty, SLO tooling | Apply software engineering to operations using SLOs, error budgets, toil reduction |
| **Platform Engineering** | Internal developer platform (IDP) | Self-service golden paths for developers | Cognitive load; inconsistent tooling | Backstage, Crossplane, Argo, Terraform | Treat the platform as a product for internal developers |
| **DevEx** | Developer experience | Friction in dev workflows | Slow feedback, context switching | IDPs, dev containers | Measure and remove friction |
| **CloudOps / InfraOps** | Operating cloud/infra | Cloud resources, networking, availability | Capacity, cost, reliability | Terraform, cloud consoles, Ansible | Running the infrastructure layer |
| **FinOps** | Financial Operations (cloud) | Cloud and AI spend | Unpredictable, unattributed costs | Cloud cost tools, Kubecost/OpenCost, FOCUS data | Engineering + finance + business collaborating on value per dollar |
| **GreenOps** | Sustainable ops | Carbon and energy | Emissions of compute | Carbon-aware scheduling, Cloud Carbon Footprint | Optimise for carbon as well as cost |
| **DataOps** | Data + Ops | Data pipelines and data quality | Broken, untrusted, undocumented data | Airflow, dbt, Dagster, Great Expectations, Kafka, lakehouse | DevOps principles applied to data pipelines |
| **MLOps** | Machine Learning Ops | Model lifecycle (data → train → deploy → monitor) | Models that work in notebooks but fail or drift in production | MLflow, Kubeflow, SageMaker, Vertex AI, DVC, Feast, KServe | Reproducible, automated, monitored ML delivery |
| **ModelOps** | Model operations at enterprise scale | Governance of all decision models (ML, rules, LLMs) | Risk, compliance, inventory | Enterprise platforms (SAS, Domino, etc.) | MLOps plus governance and risk for every model in the enterprise |
| **LLMOps** (a.k.a. **GenAIOps / FMOps**) | LLM Ops | LLM applications: prompts, RAG, fine-tuning, serving, evals, guardrails | Cost per token, hallucination, safety, non-deterministic quality | Langfuse, LangSmith, Phoenix, vLLM, KServe, LiteLLM, Guardrails | MLOps extended for foundation models and open-ended outputs |
| **PromptOps** | Prompt operations | Prompt versions, tests, rollout | Silent prompt regressions | Prompt registries, eval harnesses | Treat prompts like code: version, test, review, canary |
| **RAGOps** | Retrieval operations | Indexes, embeddings, freshness, retrieval quality | Stale, wrong or unauthorised retrieval | Vector DBs, pipelines, RAGAS | Operating the retrieval layer as a data product |
| **AgentOps** | Agent Ops | Autonomous, tool-using, multi-step agents | Non-determinism, unbounded cost, risky actions, no audit | OTel, Langfuse, LangSmith, Phoenix, Temporal, policy engines | The lifecycle management, observability and governance of agents in production |
| **AIOps** | AI for IT Ops (usually) | IT operations signals | Alert noise, slow RCA | Dynatrace, Datadog, BigPanda | ML applied to operating infrastructure |
| **SecOps / MLSecOps / LLMSecOps** | Security operations for AI | Threats to ML/LLM/agents | Poisoning, injection, model theft | Red-teaming, guardrails, scanning | Securing the model and agent supply chain and runtime |
| **ChatOps** | Ops in chat | Running ops from Slack/Teams | Slow, opaque operations | Slack bots, agents | Collaborative, auditable ops actions in chat (now often agent-driven) |
| **EdgeOps / TinyMLOps** | Edge deployment | Models on devices | Bandwidth, latency, updates | Edge runtimes, OTA | MLOps with intermittent connectivity and constrained hardware |
| **ComplianceOps / AI governance** | Compliance | Evidence, audits, policy | Regulation (EU AI Act, ISO 42001, NIST AI RMF) | GRC tooling, model cards | Continuous, automated compliance evidence |
| **NoOps / Serverless ops** | Minimal ops | Managed platforms | Operating overhead | Serverless, PaaS | Aspirational; someone still owns reliability |
| **BizDevOps** | Business + Dev + Ops | Business alignment | Misaligned priorities | OKRs, value streams | Tie delivery to business outcomes |

> If asked "what other Ops are there?", answer in layers: *delivery* (DevOps, DevSecOps, GitOps, SRE, Platform, FinOps), *data/model* (DataOps, MLOps, ModelOps), *generative* (LLMOps, PromptOps, RAGOps), *autonomy* (AgentOps), *operations* (AIOps), *security and governance* (SecOps, ComplianceOps). That one sentence shows structure.

## 1.4 What each Ops adds: the "new thing that can go wrong"

| Ops | Artifact it ships | New failure it must handle |
|---|---|---|
| DevOps | Deterministic code and config | Bad deploys, config drift, outages |
| DataOps | Datasets and pipelines | Silent data quality failures, schema changes, broken lineage |
| MLOps | Trained models | **Drift** (data and concept), training/serving skew, irreproducible training, stale models |
| LLMOps | Prompts, retrieval, adapters, model endpoints | **Hallucination, prompt regressions, token cost explosions, safety violations, GPU inference bottlenecks** |
| AgentOps | Autonomous behaviour (model + prompt + tools + memory + harness) | **Non-deterministic trajectories, side-effecting actions, runaway loops, unbounded spend, injection, missing audit trail** |

---

# Part 2 — DevOps in depth

## 2.1 What DevOps is

DevOps is a **culture and set of practices** that unifies development and operations to deliver software **faster, safer and more reliably**, built on automation, fast feedback, and shared ownership (the team that builds a service also runs it).

**CALMS framework** (a classic way to structure an answer):
- **C**ulture: shared ownership, blameless learning.
- **A**utomation: CI/CD, IaC, tests, provisioning.
- **L**ean: small batches, limit work in progress, eliminate waste.
- **M**easurement: DORA metrics, SLOs, telemetry.
- **S**haring: knowledge, tooling, postmortems.

**Three Ways** (from *The Phoenix Project*): flow (left to right), feedback (right to left), continual learning and experimentation.

## 2.2 The delivery pipeline

```
Plan → Code → Build → Test → Release → Deploy → Operate → Monitor → (feedback) → Plan
```

### Continuous Integration (CI)
Merge small changes to the mainline frequently; every change triggers an automated **build + test**. Goals: find integration problems early, keep main always releasable.
- Fast unit tests first, then integration, then slower suites. Cache dependencies. Fail fast.
- **Trunk-based development** (short-lived branches, feature flags) correlates with high performance; long-lived branches create merge pain.

### Continuous Delivery vs Continuous Deployment
- **Continuous Delivery:** every change that passes the pipeline *can* be released at the push of a button; a human approves production.
- **Continuous Deployment:** every passing change is released to production automatically.

### Pipeline stages and gates
1. **Commit stage:** lint, unit tests, static analysis, secret scan, dependency scan.
2. **Build:** compile, create an **immutable artifact** (container image) once; promote the *same* artifact through environments ("build once, deploy many").
3. **Package and sign:** image tag by digest, SBOM, signature (cosign), provenance attestation.
4. **Test environments:** integration, contract, end-to-end, performance, security (DAST).
5. **Release:** progressive delivery to production with automated verification.
6. **Post-deploy:** smoke tests, SLO checks, automated rollback.

### Example: GitHub Actions pipeline (build, test, scan, push, sign)

```yaml
name: ci
on:
  push: { branches: [main] }
  pull_request:

permissions:
  contents: read
  id-token: write        # OIDC for keyless signing / cloud auth (no long-lived secrets)
  packages: write

jobs:
  build-test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12", cache: pip }
      - run: pip install -r requirements.txt
      - run: ruff check . && pytest -q --maxfail=1
      - name: Secret scan
        uses: gitleaks/gitleaks-action@v2

  image:
    needs: build-test
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: docker/setup-buildx-action@v3
      - uses: docker/login-action@v3
        with: { registry: ghcr.io, username: ${{ github.actor }}, password: ${{ secrets.GITHUB_TOKEN }} }
      - id: build
        uses: docker/build-push-action@v6
        with:
          push: true
          tags: ghcr.io/acme/app:${{ github.sha }}
          provenance: true
          sbom: true
      - name: Vulnerability scan
        uses: aquasecurity/trivy-action@master
        with: { image-ref: "ghcr.io/acme/app:${{ github.sha }}", severity: "CRITICAL,HIGH", exit-code: "1" }
      - uses: sigstore/cosign-installer@v3
      - run: cosign sign --yes ghcr.io/acme/app@${{ steps.build.outputs.digest }}
```
Points to make: **OIDC instead of stored cloud keys**, **immutable digest**, **SBOM + provenance + signature**, **fail on critical vulnerabilities**, **tag by commit SHA** not `latest`.

## 2.3 Infrastructure as Code (IaC)

Define infrastructure in versioned, reviewable, testable code; no manual changes ("ClickOps").

| Tool | Style | Notes |
|---|---|---|
| **Terraform / OpenTofu** | Declarative, provider-based, state file | OpenTofu is the Linux Foundation fork created after HashiCorp's 2023 licence change ⚠️ verify current status of both |
| **Pulumi** | General-purpose languages (Python, TS, Go) | Loops/abstractions are native |
| **Ansible** | Procedural/idempotent config management over SSH | Good for host configuration |
| **Crossplane** | Kubernetes-native, control-plane approach (cloud resources as K8s CRDs) | Pairs with GitOps and platform engineering |
| **CloudFormation / Bicep / CDK** | Cloud-native IaC | Vendor-specific |
| **Helm / Kustomize** | Kubernetes manifest templating / overlays | Package and customise manifests |

**Key IaC practices:** remote state with locking and encryption; separate state per environment/blast radius; modules for reuse; `plan` reviewed in PR; policy checks (OPA/Conftest, Sentinel, Checkov); drift detection; never commit secrets; small, composable stacks.

```hcl
# Terraform: a GPU node pool (illustrative)
resource "google_container_node_pool" "gpu" {
  name       = "gpu-l4"
  cluster    = google_container_cluster.main.name
  node_count = 0
  autoscaling { min_node_count = 0  max_node_count = 8 }
  node_config {
    machine_type = "g2-standard-8"
    guest_accelerator { type = "nvidia-l4" count = 1 }
    taint { key = "nvidia.com/gpu" value = "present" effect = "NO_SCHEDULE" }
    labels = { workload = "inference" }
  }
}
```

## 2.4 Containers and Kubernetes (the essentials)

- **Containers:** process isolation via Linux namespaces and cgroups; images are layered, immutable. Practices: small base images, multi-stage builds, non-root user, read-only filesystem, pinned digests.
- **Kubernetes core objects:** Pod, Deployment, StatefulSet, DaemonSet, Job/CronJob, Service, Ingress / **Gateway API**, ConfigMap, Secret, PV/PVC, Namespace, ServiceAccount, RBAC, NetworkPolicy, HPA/VPA, PodDisruptionBudget, ResourceQuota/LimitRange.
- **Control plane:** API server, etcd, scheduler, controller manager; node: kubelet, container runtime, kube-proxy/CNI.
- **Reliability knobs:** readiness/liveness/startup probes, requests/limits (QoS classes), topology spread, anti-affinity, PDBs, graceful termination (preStop, terminationGracePeriodSeconds), rolling update surge/unavailable.
- **Service mesh (Istio):** mTLS, traffic management (VirtualService/DestinationRule), authorisation policies, telemetry. **Ambient mode** (sidecar-less, ztunnel + waypoint proxies) is the newer data-plane option, GA since Istio 1.24 ⚠️ verify.
- **Operators/CRDs:** extend the API; reconcile loops (the pattern behind KServe, Argo, cert-manager, and most AI platforms).

```yaml
apiVersion: apps/v1
kind: Deployment
metadata: { name: api }
spec:
  replicas: 3
  strategy: { type: RollingUpdate, rollingUpdate: { maxSurge: 1, maxUnavailable: 0 } }
  selector: { matchLabels: { app: api } }
  template:
    metadata: { labels: { app: api } }
    spec:
      securityContext: { runAsNonRoot: true, seccompProfile: { type: RuntimeDefault } }
      containers:
        - name: api
          image: ghcr.io/acme/app@sha256:abc123...      # pin by digest
          resources:
            requests: { cpu: 250m, memory: 256Mi }
            limits:   { memory: 512Mi }
          readinessProbe: { httpGet: { path: /ready, port: 8080 }, periodSeconds: 5 }
          livenessProbe:  { httpGet: { path: /live,  port: 8080 }, periodSeconds: 10 }
          securityContext: { allowPrivilegeEscalation: false, readOnlyRootFilesystem: true,
                             capabilities: { drop: ["ALL"] } }
```

## 2.5 Deployment strategies (know the trade-offs cold)

| Strategy | How | Pros | Cons | Use when |
|---|---|---|---|---|
| **Recreate** | Stop old, start new | Simple | Downtime | Dev/batch |
| **Rolling** | Replace pods gradually | No downtime, default | Two versions live; slow rollback | Most services |
| **Blue-green** | Two full environments; switch traffic | Instant rollback, clean cutover | Double capacity; DB migration care | Risky releases |
| **Canary** | Send a small % of traffic to the new version, watch metrics, ramp | Limits blast radius; real-traffic validation | Needs good metrics and traffic splitting | Most production changes |
| **Shadow / mirror** | Copy traffic to the new version, discard responses | Zero user risk | Needs duplicate capacity; side effects must be disabled | **Models and prompts** (very relevant to AI) |
| **A/B test** | Split by user cohort to compare business metrics | Measures impact | Statistical care | Product experiments |
| **Feature flags** | Decouple deploy from release | Instant kill, gradual rollout | Flag debt | Everything |

**Progressive delivery tools:** Argo Rollouts, Flagger (with Istio/Gateway API/Nginx), LaunchDarkly/Unleash/OpenFeature. Automated analysis steps query Prometheus and abort on SLO violation.

```yaml
# Argo Rollouts canary with automated analysis (sketch)
apiVersion: argoproj.io/v1alpha1
kind: Rollout
metadata: { name: api }
spec:
  strategy:
    canary:
      steps:
        - setWeight: 5
        - pause: { duration: 5m }
        - analysis: { templates: [{ templateName: error-rate-and-latency }] }
        - setWeight: 25
        - pause: { duration: 10m }
        - setWeight: 50
```

**Database changes:** use expand/contract (backward-compatible) migrations so old and new code can run together; decouple schema deploys from code deploys.

## 2.6 Observability and monitoring

**Monitoring** reports *that* something is wrong (known unknowns); **observability** answers *why* (unknown unknowns) from the data a system emits.

**Three pillars (+ one):**
- **Metrics** (Prometheus; RED for services: Rate, Errors, Duration; USE for resources: Utilisation, Saturation, Errors; the "four golden signals": latency, traffic, errors, saturation).
- **Logs** (structured JSON; Loki, Elasticsearch/OpenSearch).
- **Traces** (distributed tracing; Tempo, Jaeger).
- **Profiles** (continuous profiling; Pyroscope), and increasingly **events**.

**OpenTelemetry (OTel):** vendor-neutral instrumentation and the **Collector** (receive → process → export). Context propagation (W3C `traceparent`) ties services together. It is the common foundation for infra, LLM and agent telemetry (see Parts 5 and 6).

**Alerting principles:** alert on **symptoms (user impact)**, not causes; every alert actionable with a runbook; page only for urgent, user-affecting issues; tickets for the rest; avoid alert fatigue; use **multi-window burn-rate** alerts for SLOs.

## 2.7 SLIs, SLOs, error budgets (SRE vocabulary)

- **SLI:** a measured indicator (e.g. proportion of requests under 300 ms and non-5xx).
- **SLO:** a target for the SLI over a window (e.g. 99.9% over 30 days).
- **SLA:** a contractual commitment with penalties (looser than the SLO).
- **Error budget:** `1 − SLO`. For 99.9% over 30 days: 0.1% × 43,200 min ≈ **43.2 minutes** of allowed unreliability. Budget remaining gates risk: plenty → ship faster; exhausted → freeze features and fix reliability.

**Burn-rate alerting (Google SRE workbook pattern):** burn rate = how fast the budget is consumed relative to the allowed rate. Burn rate 1 = the budget is exhausted exactly at the end of the window.
- Page: **14.4× over 1 hour** (confirm with the 5-minute window) ⇒ consumes 2% of a 30-day budget in an hour.
- Page: **6× over 6 hours** ⇒ 5% of budget.
- Ticket: **1× over 3 days** ⇒ 10%.

```yaml
# Prometheus multi-window burn-rate alert for a 99.9% availability SLO (sketch)
groups:
- name: slo-api
  rules:
  - alert: ErrorBudgetBurnFast
    expr: |
      (sum(rate(http_requests_total{job="api",code=~"5.."}[1h])) / sum(rate(http_requests_total{job="api"}[1h])) > (14.4 * 0.001))
      and
      (sum(rate(http_requests_total{job="api",code=~"5.."}[5m])) / sum(rate(http_requests_total{job="api"}[5m])) > (14.4 * 0.001))
    for: 2m
    labels: { severity: page }
    annotations: { summary: "Burning 2% of monthly error budget per hour", runbook: "https://runbooks/api-5xx" }
```

## 2.8 Incident management and postmortems

Roles: incident commander, communications lead, operations/subject-matter lead, scribe. Flow: detect → triage and declare severity → mitigate first (rollback, flag off, scale, failover), diagnose second → communicate → resolve → **blameless postmortem** (timeline, impact, contributing factors, what went well/poorly, action items with owners). Track **MTTD, MTTA, MTTR** (DORA now calls recovery "failed deployment recovery time"). Use game days and chaos engineering (Chaos Mesh, Litmus, Gremlin) to rehearse.

## 2.9 DORA metrics (updated; frequently asked)

DORA (DevOps Research and Assessment, Google Cloud) measures software delivery performance with **five metrics**, in two groups:

| Group | Metric | Meaning |
|---|---|---|
| **Throughput** | **Change lead time** | Time from commit to production |
| | **Deployment frequency** | How often deployments reach production |
| **Instability** | **Change fail rate** | % of deployments causing a failure needing remediation |
| | **Failed deployment recovery time** (formerly MTTR) | Time to restore after a failed deployment |
| | **Deployment rework rate** | % of unplanned deployments made to fix a recent change (added in 2024) |

**What DORA's recent research says:**
- **2025 DORA report ("State of AI-assisted Software Development"):** ~5,000 respondents; **AI adoption ~90%** of developers; **AI is an amplifier**: it magnifies the strengths of high-performing teams and the dysfunctions of struggling ones; AI adoption was associated with **higher throughput but also higher delivery instability**; introduced the **DORA AI Capabilities Model** and **seven team archetypes**; ~**90% of organisations have adopted at least one internal platform**, and a *high-quality platform* correlates with realising AI value; about 30% of developers trust AI output "a little" or "not at all". Message: **"AI will not fix broken engineering systems."**
- **DORA ROI of AI-assisted Software Development (Jan 2026)** gives a framework to turn delivery metrics into financial impact, including an **"instability tax."**
- Vendor data (Faros AI 2026, ~22,000 developers) reported the probability of a production incident per merged change **more than tripled** in AI-heavy teams ⚠️ *vendor report; quote carefully*. The theme: faster code generation moves the bottleneck to **review, verification, testing and operations**.

**Implication:** AI-generated change volume raises the importance of CI quality gates, progressive delivery, observability and fast rollback, i.e. exactly DevOps and AgentOps.

---

# Part 3 — DevSecOps, GitOps, SRE, Platform Engineering, FinOps

## 3.1 DevSecOps: security in the pipeline

**Shift left** (find issues early) and **shift right** (runtime protection and detection).

| Stage | Control | Tools |
|---|---|---|
| Code | Pre-commit secret scanning, IDE linting | gitleaks, trufflehog |
| Commit/PR | **SAST** (static code analysis), **SCA** (dependency vulnerabilities and licences) | Semgrep, CodeQL, Snyk, Dependabot/Renovate |
| Build | **SBOM** (SPDX or CycloneDX), reproducible builds, base-image scanning | Syft, Trivy, Grype |
| Artifact | **Signing and provenance** (Sigstore/cosign, in-toto attestations), **SLSA** levels | cosign, SLSA framework |
| Deploy | **Admission control / policy as code** (only signed images, no privileged pods, required labels) | OPA Gatekeeper, **Kyverno**, ValidatingAdmissionPolicy |
| Test | **DAST**, IaC scanning, container hardening checks | OWASP ZAP, Checkov, kube-bench |
| Runtime | Runtime threat detection, network policy, mTLS, least-privilege RBAC | Falco, Tetragon, Cilium, Istio |
| Secrets | Central secret store, short-lived credentials, workload identity | Vault, External Secrets Operator, SOPS, cloud KMS, SPIFFE/SPIRE |

**Supply-chain security** is the 2020s headline: SolarWinds, Log4Shell, xz backdoor. Key ideas: know what is shipped (SBOM), prove where it came from (provenance, **SLSA** levels), verify at deploy (signature check in admission), minimise dependencies, pin by digest, rotate credentials, use OIDC rather than long-lived tokens.

**Kyverno policy (sketch): block unsigned or latest-tag images**
```yaml
apiVersion: kyverno.io/v1
kind: ClusterPolicy
metadata: { name: require-signed-pinned-images }
spec:
  validationFailureAction: Enforce
  rules:
    - name: no-latest
      match: { any: [{ resources: { kinds: [Pod] } }] }
      validate:
        message: "Use immutable tags or digests, not :latest."
        pattern: { spec: { containers: [{ image: "!*:latest" }] } }
```
(For signature verification use Kyverno `verifyImages` or Sigstore policy-controller.)

**AI twist:** the supply chain now also includes **model weights, datasets, prompts, MCP servers and agent skills**. Treat them as artifacts to scan, pin, sign and allow-list (covered in Parts 5 and 6).

## 3.2 GitOps

**Definition:** the desired state of the system is **declared in Git**; an automated agent in the environment **continuously reconciles** actual state to match. Four principles (OpenGitOps): declarative, versioned and immutable, pulled automatically, continuously reconciled.

**Push vs pull:**
- **Push (traditional CD):** the CI server holds cluster credentials and runs `kubectl apply`. Larger attack surface; no continuous drift correction.
- **Pull (GitOps):** a controller *inside* the cluster (Argo CD or Flux) pulls from Git and applies. The cluster does not expose credentials to CI; drift is detected and healed.

**Benefits:** audit trail (git log), easy rollback (`git revert`), consistent environments, disaster recovery (re-point a new cluster at the repo), PR-based review for infra changes.

**Argo CD vs Flux:** Argo CD has a rich UI, ApplicationSets (generate many apps from templates/clusters), app-of-apps, sync waves and hooks. Flux is a set of composable controllers (GitRepository, Kustomization, HelmRelease, image automation), very Kubernetes-native.

```yaml
apiVersion: argoproj.io/v1alpha1
kind: Application
metadata: { name: api-prod, namespace: argocd }
spec:
  project: default
  source:
    repoURL: https://github.com/acme/platform-config
    targetRevision: main
    path: apps/api/overlays/prod
  destination: { server: https://kubernetes.default.svc, namespace: api }
  syncPolicy:
    automated: { prune: true, selfHeal: true }     # self-heal reverts manual drift
    syncOptions: [CreateNamespace=true]
```

**Repo structure:** separate **app code repo** (CI builds image) from **config repo** (desired state). CI updates the image digest in the config repo via PR (or Argo CD Image Updater / Flux image automation). Environments via overlays (Kustomize) or values files (Helm).

**Secrets in GitOps:** never plain secrets in Git. Use Sealed Secrets, SOPS-encrypted files, or External Secrets Operator pulling from Vault/cloud secret managers.

**GitOps for AI:** model versions, prompt versions, agent configs, tool allow-lists and guardrail policies are all **config in Git**, with the same PR review and rollout. This is the cleanest way to give LLM/agent changes an audit trail.

## 3.3 SRE (Site Reliability Engineering)

Origin: Google. SRE treats operations as a software problem: the work is automated rather than staffed.

Core practices:
- **SLOs and error budgets** (Part 2.7) to balance velocity and reliability.
- **Toil reduction:** manual, repetitive, automatable, no enduring value. Keep toil under ~50% of an SRE's time; automate the rest.
- **Capacity planning, load testing, graceful degradation, load shedding, backpressure, circuit breakers, retries with exponential backoff and jitter, timeouts, bulkheads.**
- **Incident response and blameless postmortems.**
- **Release engineering** and progressive delivery.
- **On-call health:** sustainable rotations, runbooks, escalation policies.

**SRE vs DevOps:** DevOps is a philosophy of collaboration and automation; SRE is a concrete implementation with prescriptive practices (SLOs, error budgets). "class SRE implements interface DevOps."

**Reliability patterns to name:** redundancy across zones, health checks, idempotency, dead-letter queues, **saga pattern** for distributed transactions, rate limiting, cache stampede protection (request coalescing), graceful shutdown.

## 3.4 Platform Engineering

Build an **Internal Developer Platform (IDP)** that gives developers **self-service, paved "golden paths"** (templates for a new service with CI, deploy, observability, security baked in), reducing cognitive load. Treat it as a **product** with users (internal developers), a roadmap, and feedback.

Typical components: **developer portal** (Backstage), service catalogue, scaffolder templates, CI/CD, GitOps, IaC (Terraform/Crossplane), secrets, observability, policy, cost visibility.

Why it matters now: the 2025 DORA findings (about 90% of organisations have a platform, and platform quality correlates with AI value) and because **AI workloads need paved paths too** (GPU quotas, model serving templates, eval pipelines, agent runtime templates). A strong 2026 answer: *"The AI platform is an extension of the internal developer platform, not a separate silo."*

## 3.5 FinOps (cloud and AI cost)

**FinOps** is a cultural practice where engineering, finance and business share accountability for cloud spend, to maximise **business value per dollar**. Lifecycle: **Inform** (visibility, allocation, showback/chargeback, tagging) → **Optimise** (rightsizing, commitments, spot/preemptible, scheduling, storage tiers) → **Operate** (governance, policies, continuous improvement). **FOCUS** (FinOps Open Cost and Usage Specification) normalises billing data across providers.

Kubernetes cost: **OpenCost/Kubecost** allocate spend by namespace/label; set requests properly (over-requesting is the top waste), use cluster autoscaler/Karpenter, spot nodes for fault-tolerant jobs, scale-to-zero for idle.

**FinOps for AI (growing fast):**
- **GPU cost** dominates; utilisation is the lever (batching, quantisation, right-sized GPU type, multi-tenant sharing via MIG/time-slicing, scale-to-zero for sporadic endpoints, spot for training with checkpointing).
- **Token economics:** cost per request = input tokens × price + output tokens × price (+ cached-input discounts, + reasoning tokens). Agents multiply this by number of steps.
- **Unit economics:** track **cost per successful task** or per resolved ticket, not just monthly spend.
- **Levers:** prompt caching, model routing (small model for easy tasks), context trimming, semantic caching, batch APIs for offline work, quotas and budgets per team, anomaly alerts on spend.

---

# Part 4 — DataOps and MLOps in depth

## 4.1 DataOps

**Definition:** applying DevOps and lean/agile principles to data pipelines to deliver **trustworthy data faster**.

Practices: version-controlled pipeline code (dbt, SQL, Spark), **automated data tests** (schema, nullness, uniqueness, ranges, referential integrity, freshness, volume anomalies), **data contracts** between producers and consumers, **lineage** (OpenLineage, Marquez, Unity Catalog, DataHub), orchestrated pipelines (Airflow, Dagster, Prefect), environments (dev/stage/prod data), **data observability** (Monte Carlo, Great Expectations, Soda), catalogue and governance, PII handling and access control.

**Why it is the foundation of MLOps:** a model is only as good as its data; most "model failures" are data failures (schema change, late data, distribution shift, label leakage).

## 4.2 What is MLOps?

**MLOps** applies DevOps principles to the **machine learning lifecycle** so models are **reproducibly built, reliably deployed, continuously monitored and safely updated**. The unique complication: **ML systems = code + data + model**, and performance **degrades as the world changes** even if code does not.

> Google's classic observation: only a small fraction of an ML system is ML code; the rest is data collection, verification, feature extraction, serving, monitoring, resource management and configuration. ("Hidden Technical Debt in Machine Learning Systems.")

### How ML differs from classic software (a favourite question)
| Aspect | Traditional software | ML systems |
|---|---|---|
| Behaviour defined by | Code | Code + **data** + hyperparameters + randomness |
| Testing | Deterministic unit/integration tests | Statistical evaluation; data and model validation |
| Failure mode | Crash, exception, wrong output | **Silent degradation** (drift), bias, skew |
| Versioning | Code | Code + data + features + model + config + environment |
| Deployment unit | Binary/container | Model artifact + feature pipeline + serving code |
| Reproducibility | Easy | Hard without disciplined tracking |
| Rollback | Previous version | Previous model *and* matching features/data schema |

## 4.3 The MLOps lifecycle

```
Business problem → Data collection → Data validation → Feature engineering
   → Training/experimentation → Evaluation/validation → Model registry
   → Packaging → Deployment (batch/online/streaming/edge)
   → Monitoring (data, model, system, business) → Retraining trigger → (loop)
```

### Stage by stage
1. **Problem framing and success metrics:** tie model metrics (AUC, F1, RMSE) to business metrics (conversion, fraud loss). Define baseline and cost of errors.
2. **Data management:** ingestion, validation (Great Expectations, TFDV, Pandera), labelling, splits that avoid leakage (time-based splits for temporal data), **data versioning** (DVC, lakeFS, Delta Lake/Iceberg time travel).
3. **Feature engineering and the feature store:** a **feature store** (Feast, Tecton, Vertex/SageMaker feature stores, Databricks) provides one definition of each feature for **both training (offline store)** and **serving (online store)**, preventing **training/serving skew** and enabling point-in-time-correct joins.
4. **Experiment tracking:** log parameters, metrics, code version, data version, environment, artifacts (MLflow, Weights & Biases, Neptune, Comet). Reproducibility = same code + data + config + seed + environment ⇒ same result (within tolerance).
5. **Training pipelines:** orchestrated, parameterised, idempotent steps (Kubeflow Pipelines, Argo Workflows, Airflow, Metaflow, ZenML, Vertex Pipelines, SageMaker Pipelines). Hyperparameter tuning (Optuna, Ray Tune). Distributed training (PyTorch DDP/FSDP, DeepSpeed, Ray, Kubeflow Trainer / TrainJob). Checkpointing for fault tolerance.
6. **Model evaluation and validation gates:** metrics on holdout, per-slice performance (fairness, rare segments), robustness tests, comparison to champion model, latency and size budgets, explainability (SHAP). A **promotion gate** decides if the candidate may proceed.
7. **Model registry:** versioned models with metadata, lineage to data and code, stage/aliases (staging, production), approvals, model cards. (MLflow Model Registry, SageMaker Model Registry, Vertex Model Registry.)
8. **Deployment patterns:**
   - **Batch inference:** scheduled scoring writes results to a store. Simplest; fine when latency is not critical.
   - **Online (real-time) inference:** REST/gRPC service with p95 latency SLOs (KServe, Seldon, BentoML, Triton, TorchServe, SageMaker endpoints).
   - **Streaming:** model embedded in a stream processor (Flink, Kafka Streams).
   - **Edge/on-device:** quantised models, OTA updates.
   - **Rollout:** shadow → canary → A/B, with automatic rollback; **champion/challenger**.
9. **Monitoring (four layers):**
   - *System:* latency, throughput, errors, GPU/CPU/memory.
   - *Data:* **data drift** (input distribution changes), schema violations, missing values, feature freshness.
   - *Model:* **concept drift** (relationship between inputs and target changes), prediction distribution shifts, accuracy when labels arrive (often delayed).
   - *Business:* the KPI the model is meant to move.
10. **Retraining:** triggers by schedule, drift thresholds, performance drop, or new data volume; automated pipeline with human-approved promotion for high-risk models (**continuous training, CT**).

## 4.4 Maturity levels (Google's MLOps levels; commonly cited)

| Level | Description |
|---|---|
| **0 — Manual** | Notebooks, manual handoff to engineers; rare releases; no monitoring |
| **1 — ML pipeline automation** | Automated training pipeline, **continuous training**, feature store, model registry; the *pipeline* is what gets deployed |
| **2 — CI/CD pipeline automation** | Automated build/test/deploy of the *pipeline itself* and models; fast experimentation to production |

## 4.5 Drift: types, detection, and response (frequent deep-dive)

| Type | Definition | Example | Detection |
|---|---|---|---|
| **Data (covariate) drift** | P(X) changes | Customer age mix shifts after a marketing campaign | PSI, KS test, Jensen–Shannon, Wasserstein distance per feature |
| **Concept drift** | P(Y\|X) changes | Fraud patterns evolve; same features now mean something else | Performance on labelled data; error monitoring; proxy metrics |
| **Label (prior) drift** | P(Y) changes | Fraud rate rises | Label distribution monitoring |
| **Prediction drift** | Output distribution changes | Scores skew high | Monitor output histograms |
| **Training/serving skew** | Feature computed differently offline vs online | Different null handling | Log served features, compare with training stats; feature store |
| **Upstream data change** | Schema/units change | Currency units switch | Data contracts, schema tests |

**Population Stability Index (PSI):** compare a reference (training) distribution with a current one using bins.
`PSI = Σ (current_i − ref_i) × ln(current_i / ref_i)`
Rule of thumb: **< 0.1** stable; **0.1–0.25** moderate shift, investigate; **> 0.25** significant shift.

```python
import numpy as np

def psi(reference, current, bins=10, eps=1e-6):
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, eps, None), np.clip(cur, eps, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))

# Alert if psi(train_feature, last_7d_feature) > 0.25
```
Also: **Kolmogorov–Smirnov** two-sample test for continuous features; **chi-squared** for categorical. Tools: **Evidently, WhyLabs/whylogs, Arize, Fiddler, NannyML** (estimates performance without labels).

**Response playbook:** confirm it is real (not a pipeline bug) → localise (which features/segments) → mitigate (fallback model, rule, rollback) → retrain on fresh data with validation → update monitors → write a postmortem.

## 4.6 Tooling landscape (know categories and one or two names each)

| Category | Tools |
|---|---|
| Experiment tracking / registry | MLflow, Weights & Biases, Neptune, Comet |
| Orchestration / pipelines | Kubeflow Pipelines, Argo Workflows, Airflow, Dagster, Prefect, Metaflow, ZenML, Flyte |
| Data/feature | DVC, lakeFS, Delta/Iceberg, Feast, Tecton |
| Serving | KServe, Seldon Core, BentoML, NVIDIA Triton, TorchServe, Ray Serve, SageMaker/Vertex/Azure ML endpoints |
| Monitoring | Evidently, WhyLabs, Arize, Fiddler, Prometheus/Grafana |
| Managed platforms | SageMaker, Vertex AI, Azure ML, Databricks (MLflow + Unity Catalog) |
| Compute | Kueue (queues/quotas), KubeRay, Kubeflow Trainer, Volcano, NVIDIA GPU Operator |
| Testing/validation | Great Expectations, Deepchecks, Pandera, TFDV |

## 4.7 Code snippets

**MLflow: track, register and promote**
```python
import mlflow, mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

mlflow.set_experiment("churn")
with mlflow.start_run() as run:
    params = {"n_estimators": 300, "max_depth": 12}
    model = RandomForestClassifier(**params).fit(X_train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    mlflow.log_params(params)
    mlflow.log_metric("auc", auc)
    mlflow.log_param("data_version", "dvc:3f9a1c")          # tie to data version
    mlflow.sklearn.log_model(model, "model", registered_model_name="churn")

# Promotion gate in CI: compare to champion, then move the alias
client = mlflow.MlflowClient()
# if auc > champion_auc + 0.005 and p95_latency_ms < 50: client.set_registered_model_alias("churn", "champion", new_version)
```

**KServe InferenceService (predictive model)**
```yaml
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata: { name: churn }
spec:
  predictor:
    minReplicas: 1
    maxReplicas: 10
    canaryTrafficPercent: 10          # send 10% to the latest revision
    model:
      modelFormat: { name: sklearn }
      storageUri: s3://models/churn/v7
```

**Kubeflow/Argo-style pipeline shape (conceptual):**
```
ingest → validate_data → build_features → train → evaluate → [gate: beats champion?]
       → register → deploy_shadow → compare_live → promote_canary → monitor
```

## 4.8 Testing ML systems
1. **Data tests:** schema, distribution, freshness, leakage checks.
2. **Unit tests** for feature code and transformation logic.
3. **Model tests:** minimum performance thresholds; **slice** performance; invariance (changing irrelevant attributes does not change output); directional expectation (more income → not lower credit score); regression tests against a golden set.
4. **Pipeline tests:** end-to-end on small data; idempotency.
5. **Serving tests:** contract tests, load tests, latency under concurrency, graceful failure with missing features.
6. **Online:** shadow, canary, A/B with guardrail metrics.

## 4.9 Governance and responsible ML
Model cards and datasheets; lineage (which data and code produced which model); approval workflows for high-risk models; bias/fairness checks (demographic parity, equalised odds, with caution about trade-offs); explainability; audit logs; privacy (PII minimisation, differential privacy in some cases, right to deletion implications for training data); regulatory mapping (EU AI Act risk tiers, NIST AI RMF, ISO/IEC 42001, sector rules such as model risk management SR 11-7 in banking).

## 4.10 Training infrastructure on Kubernetes
- **GPU scheduling:** NVIDIA GPU Operator and device plugin; node pools with taints; **MIG** or time-slicing for sharing; **Dynamic Resource Allocation (DRA)** for flexible device claims (graduating in recent Kubernetes versions ⚠️ verify GA status).
- **Queues and fairness:** **Kueue** for quotas, fair sharing, gang admission; Volcano for batch scheduling.
- **Distributed jobs:** Kubeflow Trainer (TrainJob), KubeRay, PyTorchJob; **gang scheduling** is required (all workers or none).
- **Fault tolerance:** frequent **checkpointing** to object storage; restart on spot preemption; elastic training.
- **Storage:** fast shared storage or caching for datasets; avoid re-downloading terabytes per job.
- **Networking:** RDMA/InfiniBand or high-bandwidth fabrics for multi-node training; topology-aware placement.
- **Cost:** spot instances for training with checkpoints; scale-to-zero node pools; right-sized GPUs.

---

# Part 5 — LLMOps in depth

## 5.1 Definition and what is new vs MLOps

**LLMOps** (also **GenAIOps** or **FMOps**, foundation-model ops) is the set of practices for **developing, deploying, evaluating, monitoring and governing applications built on large language models**. It inherits MLOps (pipelines, registries, monitoring, CI/CD) and adds operational objects and problems that classical ML never had.

| New in LLMOps | Why it is different |
|---|---|
| **Prompts are first-class artifacts** | A prompt change can alter behaviour as much as a code change, with no compiler error. Need versioning, review, tests, rollout. |
| **Retrieval configuration (RAG)** | Chunking, embedding model, index, retriever settings, rerankers are tunable and can silently degrade quality. |
| **Open-ended outputs** | No single label to compare. Evaluation needs rubrics, LLM judges, human review and task-specific checks. |
| **Token-based cost** | Cost scales with tokens and steps; a verbose prompt or a longer answer is a direct bill increase. |
| **Latency profile** | Time to first token vs per-token speed; streaming; long prompts are expensive (prefill). |
| **Safety and misuse** | Hallucination, toxicity, PII leakage, prompt injection, jailbreaks need guardrails and red-teaming. |
| **Model choice and drift in a third-party API** | Hosted models are updated or deprecated by the provider; behaviour can shift without any change on the caller's side. Pin versions, run regression evals. |
| **Fine-tuning ops** | Parameter-efficient adapters (LoRA), dataset curation, preference tuning, adapter serving. |
| **GPU inference engineering** | Self-hosting means KV-cache management, batching, quantisation, multi-GPU parallelism. |
| **Feedback loops** | Thumbs up/down, edits, escalations become evaluation and fine-tuning data. |

## 5.2 The LLMOps lifecycle

```
Use-case & success criteria
   → Model selection (hosted API vs open-weights)
   → Prompt/system design  ──┐
   → RAG (data → chunk → embed → index → retrieve → rerank) │
   → Tools/agents (if needed)                                │  iterate against evals
   → Fine-tuning (only if prompts/RAG insufficient)        ──┘
   → Offline evaluation + red-teaming (gate)
   → Deployment (gateway, serving, guardrails, caching)
   → Online monitoring (quality, safety, cost, latency, drift)
   → Feedback → new eval cases / data → loop
```

**Decision ladder (cheapest first):** prompt engineering → add retrieval → structured outputs/tools → few-shot examples → fine-tune a small model → distil → train/continue-pretrain (rare). Most production value comes from the first three rungs plus rigorous evals.

## 5.3 Prompt management ("PromptOps")

- Store prompts in **version control** or a prompt registry (Langfuse, LangSmith, PromptLayer, Humanloop-style tools, or plain Git). Each prompt has an **id, version, template variables, model/parameters, owner, linked eval results**.
- **Separate prompts from code** where non-engineers iterate, but keep **review and tests** the same.
- **Environments and aliases:** `prod`, `staging` labels pointing to specific versions; rollback by moving the alias.
- **CI for prompts:** every change runs the eval suite; block merge if a key metric drops (see 5.4).
- **Prompt injection hygiene:** clear delimiting of untrusted content, least privilege tool access; do not treat prompt secrecy as security.
- **Canary prompts:** route a small share of traffic to a new prompt version and compare live metrics (user feedback, task success, cost, latency).

```yaml
# prompts/support_triage.yaml  (kept in Git)
id: support_triage
version: 14
model: claude-sonnet-5-5          # ⚠️ pin exact version string used in evals
params: { temperature: 0.2, max_tokens: 600 }
owner: support-ai-team
template: |
  You triage customer messages. Output JSON matching the schema.
  Only use the provided policy excerpts. If unsure, set "needs_human": true.
  <policy>{{policy_excerpts}}</policy>
  <message>{{customer_message}}</message>
eval_suite: evals/support_triage.jsonl
min_scores: { accuracy: 0.92, json_valid: 1.0, unsafe_rate_max: 0.0 }
```

## 5.4 Evaluation in LLMOps (the centre of gravity)

**The one thing to remember: evals are the unit tests of LLM applications. No evals, no safe change.**

| Layer | What to evaluate | Methods |
|---|---|---|
| **Component** | Prompt output correctness, classifiers/routers, extractors, retrievers, rerankers | Labelled datasets, exact/regex/JSON-schema checks, F1, retrieval recall@k |
| **RAG** | Faithfulness (grounded in context), answer relevance, context precision/recall, citation accuracy | RAGAS-style metrics, LLM-as-judge with rubrics, human spot checks |
| **End-to-end** | Task success, helpfulness, tone, policy adherence | Golden sets, pairwise comparison, human review |
| **Safety** | Toxicity, PII leakage, jailbreak and injection success, bias | Red-team suites, classifiers, adversarial prompts |
| **Non-functional** | Latency (TTFT, tokens/s), cost per request, error rate, refusal rate | Load and cost tests |

**Dataset sources:** real production traces (best), expert-written cases, synthetic generation (validate it), adversarial cases, **regression cases from every incident**. Keep a held-out set; watch for leakage into few-shot examples or fine-tuning data.

**When to use LLM-as-judge:** fuzzy qualities (helpfulness, tone). Mitigate bias with rubrics, reference answers, order-swapped pairwise comparisons, multiple judges, and **calibrate against human labels**. Use deterministic checks wherever possible.

**CI gate for LLM changes (concept):**
```python
# ci_eval.py: fail the build on regression versus the production baseline
import json, sys
from my_evals import run_suite       # returns dict of metric -> float

candidate = run_suite("evals/support_triage.jsonl", prompt_version="15")
baseline  = json.load(open("baselines/support_triage_prod.json"))

failures = []
if candidate["accuracy"] < baseline["accuracy"] - 0.01:        failures.append("accuracy regression")
if candidate["json_valid"] < 1.0:                              failures.append("invalid JSON")
if candidate["unsafe_rate"] > 0.0:                             failures.append("safety violation")
if candidate["cost_per_task"] > baseline["cost_per_task"] * 1.2: failures.append("cost +20%")
if candidate["p95_latency_s"] > baseline["p95_latency_s"] * 1.2: failures.append("latency +20%")

if failures:
    print("BLOCKED:", failures); sys.exit(1)
print("PASS")
```

**Provider-side model drift:** hosted model aliases (like "latest") can change. Pin dated versions, run a **scheduled regression eval** (nightly) against production prompts, and alert on score changes.

## 5.5 RAGOps: operating the retrieval layer

Treat the knowledge pipeline as a **data product with SLOs**.
- **Ingestion pipelines:** idempotent, incremental, with parsing quality checks (OCR/tables), dedup, PII detection, and **ACL propagation** (carry permissions into chunk metadata).
- **Freshness SLO:** e.g. "documents appear in the index within 15 minutes of change"; monitor lag.
- **Embedding versioning:** the embedding model is part of the index; changing it requires **re-embedding everything** and building a **new index version** (blue-green index swap), never mixing models in one index.
- **Index health:** recall tests with canary queries, duplicate rates, orphaned chunks, size growth, latency of ANN search, memory use.
- **Retrieval monitoring:** empty-result rate, average top score, rerank score distributions, citation click-through, "answer not grounded" rate.
- **Security:** enforce **access control at retrieval** (filter by user/group), tenant isolation, audit queries, protect against **vector/embedding weaknesses** (poisoned documents, embedding inversion).
- **Rollout:** shadow the new retriever against production queries; compare recall and judged answer quality before switching.

## 5.6 Guardrails and safety operations

Defence in layers (no single filter is sufficient):
1. **Input:** moderation and policy classifiers, PII detection/redaction, prompt-injection heuristics and classifiers, length and rate limits.
2. **System design:** least-privilege tools, separation of trusted instructions from untrusted data, constrained outputs (JSON schema / grammar), allow-lists.
3. **Output:** schema validation, groundedness checks, toxicity/PII filters, citation verification, "refuse or escalate" paths.
4. **Policy engines and human review** for high-risk actions.
5. **Red-teaming and continuous adversarial testing** (automated attack suites, bug bounties); log and review incidents; add every incident as a regression test.

Tools: Guardrails AI, NVIDIA NeMo Guardrails, Llama Guard and other safety classifiers, provider moderation endpoints, Microsoft Presidio (PII), Lakera/Prompt Armor-style injection detectors, custom policy code.

**OWASP Top 10 for LLM Applications (2025 edition)** (a must-know list):
1. Prompt injection
2. Sensitive information disclosure
3. Supply chain (models, datasets, plugins)
4. Data and model poisoning
5. Improper output handling (e.g., executing or rendering model output unsafely)
6. Excessive agency
7. System prompt leakage
8. Vector and embedding weaknesses
9. Misinformation (hallucination)
10. Unbounded consumption (cost/DoS, "denial of wallet")
(OWASP also publishes agent-specific guidance; see Part 6.)

## 5.6b Fine-tuning operations

**When to fine-tune:** consistent style/format, domain behaviour, latency/cost reduction by distilling into a smaller model, tool-use reliability. **Not** to inject fast-changing facts (use RAG).

**Methods:** SFT (supervised fine-tuning), **LoRA/QLoRA** (train small low-rank adapters on frozen weights: far less memory), preference optimisation (**DPO**, RLHF/RLAIF variants), distillation.

**Ops concerns:**
- **Dataset engineering:** quality over quantity; dedupe, filter, PII removal, licence checks, train/eval split, contamination checks. Version datasets (DVC/lakeFS).
- **Training infra:** GPUs with Kueue quotas, checkpointing, experiment tracking, reproducible configs (Axolotl, TRL, Unsloth, torchtune, LLaMA-Factory).
- **Evaluation before promotion:** compare to the base+prompt baseline on the eval set; check for **regressions in general ability and safety** (catastrophic forgetting).
- **Registry:** adapters and merged models versioned with lineage to data and config.
- **Serving adapters:** vLLM and others support **multi-LoRA serving** (many adapters on one base model, selected per request); llm-d adds **cache-aware LoRA routing** ⚠️ verify.
- **Cost model:** training cost + ongoing hosting vs per-token API cost; break-even analysis.

## 5.7 LLM inference: the engineering core of self-hosted LLMOps

### 5.7.1 How inference works

Two phases:
- **Prefill:** process the whole prompt in parallel; **compute-bound**; determines **TTFT** (time to first token).
- **Decode:** generate one token at a time, each step reading all weights and the **KV cache**; **memory-bandwidth-bound**; determines **TPOT/ITL** (time per output token / inter-token latency).

**KV cache:** stores keys and values of past tokens per layer so they are not recomputed. Size per token:
`KV bytes/token = 2 × layers × kv_heads × head_dim × bytes_per_element`
- Example, a Llama-3-8B-class model (32 layers, 8 KV heads, head_dim 128, fp16): `2 × 32 × 8 × 128 × 2 = 131,072 B = 128 KiB/token` → an **8,192-token** sequence ≈ **1 GiB**; 100 concurrent such sequences ≈ 100 GiB of cache. That is why **concurrency is limited by KV-cache memory, not by weights**.
- Example, GPT-2 small (12 layers, 12 heads, head_dim 64, fp16): `2 × 12 × 12 × 64 × 2 = 36,864 B ≈ 36 KiB/token`.
- **Grouped-query / multi-query attention** shrink the KV cache by reducing kv_heads.

**Weights memory (rule of thumb):** params × bytes per param. 7B at fp16 ≈ 14 GB; at 8-bit ≈ 7 GB; at 4-bit ≈ 3.5–4 GB (plus overhead). A 70B model at fp16 ≈ 140 GB, which needs multiple GPUs.

### 5.7.2 The optimisations to name (with one line each)

| Technique | What it does |
|---|---|
| **Continuous (in-flight) batching** | Add/remove requests from the running batch every step instead of waiting for a whole batch; large throughput gains |
| **PagedAttention (vLLM)** | Manage KV cache in fixed-size blocks like OS virtual-memory pages; removes fragmentation, enables sharing |
| **Prefix caching (vLLM, SGLang RadixAttention)** | Reuse KV cache of shared prompt prefixes (system prompt, few-shot, RAG docs) across requests |
| **Quantisation** | Lower-precision weights/activations/KV cache (FP8, INT8, INT4 via AWQ/GPTQ) to cut memory and raise speed; validate quality with evals |
| **Speculative decoding** | A small draft model proposes tokens; the large model verifies several at once; speeds decode without changing output distribution |
| **Chunked prefill** | Split long prefills so they do not stall decode for others |
| **Tensor / pipeline / expert / data parallelism** | Split a model across GPUs (TP within a node; PP across nodes; EP for mixture-of-experts) |
| **Disaggregated prefill/decode** | Run prefill and decode on separate pools tuned for compute vs bandwidth; transfer KV cache between them |
| **FlashAttention** | IO-aware attention kernel; faster and lower memory |
| **KV-cache offload / tiering** | Spill cache to CPU RAM or NVMe to serve more concurrent contexts |

### 5.7.3 Serving metrics (what goes on a dashboard)
- **TTFT** (time to first token), **TPOT/ITL**, **end-to-end latency**, **tokens/s** (per request and aggregate throughput), **requests/s**, **queue depth/time in queue**, **concurrent running sequences**, **KV-cache utilisation %**, **prefix-cache hit rate**, **batch size**, **GPU utilisation and memory**, **error and timeout rates**, **cost per million tokens**.
- **Goodput:** throughput that meets the latency SLO (e.g. requests whose TTFT < 500 ms and TPOT < 50 ms). Raw throughput can be gamed by sacrificing latency.
- **SLO example:** "p95 TTFT < 800 ms and p95 TPOT < 60 ms at 200 concurrent users for 8k-token prompts."

### 5.7.4 Engines and platforms
- **Engines:** **vLLM** (the default, broadest model support), **SGLang** (strong prefix caching and structured generation), **TensorRT-LLM** and **NVIDIA Dynamo** (NVIDIA-optimised), **Hugging Face TGI**, **llama.cpp/Ollama** (local and CPU/edge), **Triton Inference Server**.
- **Run an OpenAI-compatible server:**
```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --max-model-len 16384 --gpu-memory-utilization 0.90 \
  --enable-prefix-caching --tensor-parallel-size 1
# then: POST /v1/chat/completions (OpenAI-compatible)
```

## 5.8 Running LLM inference on Kubernetes (2026 stack)

**Why a plain Deployment + CPU-based HPA does not work for LLMs:** CPU utilisation is a poor signal (the GPU is the bottleneck); replicas are expensive and slow to start (tens of GB of weights to load); load balancing with round-robin ignores that requests differ wildly in length and that **cache locality matters**; scale decisions must use the **inference server's own queue and concurrency signals**.

**The layered stack (as described in 2026 practitioner write-ups ⚠️ verify exact versions):**

| Layer | Purpose | Options |
|---|---|---|
| **GPU infrastructure** | Expose and manage GPUs | NVIDIA GPU Operator, device plugin, node pools with taints, MIG/time-slicing, **Dynamic Resource Allocation (DRA)** |
| **Node autoscaling** | Add/remove GPU nodes | Karpenter, cluster-autoscaler |
| **Quota and admission** | Fair sharing of scarce GPUs | **Kueue** |
| **Model server (runtime)** | Load weights, batch, manage KV cache | **vLLM**, **SGLang**, TGI, TensorRT-LLM |
| **Serving platform / control plane** | Declarative model deployment, rollouts, canaries, scale-to-zero, OpenAI-compatible API | **KServe** (CNCF incubating since Sept 2025; `LLMInferenceService` introduced for generative serving), **llm-d**, NVIDIA Dynamo, KAITO, Ray Serve |
| **Distributed inference** | Multi-node and cache-aware serving | **llm-d** (CNCF Sandbox, March 2026): LLM-aware router, **prefix-cache-aware routing**, **disaggregated prefill/decode**, wide expert parallelism, KV offloading, SLO-aware autoscaling |
| **Multi-node primitive** | Run one model across pods | **LeaderWorkerSet** (also Ray in some setups; KServe added multi-node without Ray in 0.18 ⚠️ verify) |
| **Routing** | Model-aware load balancing | **Kubernetes Gateway API Inference Extension** (endpoint picker using queue depth, KV-cache use, prefix match, LoRA adapters) |
| **Autoscaling** | Scale replicas on inference signals | **KEDA** or HPA with custom metrics (queue depth, running/waiting requests, KV-cache utilisation), llm-d autoscaler, Knative |

**How the pieces fit, as a mental model:**
> *vLLM/SGLang run the model. KServe or llm-d turn it into a Kubernetes-native, autoscaled, canary-able service. Gateway API Inference Extension routes each request to the best replica. KEDA scales on queue depth. Kueue shares GPUs fairly. Karpenter adds GPU nodes. The GPU Operator and DRA manage devices.*

### A minimal vLLM Deployment with GPU, probes and scale signal (illustrative)
```yaml
apiVersion: apps/v1
kind: Deployment
metadata: { name: llama-8b }
spec:
  replicas: 1
  selector: { matchLabels: { app: llama-8b } }
  template:
    metadata: { labels: { app: llama-8b } }
    spec:
      tolerations: [{ key: nvidia.com/gpu, operator: Exists, effect: NoSchedule }]
      containers:
        - name: vllm
          image: vllm/vllm-openai:<tested-version>         # pin! never :latest
          args: ["--model","/models/llama-3.1-8b-instruct","--max-model-len","16384",
                 "--gpu-memory-utilization","0.90","--enable-prefix-caching"]
          ports: [{ containerPort: 8000 }]
          resources: { limits: { nvidia.com/gpu: 1 } }
          startupProbe:  { httpGet: { path: /health, port: 8000 }, failureThreshold: 120, periodSeconds: 10 }  # slow model load
          readinessProbe:{ httpGet: { path: /health, port: 8000 }, periodSeconds: 5 }
          volumeMounts: [{ name: models, mountPath: /models }]
      volumes: [{ name: models, persistentVolumeClaim: { claimName: model-cache } }]
---
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata: { name: llama-8b }
spec:
  scaleTargetRef: { name: llama-8b }
  minReplicaCount: 1
  maxReplicaCount: 6
  triggers:
    - type: prometheus
      metadata:
        serverAddress: http://prometheus:9090
        query: sum(vllm:num_requests_waiting{app="llama-8b"})     # scale on queue depth
        threshold: "8"
```

### Operational pitfalls to name
- **Cold start:** loading weights takes minutes. Mitigate with a shared model cache (PVC, node-local cache, or model-cache features), pre-pulled images, warm minimum replicas, and by setting a long `startupProbe`.
- **Scale-to-zero trade-off:** saves GPU cost but users wait for cold start; good for internal/batch, risky for interactive.
- **GPU fragmentation and bin-packing:** use Kueue/priorities; consider MIG for small models.
- **Noisy neighbours / multi-tenancy:** per-tenant quotas and priority in the gateway; separate pools for latency-critical vs batch.
- **Version pinning:** engine, CUDA, driver and model versions all affect performance; test upgrades in canary.
- **Upgrade safety:** rolling updates on GPU nodes need spare capacity; PodDisruptionBudgets and surge.
- **Observability:** scrape engine metrics (vLLM exposes Prometheus metrics), DCGM exporter for GPU metrics.
- **Security:** NetworkPolicy for model endpoints; mTLS (Istio); authentication at the gateway; model weights integrity (checksums, signed artifacts).

## 5.9 LLM gateways and routing

A central **LLM gateway** (LiteLLM, Portkey, Kong AI Gateway, Cloudflare AI Gateway, Envoy AI Gateway, cloud gateways, or a home-grown one) provides:
- **Unified API** across providers and self-hosted models (OpenAI-compatible).
- **Routing and fallbacks:** by cost, latency, task type, health; automatic failover on provider errors or rate limits.
- **Rate limits, quotas and budgets** per team/user/key; **cost attribution** tags.
- **Caching:** exact and **semantic caching** (return a stored answer for similar queries; beware staleness and personalisation leaks), plus provider **prompt caching** (reuse of prompt prefix; keep prefixes stable).
- **Central secrets** (provider keys never in apps), **guardrails hooks**, **logging/tracing** to the observability stack, PII redaction.
- **Model aliasing** so apps ask for `fast-chat` and ops can change the backing model.

## 5.10 Observability for LLM apps

**Trace every request as a span tree:** request → retrieval span → rerank span → LLM span(s) → tool spans → guardrail spans. Capture: model, prompt version, params, input/output (redacted), tokens (input/output/cached/reasoning), latency (TTFT, total), cost, errors, user feedback score, retrieved doc ids.

**OpenTelemetry GenAI semantic conventions** (status as of 2026 ⚠️ verify): a standard `gen_ai.*` attribute set (e.g. `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`) and operation spans (chat, embeddings, retrieval, `execute_tool`). They are still marked **experimental/in development**; in June 2026 they moved to a dedicated repository (`semantic-conventions-genai`). Backends such as Datadog, Langfuse, Arize/Phoenix ingest them. Opt in via `OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental`. Industry note: Langfuse was acquired by ClickHouse (Jan 2026) and Cisco announced intent to acquire Galileo (Apr 2026) ⚠️ verify.

**What to monitor (dashboard list):**
| Category | Metrics |
|---|---|
| Quality | LLM-judge scores on sampled traffic, user thumbs-up rate, edit/regeneration rate, escalation-to-human rate, groundedness rate |
| Safety | Guardrail trigger rate, injection detections, PII leak detections, refusal rate |
| Cost | Tokens per request, cost per request/user/task, cache hit rate, spend per team, anomalies |
| Latency | TTFT, TPOT, p50/p95/p99 end-to-end, retrieval latency |
| Reliability | Error/timeouts, provider failover events, rate-limit hits |
| Drift | Query topic distribution shift, embedding drift of inputs, retrieval score drift, judge score drift |
| Retrieval | Empty-result rate, top-k score distribution, citation usage |

**Tools:** Langfuse, LangSmith, Arize Phoenix, W&B Weave, Datadog LLM Observability, Helicone, Braintrust, TruLens, OpenLIT, plus OTel → existing Grafana/Datadog/Honeycomb backends.

## 5.11 Data privacy and compliance for LLM apps
- **Data flow mapping:** what leaves the boundary (prompts to third-party APIs), what is retained by the provider, zero-data-retention options, regional processing.
- **PII handling:** detect and redact before logging and before sending; role-based access to traces (traces contain sensitive prompts).
- **Retention and deletion:** policies for logs, memory stores, vector indexes (support deletion requests by re-indexing or tombstoning).
- **Auditability:** who asked what, which model/prompt version answered, which documents were retrieved.
- **Regulatory mapping:** EU AI Act (risk tiers, transparency, GPAI obligations), NIST AI RMF, ISO/IEC 42001, sector rules (healthcare, finance).

## 5.12 LLMOps CI/CD end to end (a design to draw)

```
PR (prompt, retriever config, tool def, model alias, guardrail rule, code)
  → lint + unit tests
  → offline eval suite (golden set + safety + cost/latency)  ← gate
  → build image, sign, SBOM
  → deploy to staging; replay recent production traffic (shadow)  ← gate
  → canary in production (e.g. 5% → 25% → 100%) with auto-rollback on:
        quality score ↓, safety triggers ↑, p95 latency ↑, cost/request ↑, error rate ↑
  → continuous monitoring + nightly regression eval (catches provider drift)
  → feedback & incidents → new eval cases (loop)
All config in Git (GitOps); every deployed trace carries prompt_version, model_version, retriever_version.
```

---

# Part 6 — AgentOps in depth

## 6.1 Definition

**AgentOps** is the discipline of **building, testing, deploying, observing, governing and improving autonomous, tool-using AI agents in production.** It sits on top of LLMOps (model calls), MLOps (any specialised models) and DevOps (delivery and infrastructure), and adds the concerns of **state, action and governance**.

**Ops agent vs AgentOps (do not confuse):** an *ops agent* is an agent that does operational work (incident triage, ticket handling). *AgentOps* is the discipline that manages and governs **all** agents in production, including those.

## 6.2 Why agents break the earlier Ops (the core argument)

| Property of agents | Consequence for operations |
|---|---|
| **Non-deterministic trajectories** | Same input can produce different step sequences; exact outputs cannot be asserted. Need statistical evals and trace-level analysis. |
| **Multi-step with compounding errors** | A 95%-reliable step repeated 10 times is ~60% reliable end to end. Reliability must be measured (pass^k), not assumed. |
| **Actions with side effects** | Writes, payments, deployments, emails. Need permissions, approvals, idempotency, audit, and rollback of *real-world* effects. |
| **Open-ended cost** | Loops and retries make spend unbounded; sub-agents multiply tokens. Need budgets and kill switches. |
| **Long-running and stateful** | Runs span minutes to hours; must survive crashes and approvals; need checkpointing and durable execution. |
| **Tools and protocols as attack surface** | [Prompt injection]({{ '/extras/paper-gists/' | relative_url }}#echoleak2025) via tool output, MCP supply chain, over-broad credentials. Need security architecture. |
| **Emergent behaviour in multi-agent systems** | Coordination failures, feedback loops, duplicated work. Need topology-level monitoring. |
| **Autonomy ⇒ accountability** | Someone must answer "what did the agent do, why, and who authorised it?" Need audit trails and identity. |

> One-liner: **MLOps monitors predictions. LLMOps monitors generations. AgentOps monitors decisions and actions over time.**

## 6.3 The AgentOps lifecycle

```
Design  → Build → Test & Simulate → Release → Run & Observe → Govern → Improve
  │         │          │               │            │             │         │
 scope,   prompts,   task evals,    canary,     traces, cost,   inventory, feedback →
 risk     tools,     trajectory     shadow,     alerts, kill    identity,  new evals,
 tier,    memory,    checks,        approval    switch,         policy,    tool/prompt
 autonomy harness    sandbox runs,  gates       replay          audit      fixes
 level               red-team
```

### 6.3.1 Design: scope, risk tier, autonomy level
- Define the agent's **job, boundaries and success metrics**.
- Assign a **risk tier** (low: read-only research; medium: drafts and internal writes; high: customer-facing, financial, infrastructure changes). The tier sets required controls (approvals, eval depth, monitoring, review cadence).
- Choose an **autonomy level** per action: *observe only → propose → act with approval → act autonomously within limits → fully autonomous*. Different tools can have different levels in the same agent.

### 6.3.2 Build: what is the "version" of an agent?
An agent release is a **bundle**; version them together and record the bundle id in every trace:

`agent_version = {model + params, system prompt(s), tool set and schemas, MCP server versions, skills, memory/retrieval config, guardrail policies, harness code, permissions}`

Keep the bundle **declarative in Git** (GitOps). A change to any element is a release.

### 6.3.3 Test and simulate
- **Sandboxed environments** with resettable state (test clusters, mock APIs, ephemeral databases, recorded tool responses).
- **Task suites with outcome checks** (final state) plus **trajectory checks** (no forbidden tools, bounded steps, correct tool order where relevant).
- **Reliability testing:** run each task several times; report success rate and **pass^k**, plus cost and steps.
- **Adversarial/red-team tests:** prompt-injection payloads in tool results and documents, tool-poisoning attempts, privilege-escalation attempts, "ignore the policy" user pressure.
- **Simulated users** (τ-bench style) for conversational agents.
- **Chaos for agents:** make tools time out, return errors, return huge outputs, return malformed data; check graceful behaviour. *(You already do this for clusters; the same chaos mindset applies to the tools an agent depends on.)*
- **Regression suites** from every production incident.

### 6.3.4 Release
- **Shadow mode:** run the new agent version on live inputs with side-effecting tools disabled or mocked; compare to the production agent's decisions.
- **Canary by agent version** (small % of tasks or tenants), with automatic rollback on SLO breach.
- **Approval gates** for high-tier changes (security and owner sign-off).
- **Feature flags** to disable specific tools or capabilities instantly without redeploying.

### 6.3.5 Run and observe (the heart of AgentOps)

**Trace model.** OpenTelemetry's GenAI conventions (status ⚠️ experimental) define agent-level spans: `create_agent`, `invoke_agent`, `execute_tool`, and `plan` (and workflow invocation), alongside LLM call and retrieval spans. Typical tree:

```
invoke_agent "k8s-triage"   (task_id, agent_version, user/tenant, risk_tier)
 ├─ plan
 ├─ chat (LLM call)         tokens in/out, model, latency
 ├─ execute_tool kubectl_get   args(redacted), result_size, status, duration
 ├─ chat
 ├─ execute_tool read_logs
 ├─ invoke_agent "reviewer" (sub-agent)
 │    └─ chat ...
 └─ execute_tool propose_fix → human_approval span (approver, decision, latency)
```

**What to measure (AgentOps KPIs):**

| Category | Metrics |
|---|---|
| **Outcome** | Task success rate (verified by end-state checks where possible), escalation rate, human-override rate, rework/edit rate |
| **Reliability** | pass^k on canary tasks, failure-mode breakdown (wrong tool, bad args, loop, context loss, tool outage), retry rate |
| **Process** | Steps per task, tool calls per task, repeated-call rate, loop-detector hits, time to completion |
| **Cost** | Tokens and $ per task (and per *successful* task), by agent version/tool/sub-agent; cache hit rate; spend anomalies |
| **Latency** | End-to-end task time, per-step latency, time waiting for approval |
| **Safety/governance** | Policy violations, denied actions, approval grant/deny rates, injection detections, data-access anomalies, privilege-use outside normal pattern |
| **Tool health** | Per-tool error rate, latency, schema-violation rate; *tool descriptions that correlate with wrong choices* |
| **Quality** | Judge scores on sampled trajectories, user satisfaction |

**Alerts that matter:** runaway loop (steps or tokens exceeds threshold), cost-per-task anomaly, spike in a specific tool's errors, new tool-denial pattern (possible attack or bug), approval backlog, canary success drop, guardrail/injection detections rising, agent acting outside its time window or scope.

### 6.3.6 Guardrails at runtime: the policy layer
Put **policy in code**, outside the model, where it cannot be argued with:
- **Tool allow-lists** per agent and per task; argument validation and constraints (namespaces, amounts, resource types).
- **Risk-based approvals:** auto-allow reads; require human approval for writes above thresholds; two-person approval for the highest tier.
- **Budgets:** max steps, tokens, wall-clock time, spend, and tool-call counts per task and per tenant per day.
- **Rate limits and concurrency limits** per agent.
- **Egress controls** (the "lethal trifecta" mitigation): block uncontrolled outbound network from agents that touch private data and untrusted content.
- **Kill switch:** global and per-agent; checked each step; drains in-flight work safely.
- **Dry-run first:** mutating tools support plan/diff before apply.

```python
# Minimal runtime policy + budget guard (framework-neutral)
from dataclasses import dataclass, field
import time

@dataclass
class Budget:
    max_steps: int = 25
    max_tokens: int = 200_000
    max_seconds: int = 600
    max_cost_usd: float = 2.00
    steps: int = 0; tokens: int = 0; cost: float = 0.0
    start: float = field(default_factory=time.time)

    def charge(self, tokens: int, cost: float):
        self.steps += 1; self.tokens += tokens; self.cost += cost
        if self.steps > self.max_steps:             raise BudgetExceeded("steps")
        if self.tokens > self.max_tokens:           raise BudgetExceeded("tokens")
        if self.cost > self.max_cost_usd:           raise BudgetExceeded("cost")
        if time.time() - self.start > self.max_seconds: raise BudgetExceeded("time")

class BudgetExceeded(Exception): ...

POLICY = {
  "kubectl_get":   {"risk": "read",  "approval": False},
  "read_logs":     {"risk": "read",  "approval": False},
  "scale":         {"risk": "write", "approval": True,  "constraints": {"namespaces": ["staging"], "max_replicas": 10}},
  "delete_pod":    {"risk": "write", "approval": True,  "constraints": {"namespaces": ["staging"]}},
  "apply_manifest":{"risk": "write", "approval": True,  "dry_run_required": True},
}

def authorize(tool, args, kill_switch, approver):
    if kill_switch.is_set():                  return "DENY: kill switch active"
    rule = POLICY.get(tool)
    if not rule:                               return "DENY: tool not allow-listed"
    c = rule.get("constraints", {})
    if "namespaces" in c and args.get("namespace") not in c["namespaces"]:
        return "DENY: namespace not permitted"
    if rule.get("approval") and not approver(tool, args):
        return "DENY: approval not granted"
    return "ALLOW"
```

### 6.3.7 Durable execution and state
Long-running agents need **checkpointing and resumability**:
- **LangGraph checkpointers** (persist graph state per step; pause at interrupts; resume; time-travel).
- **Temporal** (durable workflows: retries, timers, signals for approvals, exactly-once semantics at the workflow level; the agent loop as a workflow, tools as activities).
- **Queues and workers** (SQS/Kafka/Redis streams) with **idempotent** steps and dead-letter queues.
- **State stores:** Postgres/Redis for run state; object storage for large artifacts; **never keep the only copy of state in a pod**.
- **Idempotency keys** on every write tool so retries after a crash do not duplicate side effects.

### 6.3.8 Identity, permissions and secrets for agents
- Give each agent its **own workload identity** (Kubernetes ServiceAccount + OIDC/SPIFFE) with **least privilege and short-lived credentials**.
- Use **on-behalf-of (user-delegated) tokens** so an agent can only do what the requesting user may do (prevents confused-deputy).
- Separate **read-only** and **write** identities; require elevated, time-boxed credentials for writes (just-in-time access).
- Secrets never in prompts or traces; tools fetch them from a vault at call time; redact in logs.
- **MCP specifics:** per-server auth (OAuth 2.1 resource server pattern), allow-list servers, pin versions, review tool descriptions for poisoning; agent identity and security are explicit priorities on the MCP roadmap for 2027.

### 6.3.9 Governance
- **Agent inventory/registry:** every agent has an owner, purpose, risk tier, version, tools, data access, model, and review date. (governance starts with an inventory).
- **Policy as code** (OPA/Cedar/custom engines) for what agents may do; **change control** for agent bundles.
- **Audit trail:** immutable log of prompts (redacted), tool calls, approvals, outputs, and the agent version, retained per policy.
- **Periodic reviews** and re-certification of high-tier agents; incident reviews feed new evals.
- **Regulatory alignment:** EU AI Act (human oversight, logging, transparency, risk management), NIST AI RMF, ISO/IEC 42001; OWASP guidance for agentic applications ⚠️ *verify the latest OWASP agentic list before citing specifics*.

### 6.3.10 Improve: closing the loop
- Mine traces for **failure clusters** (wrong tool, ambiguous descriptions, context overflow); fix **tool descriptions, errors and schemas** first, prompts second, models last.
- Convert incidents and human overrides into **regression evals**.
- Use feedback and successful trajectories for **few-shot examples, skills, or fine-tuning** (with care).
- Re-run evals on every model release; **simplify scaffolding** that compensated for older models.

## 6.4 Agent incident response (runbook thinking)

| Incident | Detection | Immediate mitigation | Root-cause areas | Prevention |
|---|---|---|---|---|
| **Runaway loop / cost spike** | Steps/tokens/cost alert | Kill switch; cancel runs; lower budgets | Missing stop condition, tool returned unhelpful output repeatedly, prompt change | Budgets, loop detection, eval for loops |
| **Wrong destructive action** | Audit alert; user report | Disable tool via flag; revert change; restore from backup | Over-broad permissions, missing approval, ambiguous tool | Least privilege, dry-run, approvals, constrained args |
| **Prompt injection suspected** | Guardrail trigger; unusual tool pattern | Quarantine the source document/server; revoke tokens; disable egress | Untrusted content with privileged tools; lethal trifecta | Architecture changes, content isolation, egress control |
| **Tool/provider outage** | Tool error rate spike | Fail over, degrade gracefully, queue tasks | Dependency risk | Circuit breakers, fallbacks, retries with backoff |
| **Quality regression after release** | Canary success drop | Roll back agent bundle (Git revert) | Prompt/tool/model change | Evals gating, canary, shadow |
| **Provider model changed** | Nightly regression eval | Pin previous version or adjust prompts | Unpinned alias | Pin versions, scheduled evals |
| **Context/memory poisoning** | Odd recalled facts | Purge entries, restore memory snapshot | Unvalidated memory writes | Write policies, provenance, review |

Postmortem template additions for agents: *trajectory timeline, which tool calls were made and why, what the model "believed", which guardrails fired or failed, agent bundle versions, and what new eval or policy prevents recurrence.*

## 6.5 AgentOps maturity model (a good framework to cite)

| Level | Description |
|---|---|
| **0 — Ad hoc** | Prototypes; no tracing; secrets in code; no evals |
| **1 — Observed** | Tracing and cost tracking; basic logs; manual reviews |
| **2 — Evaluated** | Eval suites in CI; versioned agent bundles; sandboxes; budgets and loop limits |
| **3 — Governed** | Registry, risk tiers, policy engine, approvals, workload identity, audit trails, canary/shadow releases |
| **4 — Optimised** | Automated failure clustering, continuous eval on production samples, cost-aware routing, fleet-level SLOs, tested incident playbooks |

## 6.6 AgentOps tool landscape (categories and examples; ⚠️ verify current status)

| Need | Examples |
|---|---|
| Tracing and observability | **OpenTelemetry**, Langfuse, LangSmith, Arize Phoenix, W&B Weave, Datadog LLM/Agent Observability, **AgentOps SDK** (a product named AgentOps), Helicone, Braintrust |
| Evaluation | Braintrust, LangSmith evals, Phoenix evals, promptfoo, DeepEval, RAGAS, Inspect (UK AISI), custom harnesses on τ-bench/Terminal-Bench style tasks |
| Orchestration and durability | LangGraph, Temporal, Microsoft Agent Framework, Google ADK, OpenAI Agents SDK, Claude Agent SDK |
| Guardrails and policy | Guardrails AI, NeMo Guardrails, OPA/Cedar, cloud provider guardrails, custom policy services |
| Sandboxing | gVisor, Firecracker/Kata microVMs, E2B, Modal sandboxes, ephemeral K8s pods |
| Gateway | LiteLLM, Portkey, Kong AI Gateway, Envoy AI Gateway |
| Protocol/registry | MCP Registry, A2A Agent Cards, internal agent catalogue |
| Memory | Mem0, Letta, Zep, LangGraph store |

## 6.7 Instrumenting an agent loop with OpenTelemetry (code)

```python
from opentelemetry import trace
tracer = trace.get_tracer("k8s-triage-agent")

def run_task(goal, agent_version, tenant):
    with tracer.start_as_current_span("invoke_agent") as span:
        span.set_attribute("gen_ai.operation.name", "invoke_agent")
        span.set_attribute("gen_ai.agent.name", "k8s-triage")
        span.set_attribute("gen_ai.agent.version", agent_version)
        span.set_attribute("tenant.id", tenant)
        budget = Budget()
        messages = [{"role": "user", "content": goal}]
        for step in range(budget.max_steps):
            with tracer.start_as_current_span("chat") as s:
                reply = llm(messages, tools)                       # your model call
                s.set_attribute("gen_ai.usage.input_tokens",  reply.usage.input)
                s.set_attribute("gen_ai.usage.output_tokens", reply.usage.output)
                budget.charge(reply.usage.total, reply.usage.cost)
            if not reply.tool_calls:
                span.set_attribute("agent.outcome", "completed")
                return reply.text
            for call in reply.tool_calls:
                with tracer.start_as_current_span("execute_tool") as t:
                    t.set_attribute("gen_ai.tool.name", call.name)
                    verdict = authorize(call.name, call.args, KILL, human_approver)
                    t.set_attribute("policy.verdict", verdict)
                    result = run_tool(call) if verdict == "ALLOW" else verdict
                    t.set_attribute("tool.result_bytes", len(str(result)))
                messages.append(tool_result_message(call, result))
        span.set_attribute("agent.outcome", "step_limit")
```
(Attribute names follow the experimental OTel GenAI conventions; custom attributes such as `agent.outcome` and `policy.verdict` live in a custom namespace.)

## 6.8 Multi-agent and fleet operations
- **Topology visibility:** visualise which agents call which (service-map for agents); trace context must propagate across sub-agent and A2A calls (W3C `traceparent`).
- **Per-agent and per-fleet SLOs:** e.g. "support-triage agent resolves ≥ 70% of Tier-1 tickets without escalation; policy-violation rate = 0; cost ≤ $0.15/ticket".
- **Quotas and fairness** across agents sharing models and GPUs.
- **Interop and contracts:** A2A Agent Cards and MCP tool schemas are **API contracts**: version them, test them, deprecate gracefully (MCP guarantees at least 12 months' notice before removals).
- **Blast-radius limits:** a failing agent must not take down others (bulkheads, separate queues, per-agent circuit breakers).

---

# Part 7 — AIOps and the long tail of other Ops

## 7.1 AIOps (AI for IT Operations)

**What it does:** ingest metrics, logs, traces, events, change data and topology; use ML to:
1. **Reduce noise:** correlate and deduplicate alerts into incidents.
2. **Detect anomalies:** dynamic baselines, seasonality-aware detection (better than static thresholds).
3. **Root-cause analysis:** link symptoms to probable causes using topology and recent changes.
4. **Predict:** capacity exhaustion, failures, SLO burn.
5. **Remediate:** auto-run runbooks; increasingly **LLM/agent-based "SRE agents"** that investigate and propose or execute fixes.

**Components:** telemetry pipeline (OTel Collector) → data lake/time-series store → ML/correlation engine → incident management (PagerDuty/ServiceNow) → automation (runbooks, Argo Workflows, Rundeck, StackStorm).

**Pitfalls:** garbage telemetry gives garbage insight; "black-box" RCA lacks trust; automation without guardrails causes outages; models need tuning per environment; alert quality is still primarily an engineering discipline.

**The 2026 trend:** AIOps products and open-source projects embed **LLM agents** for investigation (querying metrics/logs/traces and Kubernetes via tools or MCP servers). That makes **AgentOps controls (read-only by default, approvals for writes, audit)** essential for AIOps itself. *Your Kubernetes repair agent sits exactly at this intersection.*

**The distinction in one line:** "AIOps uses AI to operate infrastructure; AgentOps operates the AI agents themselves. In a modern stack they meet: an AIOps agent is an agent, so it needs AgentOps."

## 7.2 ModelOps, FMOps, GenAIOps
- **ModelOps:** enterprise-wide operationalisation and governance of **all decision models** (ML, rules, optimisation, LLMs): inventory, risk, approvals, monitoring. More governance-oriented than MLOps.
- **FMOps / GenAIOps:** names (popular in cloud vendor docs) for LLMOps with emphasis on foundation-model selection, customisation and responsible AI. Treat as synonyms with LLMOps unless a team defines them otherwise.

## 7.3 MLSecOps / LLMSecOps / AI security operations
- **Threats:** data poisoning, model backdoors in third-party weights (**pickle deserialisation** risk, use safetensors), model theft/extraction, membership inference, adversarial examples, prompt injection, jailbreaks, supply-chain compromise (models, datasets, plugins, MCP servers).
- **Controls:** scan and sign model artifacts, restrict weight sources, isolate training and serving, secrets management, red-teaming, anomaly detection on inputs, rate limiting against extraction, SBOM-like **AI BOM / ML-BOM** (CycloneDX supports ML-BOM), access control to feature stores and registries, monitoring for abuse.

## 7.4 PromptOps and RAGOps
Covered in 5.3 and 5.5. State clearly they are *sub-disciplines of LLMOps*, not separate worlds.

## 7.5 Data-centric adjacent practices
- **DataOps** (Part 4.1), **data contracts**, **feature ops**, **LabelOps** (annotation workflows and quality), **VectorOps** (vector DB lifecycle: indexing, compaction, backup, re-embedding).

## 7.6 GreenOps and sustainable AI
- Measure energy and carbon per training run and per 1,000 inferences; choose efficient hardware and regions (carbon-aware scheduling), quantise and distil, cache, batch, turn off idle GPUs, right-size models. Often aligned with FinOps savings.

## 7.7 ChatOps, "Agentic Ops" and the human interface
- **ChatOps:** run operations via chat (deploy, rollback, query) with audit and RBAC.
- **Agentic ops:** agents increasingly perform ChatOps actions (triage alerts, open PRs to fix infra, propose runbook steps). Design principle: *propose in chat, approve in chat, audit trail in the ticket and Git.*

## 7.8 EdgeOps / TinyMLOps
Over-the-air model updates with signing and rollback; A/B on-device; telemetry sampling under bandwidth limits; hardware heterogeneity; federated learning in niche cases.

## 7.9 Compliance and AI governance operations
Continuous controls monitoring; automated evidence collection (eval reports, lineage, approvals, access logs); model/agent inventory; impact assessments; incident reporting obligations; documentation (model cards, system cards, data sheets).

## 7.10 If a named Ops is unfamiliar
Answer with the pattern: *"That term is unfamiliar; the pattern is usually 'apply DevOps principles (version everything, automate, test, deploy progressively, monitor, feedback) to <artifact X>', where the unique risks are <Y>."* Then ask them what artifact they mean. That demonstrates transferable thinking.

---

# Part 8 — Putting it all together: one system, every Ops

## 8.1 Scenario: a customer-support RAG agent with a self-hosted LLM on Kubernetes

**System:** users chat with an agent that retrieves policy documents, looks up orders, and can issue small refunds with approval. Runs on Kubernetes, uses a self-hosted open-weights model for most calls and a hosted frontier model for hard cases.

```
                          Git (single source of truth)
     app code │ IaC │ prompts │ agent bundle │ policies │ model/adapter refs │ eval sets
                                   │
                     CI (build, test, scan, SBOM, sign, EVALS gate)
                                   │
                         Argo CD / Flux (GitOps)  ──► Kubernetes clusters
                                   │
 ┌───────────────────────────────────────────────────────────────────────────────────┐
 │ Users → Gateway API/Istio (authN, rate limit) → Agent service (stateless workers)  │
 │                                  │          │                                       │
 │                       Temporal/LangGraph state (Postgres)   Tool servers (MCP)       │
 │                                  │          │  NetworkPolicy, SA per tool           │
 │                         LLM gateway (routing, cache, budgets, guardrails)            │
 │                         │                                   │                          │
 │          Self-hosted: KServe/llm-d + vLLM on GPU nodes     Hosted frontier API       │
 │          (Kueue, Karpenter, GPU Operator, KEDA on queue)                              │
 │                                                                                        │
 │ Retrieval: ingestion pipeline (DataOps/RAGOps) → embeddings → vector index (blue/green)│
 └───────────────────────────────────────────────────────────────────────────────────┘
        │ OTel traces, metrics, logs  →  Collector → Grafana/Prometheus/Tempo/Loki + LLM-obs backend
        │ Cost data (OpenCost + token accounting) → FinOps dashboards
        └ Feedback, overrides, incidents → new eval cases → loop
```

## 8.2 Which Ops does what in this one system

| Concern | Ops that owns it | Concrete practice |
|---|---|---|
| Building and shipping the services | **DevOps** | CI/CD, containers, rolling/canary, IaC |
| Declarative config and audit | **GitOps** | Argo CD; prompts/policies/agent bundles in Git |
| Image/model/MCP supply chain | **DevSecOps** | SBOM, signatures, admission policy, pinned digests, allow-listed MCP servers |
| Uptime and SLOs | **SRE** | SLOs for chat availability and latency; error budgets; on-call; game days |
| Developer self-service | **Platform engineering** | Templates for "new agent", GPU quotas, golden path eval pipeline |
| Document freshness and quality | **DataOps / RAGOps** | Ingestion pipelines with tests; index versioning; ACL propagation |
| Any classical models (reranker, classifier, embeddings model) | **MLOps** | Registry, drift monitoring, retraining, KServe |
| Prompts, retrieval, evals, guardrails, token cost | **LLMOps** | Prompt registry, CI evals, gateway, semantic cache |
| GPU model serving | **LLMOps + Platform + SRE** | vLLM + KServe/llm-d, KEDA on queue depth, Kueue, prefix-aware routing |
| Agent trajectories, tool permissions, approvals, budgets, kill switch, audit | **AgentOps** | Policy layer, durable execution, trace-level monitoring |
| Cost accountability | **FinOps** | Cost per resolved ticket; per-team token budgets; GPU utilisation |
| Detecting and diagnosing incidents | **AIOps** | Correlation, anomaly detection, SRE agents (themselves governed by AgentOps) |
| Regulatory evidence | **Governance/ComplianceOps** | Inventory, audit logs, model/agent cards |

## 8.3 A change's journey: "improve the refund prompt and add a new tool"

1. Engineer opens a PR changing `prompts/refund_agent.yaml` (v22) and adding `check_fraud_flag` to the tool allow-list with a **risk=read** rule.
2. **CI:** lint, unit tests, **tool-schema tests**, **eval suite** (200 refund scenarios × 5 runs): success rate, pass^5, policy violations (must be 0), cost per task, steps. Adversarial suite with injection payloads in order notes. Gate: no metric regression beyond thresholds.
3. **Image build:** SBOM, signature; admission policy verifies on deploy.
4. **GitOps:** merge → config repo updated → Argo CD syncs to staging; **shadow** run against yesterday's tickets with write tools mocked; compare decisions.
5. **Canary in production:** 5% of tenants, automated analysis on success proxy, escalation rate, policy denies, cost per task, p95 latency; auto-rollback via Git revert/Argo Rollouts abort.
6. **Observe:** dashboards, alerts, sampled LLM-judge scoring; the nightly regression eval watches for hosted-model drift.
7. **Learn:** overrides and incidents become new eval cases; weekly review of top failure clusters; FinOps reviews cost per resolved ticket.

## 8.4 A production incident story

> *"A canary of a new agent version started retrying a flaky `get_order` tool in a loop. Our budget guard stopped each run at 25 steps, but the repeated-call detector and a cost-per-task alert fired first. The on-call engineer flipped the feature flag that disables the tool and rolled the agent bundle back via Git. Root cause: the tool returned a terse 500 error, so the model kept retrying; we changed the tool to return an actionable error with a retry-after hint, added a loop-detection eval and a chaos test that injects 500s, and added a circuit breaker in the tool client."*

Memorise the **shape**: detection → mitigation first → root cause in tool/harness (not "the model is dumb") → prevention as test + guardrail + design change.

---

# Part 9 — Side-by-side comparison tables

## 9.1 DevOps vs MLOps vs LLMOps vs AgentOps

| Dimension | DevOps | MLOps | LLMOps | AgentOps |
|---|---|---|---|---|
| **Core artifact** | Code, config, containers | Data + features + trained model | Prompt + retrieval + (adapter/model) + guardrails | Agent bundle: model + prompts + tools + memory + harness + permissions |
| **Behaviour** | Deterministic | Probabilistic, data-dependent | Open-ended, stochastic text | Autonomous, multi-step, side-effecting |
| **What gets versioned** | Code, IaC, images | Code, data, features, model, params, environment | Prompts, retriever configs, embedding model, adapters, eval sets, guardrail rules | All of LLMOps + tool schemas, MCP/skill versions, policies, agent topology |
| **Testing** | Unit/integration/e2e (exact assertions) | Data tests, model metrics, slice tests, behavioural tests | Evals (golden sets, LLM-judge, safety, red-team), regression | Task + trajectory evals, simulation, reliability (pass^k), adversarial, chaos on tools |
| **Typical failure** | Crash, bad deploy, config drift | **Drift**, training/serving skew, stale model | Hallucination, prompt regression, cost blow-up, injection | Loops, wrong/destructive actions, injection via tools, cost explosion, silent partial failure |
| **Deployment unit** | Service/container | Model artifact + feature pipeline + serving | Prompt/config release + model endpoint/gateway rules | Versioned agent bundle with permissions |
| **Release technique** | Rolling, blue-green, canary | Shadow, champion/challenger, canary | Prompt canary, shadow replay, A/B | Shadow with mocked writes, canary by agent version, approval gates, flags per tool |
| **Rollback** | Previous image | Previous model (+ matching features) | Previous prompt/alias/adapter | Previous bundle **and** compensation for real-world side effects |
| **Monitoring focus** | Latency, errors, saturation, SLOs | Data/concept drift, performance vs labels, latency | Quality scores, hallucination/grounding, safety, tokens, cost, TTFT/TPOT | Decisions and actions: success, steps, tool errors, policy denials, cost per task, escalation, audit |
| **Cost driver** | Compute/storage | Training and serving compute | **Tokens and GPUs** | Tokens × steps × sub-agents + tools + approvals |
| **Security focus** | Supply chain, secrets, RBAC | Data/model poisoning, model theft | Prompt injection, data leakage, output handling | Excessive agency, confused deputy, tool/MCP poisoning, exfiltration, identity |
| **Humans in the loop** | Release approvals | Model approvals | Review/labelling, feedback | Approvals for actions, supervision, overrides |
| **Key tools** | Git, CI, Docker, K8s, Terraform, Argo CD, Prometheus | MLflow, Kubeflow, Feast, KServe, Evidently | Langfuse/LangSmith/Phoenix, vLLM, KServe/llm-d, LiteLLM, Guardrails | OTel, Temporal/LangGraph, policy engines, sandboxes, MCP/A2A, agent registry |
| **Core question** | "Did we ship it safely and quickly?" | "Is the model still right, and reproducible?" | "Is the answer good, safe and affordable?" | "Is the agent doing the right things, within limits, and can we prove it?" |

## 9.2 Where each Ops answers "what if it goes wrong?"

| Question | Answer owner |
|---|---|
| Deployment failed halfway | DevOps/SRE (rollback, progressive delivery) |
| Accuracy fell silently over two months | MLOps (drift monitoring, retraining) |
| Answers got worse after a prompt edit | LLMOps (eval gate, prompt rollback) |
| GPU endpoint latency spiked at peak | LLMOps + SRE (queue-based autoscaling, KV-cache metrics) |
| Agent deleted the wrong resource | AgentOps (permissions, approvals, audit) + DevSecOps (least privilege) |
| Cloud/AI bill doubled | FinOps (+ AgentOps budgets) |
| Alert storm during outage | AIOps/SRE (correlation, SLO-based alerts) |
| Regulator asks "why did the system decide X?" | Governance (audit trail, model/agent cards) |

## 9.3 Metrics cheat table: what to track for each layer

| Layer | Golden metrics |
|---|---|
| **Service (DevOps/SRE)** | Latency (p50/p95/p99), traffic, error rate, saturation; SLO burn rate; DORA five |
| **Data** | Freshness, volume, schema changes, null rates, quality-test pass rate |
| **Model (MLOps)** | Feature drift (PSI/KS), prediction drift, performance vs delayed labels, serving latency, training/serving skew |
| **LLM app (LLMOps)** | Judge/quality score, groundedness, refusal rate, safety triggers, tokens/request, $/request, TTFT, TPOT, cache hit rate |
| **GPU serving** | Queue depth, running/waiting requests, KV-cache %, batch size, tokens/s, goodput, GPU util/memory, cold-start time |
| **Agent (AgentOps)** | Task success, pass^k, steps/task, tool error rate, escalation/override rate, policy denials, $ per successful task, time to complete |
| **Business** | Resolution rate, CSAT, revenue/loss impact, time saved |

---

# Part 10 — Questions and answers

> Each answer follows the same shape: **direct answer → reason → example → trade-off**. Scenario questions test judgment; answer them by narrating the reasoning step by step.

## A. Concepts and relationships

**1. What is the difference between DevOps, MLOps, LLMOps and AgentOps?**
They are layers. DevOps ships deterministic code with CI/CD, IaC and monitoring. MLOps adds data and model lifecycle: versioning data and models, training pipelines, registries, drift monitoring and retraining. LLMOps adds prompts, retrieval, evals, guardrails, token cost and GPU inference. AgentOps adds the lifecycle of autonomous, tool-using systems: trajectory evals, permissions and approvals, budgets, durable execution, audit and governance. Each keeps the layer below and adds a new class of failure.

**2. Is LLMOps just MLOps?**
It is MLOps' descendant, not a rename. Pipelines, registries and monitoring carry over, but LLMOps introduces new operational objects (prompts, retrieval configs, eval sets, guardrails), open-ended evaluation, token-based cost, hosted-model drift outside the application's control, and safety problems like injection and hallucination.

**3. Is AgentOps just LLMOps with more steps?**
No. Agents add state, actions and autonomy. The key additions are side-effecting tools, compounding errors across steps, unbounded cost, long-running durable execution, identity and permissions, and audit/governance. Monitoring shifts from outputs to decisions and actions over time.

**4. What other Ops are there?**
Delivery layer: DevSecOps, GitOps, SRE, platform engineering, FinOps. Data/model: DataOps, MLOps, ModelOps. Generative: LLMOps/GenAIOps, PromptOps, RAGOps. Autonomy: AgentOps. Operations: AIOps. Security/governance: MLSecOps/LLMSecOps, compliance/AI governance. Also ChatOps, GreenOps, EdgeOps. The pattern is the same: version everything, automate, test, release progressively, monitor, feed back.

**5. What does AIOps mean?**
Usually AI for IT Operations: ML for anomaly detection, alert correlation, root-cause analysis, prediction and auto-remediation, consuming telemetry from the DevOps stack. Some vendors use it as an umbrella for operating AI systems, so the first move is to clarify which meaning the team uses. In a modern stack they meet, because an LLM-driven AIOps agent is an agent and needs AgentOps controls.

**6. Why do ML systems need something beyond DevOps?**
Because behaviour depends on data, not just code, and quality degrades silently as the world changes. You must version data and features, track experiments, validate data, monitor drift, and retrain, none of which a classic CI/CD pipeline does.

**7. What is "technical debt" specific to ML/LLM/agent systems?**
Data dependencies, entanglement (changing one feature changes all), feedback loops, undeclared consumers, pipeline jungles, glue code, config sprawl; for LLMs, prompt sprawl and untracked eval drift; for agents, tool and permission sprawl and unversioned agent bundles.

## B. DevOps and platform

**8. Explain CI/CD and what makes a good pipeline.**
CI merges and tests small changes frequently; CD makes every passing change releasable or auto-deployed. A good pipeline is fast, deterministic, builds once and promotes the same immutable artifact, includes security scans and signing, deploys progressively with automated verification, and supports quick rollback.

**9. Blue-green vs canary vs rolling?**
Rolling replaces pods gradually (default, cheap). Blue-green keeps two full environments for instant switch and rollback (double capacity). Canary routes a small share of live traffic to the new version, analyses metrics, and ramps (limits blast radius, needs good metrics). For models and prompts, shadow deployment helps: mirror traffic, discard responses, compare.

**10. What is GitOps and why use it?**
Desired state declared in Git, reconciled by an in-cluster controller (Argo CD or Flux). Benefits: audit trail, easy rollback via revert, drift detection and self-heal, no cluster credentials in CI, disaster recovery by re-pointing at the repo. The same extends to prompts, agent bundles and policies.

**11. Argo CD vs Flux?**
Both pull-based reconcilers. Argo CD offers a strong UI, ApplicationSets and sync waves/hooks; Flux is a set of composable controllers (source, kustomize, helm, image automation) that feels very Kubernetes-native. Pick on team preference and multi-cluster needs.

**12. How are secrets managed in Kubernetes and pipelines?**
Never in Git or images. Use a secret manager (Vault, cloud KMS/secret managers) with External Secrets Operator or CSI driver, or SOPS/Sealed Secrets for GitOps, workload identity and OIDC for short-lived credentials, least privilege RBAC, rotation, and redaction in logs.

**13. What are DORA metrics?**
Five: change lead time and deployment frequency (throughput); change fail rate, failed-deployment recovery time and deployment rework rate (instability). Elite performance combines high throughput with low instability. DORA's 2025 research says AI is an amplifier: higher throughput but also higher instability unless engineering foundations (testing, small batches, platform, observability) are strong.

**14. SLI, SLO, SLA, error budget?**
SLI is a measurement, SLO a target, SLA a contractual promise, error budget is 1 minus the SLO. A 99.9% monthly SLO leaves about 43 minutes. The budget governs risk: burn it slowly and ship faster; exhaust it and freeze features. Alert on multi-window burn rate rather than raw thresholds.

**15. How is alert fatigue reduced?**
Alert on user-visible symptoms and SLO burn, not every cause; make every page actionable with a runbook; use multi-window burn-rate alerts; group and deduplicate; downgrade non-urgent to tickets; review noisy alerts weekly; track pages per on-call shift.

**16. What is platform engineering and why does it matter for AI?**
Building an internal developer platform with self-service golden paths so teams ship safely without deep infra knowledge. For AI, the platform should offer paved paths for model serving, eval pipelines, GPU quotas, agent runtimes and policy, so AI is not a separate snowflake stack.

**17. What is DevSecOps and what is supply-chain security?**
Security integrated into every pipeline stage: secret scanning, SAST/SCA, SBOM, signed images and provenance (SLSA), admission control verifying signatures, runtime detection. Supply-chain security covers everything in the dependency graph: dependencies, base images, build systems, and for AI, model weights, datasets, prompts and MCP servers.

**18. How are zero-downtime database migrations done?**
Expand/contract: add backward-compatible schema first, deploy code that works with both, migrate data, switch, then remove the old schema later. Never couple a breaking schema change with a code deploy; use feature flags and online migration tools.

**19. What is chaos engineering?**
Deliberately injecting faults (pod kills, latency, dependency failures) in controlled experiments to find weaknesses before real incidents. Define steady-state, hypothesise, limit blast radius, observe, fix. The same idea applies to agents: make tools time out or return garbage.

**20. How is resilience designed in microservices?**
Timeouts everywhere, retries with exponential backoff and jitter on idempotent calls, circuit breakers, bulkheads, load shedding, rate limiting, graceful degradation, health checks, redundancy across zones, idempotency keys, sagas for distributed transactions, and good observability with SLOs.

## C. MLOps

**21. Walk through an MLOps pipeline.**
Ingest and validate data, build features (feature store), train in an orchestrated pipeline with tracked experiments, evaluate with a promotion gate against the champion and across slices, register the model with lineage, deploy via shadow then canary, monitor system/data/model/business metrics, and trigger retraining on schedule or drift.

**22. Data drift vs concept drift?**
Data drift: input distribution P(X) changes. Concept drift: the relationship P(Y|X) changes. Data drift is detectable without labels (PSI, KS test); concept drift needs labels or proxies and usually hurts performance more directly.

**23. How is drift detected without labels?**
Compare feature and prediction distributions to a reference with PSI, KS, JS divergence; monitor input quality; use proxy metrics; estimation methods like NannyML; and canary against delayed labels when they arrive. PSI under 0.1 is stable, 0.1 to 0.25 investigate, over 0.25 significant.

**24. What is a feature store and what problem does it solve?**
Central definitions of features serving both offline training and online serving from the same logic, with point-in-time-correct joins. It prevents training/serving skew, enables reuse, and provides low-latency online access.

**25. What is training/serving skew?**
When features are computed differently at training and inference time (different code, null handling, time windows), so the model sees a distribution at serving it never trained on. Fix with shared feature code/store, logging served features, and monitoring.

**26. How is ML made reproducible?**
Version code, data, features, config, environment (container, library versions) and seeds; track experiments with lineage; deterministic pipelines where feasible; store artifacts immutably. Accept tolerance for non-deterministic GPU ops.

**27. Champion/challenger and shadow deployment?**
Shadow: the candidate receives live traffic but its outputs are not used; compare against the champion. Champion/challenger: a controlled share of live decisions uses the challenger. Both reduce risk compared to a big-bang model swap.

**28. When should a model be retrained?**
Triggers: schedule, drift threshold crossing, performance drop, enough new labelled data, or business events. Retraining is automated; promotion is gated by evaluation and, for high-risk models, human approval.

**29. How are ML code and models tested?**
Data tests (schema, ranges, leakage), unit tests for feature code, model tests (thresholds, slice metrics, invariance and directional tests, regression golden sets), pipeline tests, serving contract and load tests, and online shadow/canary/A-B.

**30. Describe MLOps maturity levels.**
Level 0 manual notebooks and handoffs; Level 1 automated training pipeline with continuous training, registry and feature store; Level 2 CI/CD for the pipeline itself so experiments reach production quickly and safely.

## D. LLMOps and inference

**31. What are the new operational objects in LLMOps?**
Prompts, retrieval configuration and indexes, embedding models, eval datasets, guardrail policies, adapters and model aliases, plus token budgets. Each needs versioning, tests and rollout.

**32. How is an LLM application evaluated?**
Layered: component checks (schema, extraction accuracy, retrieval recall), RAG metrics (faithfulness, relevance, context recall/precision), end-to-end task success on golden sets with rubric-based LLM judges calibrated to humans, safety and red-team suites, and non-functional metrics (latency, cost). Grow the set from production traces and incidents; gate CI on it.

**33. How is a prompt CI/CD'd?**
Keep it in Git/registry with version and owner; PR triggers the eval suite versus the production baseline; gate on quality, safety, cost, latency; deploy via alias to staging, shadow replay, then canary; roll back by moving the alias; keep a nightly regression to catch model drift.

**34. How are hosted-model updates or deprecations handled?**
Pin dated model versions, not floating aliases; run scheduled regression evals; subscribe to deprecation notices; keep a tested fallback model; abstract behind a gateway alias so swapping is a config change with eval verification.

**35. Explain prefill vs decode and why it matters.**
Prefill processes the prompt in parallel and is compute-bound (drives time to first token). Decode generates tokens sequentially, reading weights and KV cache each step, and is memory-bandwidth-bound (drives per-token latency). It motivates continuous batching, chunked prefill, prefix caching and disaggregated prefill/decode.

**36. What is the KV cache and how is it sized?**
Stored keys/values per layer per past token. Bytes per token = 2 × layers × kv_heads × head_dim × bytes per element. For a Llama-3-8B-class model in fp16 that is 128 KiB per token, so an 8k context is about 1 GiB; concurrency is limited by cache memory more than weights. GQA, quantised KV cache and paging reduce pressure.

**37. What is vLLM and why is it popular?**
An inference engine with PagedAttention (block-based KV cache management), continuous batching, prefix caching, quantisation and broad model support, exposing an OpenAI-compatible API. It substantially increases throughput per GPU compared with naive serving.

**38. How is LLM inference scaled on Kubernetes?**
Not on CPU. Scale replicas on inference signals (queue depth, running/waiting requests, KV-cache utilisation) with KEDA or custom-metric HPA; route with a model-aware gateway (Gateway API Inference Extension, llm-d router) using prefix-cache and load awareness; manage GPU nodes with Karpenter and the GPU Operator; share GPUs fairly with Kueue; mitigate cold starts with model caches and warm minimums.

**39. What is llm-d and where does KServe fit?**
KServe is the Kubernetes-native serving control plane (CNCF incubating) with an LLM-specific `LLMInferenceService`, canaries and autoscaling. llm-d (CNCF sandbox since March 2026) adds distributed inference: LLM-aware routing, prefix-cache-aware scheduling, disaggregated prefill/decode, KV offloading, with vLLM or SGLang as engines. They complement each other; versions evolve quickly, so verify before committing.

**40. Quantisation trade-offs?**
Lower precision (FP8/INT8/INT4) shrinks memory and speeds inference, allowing larger batches or cheaper GPUs, but can reduce quality especially on reasoning and long context. Validate on task-specific evals, and keep sensitive layers or KV cache at higher precision if needed.

**41. When to fine-tune vs RAG vs prompt?**
Prompt first (cheap and fast), RAG for fresh/private knowledge with citations and access control, fine-tuning for behaviour, format, style, latency/cost reduction (distil to a small model). Fine-tuning is poor at injecting changing facts. Always compare against a strong prompt+RAG baseline on evals.

**42. What is an LLM gateway and why use one?**
A central proxy providing a unified API, routing and fallbacks, rate limits, budgets, cost attribution, caching, guardrail hooks, key management and logging. It decouples apps from providers and makes model changes a config change.

**43. Semantic caching: pros and cons?**
Returns stored answers for similar queries, saving cost and latency. Risks: stale answers, wrong matches, leaking personalised or tenant-specific content. Use similarity thresholds, scope by tenant/permissions, TTLs, and avoid caching for personalised or time-sensitive queries.

**44. What should be monitored for an LLM service?**
Quality (judge scores, groundedness, feedback), safety triggers, tokens and cost per request, TTFT/TPOT/latency percentiles, error and rate-limit rates, cache hit rate, retrieval health, plus input drift. For self-hosting: queue depth, KV-cache use, batch size, goodput, GPU metrics.

**45. OWASP LLM Top 10: name several and mitigations.**
Prompt injection (separate trust levels, least privilege, validate actions in code), sensitive information disclosure (redaction, access control), supply chain (pin and scan models/plugins), improper output handling (never execute or render raw output), excessive agency (scope tools, approvals), unbounded consumption (rate limits, budgets).

**46. How is PII handled in LLM apps?**
Map data flows; detect and redact before sending and logging; use zero-retention or regional endpoints where required; restrict trace access; set retention and deletion processes (including vector indexes and memory); keep audit trails.

**47. How is a RAG system versioned?**
The index version is a function of corpus snapshot, parser, chunking, embedding model and settings. Build new indexes in parallel and swap (blue-green), evaluate retrieval on canary queries before cutover, and record index version in every trace.

## E. AgentOps

**48. What is AgentOps?**
Lifecycle management of production agents: design with risk tiers, version the agent bundle, test with sandboxed trajectory evals and pass^k, release via shadow/canary/approvals, observe decisions and actions with traces, cost and safety metrics, enforce policy, identity and budgets at runtime, keep audit trails, and feed incidents back into evals.

**49. What is versioned in an agent release?**
The bundle: model and params, prompts, tool set and schemas, MCP server versions, skills, memory/retrieval config, guardrail policies, harness code and permissions. All in Git; the bundle id is stamped on every trace.

**50. How is an agent traced?**
OpenTelemetry span tree: `invoke_agent` → `plan`/`chat` spans (model, tokens) → `execute_tool` spans (name, redacted args, result size, verdict) → sub-agent spans → approval spans. GenAI conventions are still experimental, so pin the semconv version and expect change. Propagate trace context across A2A and MCP calls.

**51. What metrics define a healthy agent?**
Task success (verified by end state), pass^k, steps per task, tool error rate, escalation/override rate, policy denials, cost per successful task, time to complete, and judge scores on sampled trajectories.

**52. How is agent cost controlled?**
Per-task budgets (steps, tokens, time, dollars), loop detection, caching, model routing (small model for easy steps), context trimming, tool-result truncation, cost attribution per agent version and tenant, anomaly alerts, and cost per *successful* task as the KPI.

**53. How are agents secured?**
Defence in depth: least-privilege per-agent identity with short-lived and user-delegated credentials; tool allow-lists with argument constraints; approvals for risky writes; sandboxed code execution; egress control; treat all external content as untrusted; break the lethal trifecta; vetted and pinned MCP servers; audit logs; red-teaming.

**54. What is the "lethal trifecta" and how does it relate to ops design?**
Private data access + untrusted content + an exfiltration channel. If an agent has all three, an injection can steal data. Operationally, remove one leg: separate agents by privilege, block egress for agents handling private data, or keep untrusted-content agents read-only and data-poor.

**55. How is an agent rolled back?**
Revert the Git bundle and let GitOps roll forward the previous version; flip feature flags to disable specific tools instantly. Remember rollback does not undo real-world side effects, so use idempotency, compensating actions and approval gates to limit damage.

**56. How is an agent tested before release?**
Sandboxed, resettable environments; outcome and trajectory checks; multiple runs per task and pass^k; adversarial injection tests; chaos on tools (timeouts, malformed output, huge output); simulated users; regression cases from incidents; then shadow and canary.

**57. Durable execution: why and how?**
Agents run long and must survive crashes and approval waits. Use checkpointers (LangGraph) or workflow engines (Temporal) with the agent loop as a workflow and tools as retryable idempotent activities; keep state in Postgres/Redis, not pod memory; use idempotency keys on all writes.

**58. What does governance for agents look like?**
An inventory with owner, purpose, risk tier, tools, data access and version; policy-as-code for permitted actions; change control and approvals by tier; immutable audit trail; periodic re-certification; incident reviews feeding evals; alignment with EU AI Act, NIST AI RMF and ISO 42001 as applicable.

**59. How is human-in-the-loop handled at scale?**
Approve actions, not thoughts; risk-tier so reads auto-pass; show exact operation and diff; scoped durable approvals; SLA and escalation for pending approvals; measure approval latency and override rates; avoid fatigue by tuning thresholds with data.

**60. What is the difference between an ops agent and AgentOps?**
An ops agent performs operational tasks (triage, remediation). AgentOps is the discipline that manages and governs all agents, including ops agents.

## F. Scenarios and design

**61. Scenario: design the CI/CD and ops for an LLM app serving 1,000 users.**
Everything in Git; CI runs unit tests plus an eval suite with quality, safety, cost and latency gates; image signed with SBOM; Argo CD deploys; prompts and model aliases are config with canary; LLM gateway for routing, budgets and fallbacks; tracing and dashboards; nightly regression eval; incident runbooks; cost per task reported weekly. Start with a managed API and add self-hosting only when scale or privacy justifies the operational burden.

**62. Scenario: design an MLOps platform on Kubernetes.**
Data layer with versioned lake tables and validation; feature store; orchestration with Argo Workflows/Kubeflow Pipelines; experiment tracking and registry (MLflow); training on GPU pools with Kueue quotas, checkpoints and spot; serving with KServe (canary, autoscale); monitoring (Prometheus + Evidently) with drift alerts; GitOps for pipeline and serving config; RBAC, secrets, network policy; cost visibility via OpenCost. Provide golden-path templates through the platform team.

**63. Scenario: design GPU inference for a 70B model.**
Weights ≈ 140 GB at fp16, so use tensor parallelism across several GPUs (or quantise to FP8/INT4 to reduce), vLLM or SGLang as engine, KServe/llm-d for lifecycle and routing, prefix caching, KEDA on queue depth, a model cache to cut cold starts, Kueue/Karpenter for capacity, SLOs on TTFT/TPOT, canary rollouts, and cost per million tokens tracked. Evaluate quantisation on own evals.

**64. Scenario: quality dropped after Friday's release; what next?**
Check the canary/rollback criteria first; if user impact, mitigate by rolling back the bundle or flag. Then diff what changed (prompt, retriever, model alias, tool, data), inspect failing traces, replay with old vs new versions, find the cause, add a regression eval, fix forward behind a canary, and write a blameless postmortem.

**65. Scenario: the cloud bill for AI tripled; investigate.**
Break down by team/agent/model with token accounting; check for loops or retries, prompt/context growth, lost cache hits (prefix changed), shifted routing to a larger model, new high-volume feature, GPU idle time or fragmentation, and missing budgets. Fix with caps, routing, caching, rightsizing and scale-to-zero; report cost per successful task.

**66. Scenario: an agent leaked data via a malicious document. Response?**
Contain: disable the agent or tool, revoke tokens, block egress, quarantine the document source. Investigate through traces and audit logs: what was accessed and sent. Notify per policy. Root cause: lethal trifecta present. Fix architecturally (separate privileges, egress control, treat retrieved content as untrusted, constrain tools), add adversarial regression tests, and update governance.

**67. Scenario: the team wants to ship an autonomous agent next week with no evals. Your response?**
Support the goal but define a minimum safe launch: read-only or propose-only mode, a small eval suite of 30–50 real tasks with pass^k, budgets and kill switch, tracing, human approval for writes, limited audience canary. Expand autonomy as metrics prove reliability. "No eval, no autonomy."

**68. Scenario: convincing leadership to invest in AgentOps.**
Frame in business terms: unbounded cost, liability from unaudited actions, reliability numbers (compounding errors), and DORA evidence that AI amplifies weak foundations. Start with a minimal set (tracing, budgets, evals, approvals) that pays for itself in avoided incidents and measured cost per task.

**69. Scenario: self-host an open model or use a hosted API. Decide.**
Compare total cost at expected volume (GPU utilisation is the key unknown), latency, data privacy and residency, quality on own evals, operational burden and skills, control over versions, and vendor risk. Often start hosted, route sensitive or high-volume steady workloads to self-hosted later, behind a gateway so the move is reversible.

**70. Keeping up in a field that changes monthly.**
Anchor on stable principles (versioning, evals, observability, least privilege), follow primary sources (spec changelogs, foundation announcements, engineering blogs), build small things regularly (libraries and agents), and verify claims by running them. Treat vendor benchmarks and version numbers as perishable.


---

# Part 11 — Quick reference: formulas, commands, checklist

## 11.1 One-page cheat sheet

**Layers:** DevOps (code) → DataOps (data) → MLOps (models; drift) → LLMOps (prompts, RAG, evals, tokens, GPUs) → AgentOps (decisions and actions; permissions, budgets, audit). AIOps = AI for IT ops (watches everything). FinOps = cost. DevSecOps = security. GitOps = Git as truth. SRE = SLOs/error budgets. Platform engineering = golden paths.

**DevOps:** CI/CD, build once/promote artifact, IaC, GitOps, progressive delivery (canary/blue-green/shadow/flags), observability (metrics/logs/traces + OTel), SLO + burn-rate alerts, blameless postmortems, DORA five (lead time, deploy frequency, change fail rate, failed-deployment recovery time, rework rate).

**MLOps:** data validation → features (store) → tracked training → eval gate → registry → deploy (shadow/canary) → monitor (system/data/model/business) → retrain. Drift: PSI <0.1 / 0.1–0.25 / >0.25; KS test. Skew = offline vs online features differ. Maturity 0/1/2.

**LLMOps:** prompts = versioned artifacts; evals gate CI; RAGOps (freshness, embedding/index versioning, ACLs); guardrails layered; OWASP LLM Top 10; gateway (routing, budgets, cache, fallbacks); pin model versions; nightly regression eval; OTel GenAI (experimental).

**Inference:** prefill compute-bound (TTFT) vs decode bandwidth-bound (TPOT). KV bytes/token = 2·L·kv_heads·d_head·bytes. Weights ≈ params × bytes. Continuous batching, PagedAttention, prefix caching, quantisation, speculative decoding, TP/PP/EP, disaggregated prefill/decode. Metrics: TTFT, TPOT, tokens/s, queue depth, KV-cache %, goodput.

**K8s AI stack (2026):** GPU Operator (+DRA) → Karpenter → Kueue → vLLM/SGLang → KServe (LLMInferenceService) / llm-d → Gateway API Inference Extension → KEDA on queue depth. Cold starts = model cache + warm minimum. Pin versions.

**AgentOps:** agent bundle versioned in Git; sandbox + trajectory evals + pass^k; shadow/canary/approvals; span tree (invoke_agent, plan, chat, execute_tool); budgets (steps/tokens/time/$); policy as code; kill switch; durable execution (Temporal/LangGraph); per-agent workload identity + OBO tokens; registry + audit; incident runbooks (loops, injection, outage, regression, memory poisoning). Break the lethal trifecta.

**FinOps for AI:** cost per successful task; GPU utilisation is the lever; prompt caching; routing; budgets per team.

## 11.2 Formulas and numbers

- **Error budget:** (1 − SLO) × window. 99.9% / 30 days = 43.2 min; 99.99% = 4.32 min; 99% = 7.2 h.
- **Burn rate:** observed error rate ÷ (1 − SLO). Page at 14.4× (1h) and 6× (6h); ticket at 1× (3d).
- **PSI:** Σ (cur − ref) · ln(cur/ref).
- **Compounded reliability:** p^n. 0.95^10 ≈ 0.60; 0.99^10 ≈ 0.90; 0.9^10 ≈ 0.35.
- **pass^k** ≈ C(c,k)/C(n,k); with per-run success p, ≈ p^k (0.8^8 ≈ 0.17).
- **KV cache/token:** 2 × layers × kv_heads × head_dim × bytes (Llama-3-8B-class fp16 = 128 KiB; GPT-2 small fp16 = 36 KiB).
- **Weights:** 7B fp16 ≈ 14 GB; 8-bit ≈ 7 GB; 4-bit ≈ 3.5–4 GB; 70B fp16 ≈ 140 GB.
- **Token cost:** (input × price_in) + (output × price_out) − cache discounts; agent cost ≈ steps × growing context.
- **Availability of serial dependencies:** product of availabilities (three 99.9% services in series ≈ 99.7%).

## 11.3 Common commands

```bash
# Kubernetes triage
kubectl get pods -A -o wide | grep -v Running
kubectl describe pod <pod> -n <ns>             # events, probes, OOMKilled, scheduling
kubectl logs <pod> -n <ns> --previous --tail=200
kubectl get events -A --sort-by=.lastTimestamp | tail -30
kubectl top pods -n <ns> ; kubectl top nodes
kubectl rollout status deploy/<d> -n <ns> ; kubectl rollout undo deploy/<d> -n <ns>
kubectl auth can-i --list --as=system:serviceaccount:<ns>:<sa>
kubectl get nodes -o custom-columns=NAME:.metadata.name,GPU:.status.allocatable.nvidia\\.com/gpu

# GitOps
argocd app list ; argocd app diff <app> ; argocd app sync <app> ; argocd app rollback <app>

# Terraform
terraform fmt -check && terraform validate && terraform plan -out=tfplan && terraform apply tfplan

# Supply chain
trivy image <img> ; syft <img> -o cyclonedx-json > sbom.json ; cosign verify <img> --certificate-identity=... --certificate-oidc-issuer=...

# Inference
vllm serve <model> --enable-prefix-caching --gpu-memory-utilization 0.9
curl -s localhost:8000/metrics | grep -E 'vllm:(num_requests|gpu_cache_usage)'
nvidia-smi dmon -s um           # GPU utilisation and memory

# MLflow / DVC
mlflow ui ; dvc repro ; dvc push
```

## 11.4 Final checklist

- [ ] State "layers, not silos" and give the one-line new-failure-mode for each Ops.
- [ ] Explain AIOps' two meanings and note that vendors differ.
- [ ] Draw the CI/CD → GitOps → progressive delivery flow and name five deployment strategies.
- [ ] Compute an error budget and describe burn-rate alerting.
- [ ] Name the DORA five metrics and the 2025 "AI is an amplifier" finding.
- [ ] Walk an MLOps pipeline and define data vs concept drift, PSI thresholds, training/serving skew.
- [ ] Explain LLMOps additions: prompts as artifacts, eval gates, RAGOps, guardrails, gateway, cost.
- [ ] Explain prefill vs decode, KV-cache sizing, and the Kubernetes LLM serving stack (vLLM, KServe/llm-d, KEDA on queue depth, Kueue, Karpenter).
- [ ] Define AgentOps, list the agent bundle, the span tree, budgets, policy, kill switch, durable execution, identity, audit.
- [ ] Narrate one incident (runaway loop) from detection to prevention.
- [ ] Tell the whole-system story in Part 8 in three minutes.
- [ ] Re-check every item marked verify.


> **The through-line:** *"Every Ops is the same discipline applied to a new artifact: version it, automate it, test it, release it progressively, observe it, and close the loop. What changes is the failure mode: crashes (DevOps), drift (MLOps), hallucination and cost (LLMOps), and unsafe autonomous action (AgentOps)."*
