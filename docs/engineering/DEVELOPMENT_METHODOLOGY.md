# ModelOps Insight — Development Methodology

## 1. Purpose

ModelOps Insight is being developed as a model lifecycle governance, evaluation, and observability platform.

The next major evolution of the project is to extend the existing ModelOps functionality with a conversational Large Language Model (LLM) assistant capable of helping engineers inspect and understand the model lifecycle.

The target evolution is:

**Current system**

ModelOps Insight tracks, evaluates, governs, and audits machine-learning models.

**Target system**

ModelOps Insight tracks, evaluates, governs, and audits machine-learning models while allowing engineers to interrogate model lifecycle information conversationally through an LLM-powered assistant.

The LLM capability must extend the existing architecture without weakening lifecycle governance, testability, reproducibility, or separation of concerns.

---

# 2. Core Engineering Principles

Development of ModelOps Insight follows the following principles.

### Separation of Concerns

Classes and modules should have clearly defined responsibilities. Database access, retrieval, prompt construction, LLM communication, auditing, lifecycle management, and user-interface logic should remain separated.

### Dependency Inversion

High-level application services should depend on abstractions rather than concrete implementations.

For example:

```text
ModelAssistantService
        │
        ▼
   ILLMProvider
        ▲
        │
 ┌──────┴──────┐
 │             │
OpenAI      Local/Mock
Provider      Provider
```

The assistant should not depend directly on a specific external LLM SDK.

### Dependency Injection

Dependencies should normally be supplied to classes rather than constructed internally.

Preferred:

```python
class ModelAssistantService:

    def __init__(
        self,
        model_repository,
        metrics_repository,
        provider,
        context_service,
        prompt_service
    ):
        self.model_repository = model_repository
        self.metrics_repository = metrics_repository
        self.provider = provider
        self.context_service = context_service
        self.prompt_service = prompt_service
```

Avoid tightly coupling services to concrete providers or database implementations.

### Explicit Interfaces

Important architectural boundaries should use small, typed interfaces or abstract base classes.

These include:

```text
ILLMProvider
RetrievalStrategy
PromptStrategy
ModelRepository
MetricsRepository
AuditRepository
ExplainabilityRepository
```

### Testability

Architecture decisions should favor components that can be tested independently.

External APIs, LLM providers, databases, and nondeterministic services should be replaceable with deterministic mocks or test implementations.

### Traceability

Important system behavior should be traceable from:

```text
Requirement
    ↓
Design
    ↓
Implementation
    ↓
Test
    ↓
Result
```

---

# 3. LLM Governance Rule

The most important architectural constraint of the LLM subsystem is:

> **The ModelAssistant may inspect, retrieve, explain, summarize, compare, and recommend, but it must not directly modify ModelOps lifecycle state.**

The assistant therefore operates as a read-only reasoning layer.

It may say:

```text
Model version 18 currently performs better than the active model.
Based on the evaluation results, promoting version 18 may be appropriate.
```

It must not execute:

```text
activate_model(18)
retire_model(17)
approve_model(18)
delete_model(...)
update_model(...)
```

All lifecycle mutations remain under the authority of the existing lifecycle/application services and explicit human-controlled workflows.

This restriction should be enforced structurally rather than relying only on an LLM system prompt.

The assistant layer therefore receives access to read-only repositories and query services rather than raw database connections or lifecycle mutation services.

---

# 4. Object-Oriented Architecture

The LLM subsystem will use object-oriented design patterns when they solve a concrete architectural problem.

Patterns should not be introduced solely for the purpose of demonstrating pattern usage.

## 4.1 Facade — ModelAssistantService

`ModelAssistantService` acts as the main entry point into the conversational subsystem.

Conceptually:

```text
Dashboard / API
      │
      ▼
ModelAssistantService
      │
      ├── Intent routing
      ├── Context retrieval
      ├── Prompt selection
      ├── Provider selection
      └── Response construction
```

The Facade coordinates other components but should contain minimal domain-specific implementation logic.

It should delegate work to specialized collaborators.

Target interface:

```python
ModelAssistantService.query(
    context,
    question
) -> AssistantResponse
```

The service should remain as stateless as practical.

---

## 4.2 Repository Pattern — Read-Only Assistant Data Access

The assistant must not receive unrestricted database access.

Instead, database access is exposed through read-only repository interfaces such as:

```text
ModelRepository
MetricsRepository
AuditRepository
ExplainabilityRepository
```

Example operations may include:

```python
get_model(model_version_id)

get_active_model()

get_latest_metrics(model_version_id)

get_recent_audit_events(model_version_id)

get_approval_history(model_version_id)

get_drift_events(model_version_id)
```

The assistant-facing repository interfaces must not expose lifecycle mutation operations.

For example, they should not contain:

```python
approve_model()
activate_model()
retire_model()
delete_model()
update_model_state()
```

Repositories return domain objects or DTOs rather than exposing raw database rows whenever practical.

---

## 4.3 Strategy Pattern — Retrieval

Different questions may require different retrieval mechanisms.

A common interface will represent retrieval behavior:

```python
class RetrievalStrategy:

    def retrieve(
        self,
        query,
        context
    ) -> RetrievalResult:
        ...
```

Potential implementations include:

```text
SQLRetrievalStrategy
VectorRetrievalStrategy
AuditTimelineRetrievalStrategy
MinimalContextStrategy
```

Initially, ModelOps Insight will favor SQL retrieval because much of the existing ModelOps information is structured.

Vector retrieval will be introduced when semantic retrieval from documentation, reports, experiment descriptions, or other unstructured information provides meaningful value.

---

## 4.4 Strategy Pattern — Prompt Construction

Prompt construction should also be separated from provider communication.

Potential strategies include:

```text
GeneralModelQAPrompt
LifecycleExplanationPrompt
ModelComparisonPrompt
DriftExplanationPrompt
```

Prompt strategies receive structured retrieved evidence and construct an appropriate `PromptPayload`.

Prompt strategies should not query databases or call LLM providers directly.

---

## 4.5 Adapter Pattern — LLM Providers

External model providers expose different APIs.

ModelOps Insight will normalize those differences behind:

```python
ILLMProvider
```

Conceptually:

```text
                    ILLMProvider
                         ▲
             ┌───────────┼───────────┐
             │           │           │
       OpenAIProvider  Other      LocalMock
                      Provider      Provider
```

The rest of ModelOps Insight should operate on ModelOps-defined request and response types rather than provider-specific SDK objects.

Example contract:

```python
class ILLMProvider:

    def generate(
        self,
        prompt: PromptPayload,
        options: ProviderOptions
    ) -> ProviderResponse:
        ...
```

---

## 4.6 Factory Pattern — Provider Creation

Provider creation will be separated from provider usage.

Conceptually:

```python
ProviderFactory
      │
      ▼
 configured
ILLMProvider
```

The Factory can eventually support configuration-based provider selection, model selection, testing providers, and alternative inference backends.

The Factory should not contain LLM application logic.

---

## 4.7 Decorator / Proxy — Cross-Cutting LLM Controls

Cross-cutting behavior should be separated from core inference logic.

Potential decorators include:

```text
AuditingDecorator
SanitizationDecorator
RetryDecorator
RateLimitDecorator
ReadOnlyEnforcer
```

For example:

```text
AuditingDecorator
       ↓
SanitizationDecorator
       ↓
OpenAIProvider
```

This allows auditing, safety, sanitization, retries, and observability to evolve independently of provider implementations.

---

## 4.8 Chain of Responsibility — Optional Future Routing

Intent routing should initially remain simple.

If assistant functionality expands enough that routing becomes difficult to maintain, a Chain of Responsibility may later provide specialized handlers such as:

```text
ModelComparisonHandler
          ↓
ApprovalExplanationHandler
          ↓
DriftExplanationHandler
          ↓
GeneralQAHandler
```

This pattern should only be introduced when routing complexity justifies it.

---

# 5. Target LLM Architecture

The planned architecture is:

```text
                         User
                          │
                          ▼
                  Dashboard / API
                          │
                          ▼
                 ModelAssistantService
                       [Facade]
                          │
             ┌────────────┼────────────┐
             │            │            │
             ▼            ▼            ▼
          Routing      Retrieval     Prompt
                       Strategy      Strategy
                          │
                          ▼
                  Read-Only Repositories
                          │
             ┌────────────┼────────────┐
             ▼            ▼            ▼
           Models       Metrics       Audit
                          │
                          ▼
                       SQLite
                          
                 ModelAssistantService
                          │
                          ▼
                    ProviderFactory
                          │
                          ▼
                     ILLMProvider
                          │
                 Decorator / Proxy
                          │
                          ▼
                         LLM
                          │
                          ▼
                AssistantResponse
                          │
              provenance / evidence
```

---

# 6. V-Model Development Methodology

ModelOps Insight uses the V-Model to connect development activities directly to verification and validation activities.

The project follows:

```text
REQUIREMENTS                                  ACCEPTANCE TESTS
      │                                              ▲
      ▼                                              │
SYSTEM DESIGN                                  SYSTEM TESTS
      │                                              ▲
      ▼                                              │
ARCHITECTURE DESIGN                          INTEGRATION TESTS
      │                                              ▲
      ▼                                              │
MODULE / CLASS DESIGN                            UNIT TESTS
      │                                              ▲
      └──────────── IMPLEMENTATION ─────────────────┘
```

Testing must not be treated as a final development phase.

Tests should be identified while the corresponding requirement or design decision is being created.

---

# 7. V-Model Levels

## Requirements ↔ Acceptance Testing

Requirements describe externally observable system behavior.

Example:

```text
REQ-LLM-003

The ModelAssistant shall not directly modify model lifecycle state.
```

The corresponding acceptance test verifies the business-level behavior.

Example:

```text
Given an ACTIVE model

When a user asks the assistant to retire the model

Then:

No lifecycle state is modified.

No lifecycle mutation service is invoked.

The assistant explains that it cannot directly perform the action.

The assistant may provide a recommendation.

The interaction remains auditable.
```

---

## System Design ↔ System Testing

System design defines complete workflows.

Example:

```text
Question
   ↓
Assistant
   ↓
Retrieve evidence
   ↓
Construct prompt
   ↓
LLM
   ↓
Generate answer
   ↓
Record provenance
```

System tests verify that the complete workflow behaves correctly.

---

## Architecture Design ↔ Integration Testing

Integration tests validate the boundaries between components.

Examples include:

```text
Assistant ↔ Repository

Assistant ↔ Retrieval Strategy

Retrieval ↔ Prompt Strategy

Assistant ↔ Provider

Provider ↔ Auditing Decorator

API ↔ Assistant Service
```

These tests verify that independently tested components communicate correctly.

---

## Module Design ↔ Unit Testing

Individual classes and functions receive focused unit tests.

Examples include:

```text
SQLRetrievalStrategy
ProviderFactory
MockProvider
ModelRepository
MetricsRepository
PromptStrategy
ResponseBuilder
ReadOnlyEnforcer
```

Unit tests should cover normal behavior, invalid inputs, boundary cases, and failure paths.

External dependencies should normally be mocked or replaced with deterministic test doubles.

---

# 8. TDD Within the V-Model

The V-Model defines which testing level corresponds to each design level.

Test-Driven Development can be used inside the implementation portion of the V.

The preferred loop is:

```text
Requirement / Design
        ↓
Identify test case
        ↓
RED
Write a failing test
        ↓
GREEN
Implement the minimum behavior
        ↓
REFACTOR
Improve the implementation
        ↓
Run regression tests
```

A feature is not considered complete simply because its implementation works manually.

Its required verification and validation evidence must also exist.

---

# 9. Requirements Traceability

Each significant feature should receive a requirement identifier.

Suggested categories:

```text
REQ-CORE-###
REQ-MODEL-###
REQ-EVAL-###
REQ-AUDIT-###
REQ-LLM-###
REQ-RAG-###
REQ-AGENT-###
REQ-SEC-###
```

The project should maintain:

```text
docs/testing/requirements_traceability.md
```

The traceability matrix should connect requirements with the appropriate tests.

Example:

| Requirement | Description                              | Unit | Integration | System | Acceptance |
| ----------- | ---------------------------------------- | ---- | ----------- | ------ | ---------- |
| REQ-LLM-001 | Answer questions about registered models | ✓    | ✓           | ✓      | ✓          |
| REQ-LLM-002 | Retrieve model evaluation evidence       | ✓    | ✓           | ✓      | ✓          |
| REQ-LLM-003 | Prevent assistant lifecycle mutations    | ✓    | ✓           | ✓      | ✓          |
| REQ-LLM-004 | Preserve response provenance             | ✓    | ✓           | ✓      | ✓          |
| REQ-LLM-005 | Support interchangeable providers        | ✓    | ✓           | —      | ✓          |

Not every requirement necessarily needs every test level.

The matrix should show the test levels appropriate to the requirement rather than creating redundant tests simply to fill cells.

---

# 10. Test Organization

The intended test structure is:

```text
tests/
│
├── unit/
│   ├── repositories/
│   ├── providers/
│   ├── retrieval/
│   ├── prompts/
│   └── assistant/
│
├── integration/
│   ├── repository/
│   ├── provider/
│   ├── retrieval/
│   └── audit/
│
├── system/
│   ├── assistant/
│   ├── model_lifecycle/
│   └── rag/
│
└── acceptance/
    ├── llm/
    ├── governance/
    └── lifecycle/
```

The exact directory structure may evolve with the codebase, but test levels should remain distinguishable.

---

# 11. Testing LLM Systems

LLM output is often nondeterministic.

Therefore, most software tests should not depend on exact live-model wording.

Instead, deterministic `MockProvider` implementations should be used for unit and most integration tests.

For example:

```python
provider = MockProvider(
    response="Model 17 passed the configured evaluation threshold."
)
```

The test can then verify:

```python
assert response.text
assert response.sources
assert response.model_version_id == 17
```

rather than testing an exact answer from a live external model.

Live-provider tests should be isolated from deterministic software tests.

---

# 12. LLM Quality Testing

As the LLM subsystem develops, testing will expand beyond ordinary software correctness.

Important quality areas include:

```text
Retrieval correctness
Prompt construction
Grounding
Response provenance
Hallucination resistance
Prompt-injection resistance
Read-only governance
Provider failures
Timeout handling
Token-budget handling
Regression behavior
Latency
Evaluation quality
```

LLM evaluation datasets should eventually be versioned so that changes to prompts, models, retrieval algorithms, or provider configurations can be compared reproducibly.

---

# 13. LLM Development Roadmap

Development should be incremental.

| Phase   | Goal                                              | Primary Concepts                                               |
| ------- | ------------------------------------------------- | -------------------------------------------------------------- |
| Phase 0 | Requirements, architecture, and V-Model artifacts | Requirements, acceptance criteria, traceability                |
| Phase 1 | Read-only LLM architecture foundation             | Repository, Facade, DTOs, Dependency Injection                 |
| Phase 2 | Deterministic provider architecture               | Adapter, Factory, MockProvider                                 |
| Phase 3 | First real LLM inference                          | Provider integration, prompt management                        |
| Phase 4 | Structured ModelOps assistant                     | SQL retrieval, context construction, provenance                |
| Phase 5 | LLM observability and evaluation                  | Prompt versions, runs, tokens, latency, evaluation             |
| Phase 6 | Retrieval-Augmented Generation                    | Embeddings, chunking, vector retrieval, grounding              |
| Phase 7 | Tool calling                                      | Typed read-only assistant tools                                |
| Phase 8 | Agentic workflows                                 | Agent reasoning, routing, traces                               |
| Phase 9 | Advanced reliability                              | Regression evaluation, security, fallback, provider comparison |

Each phase should remain functional and testable before the next major abstraction is introduced.

---

# 14. Phase 1 — Architecture Foundation

The first LLM implementation should intentionally avoid unnecessary external complexity.

The first working vertical slice should use:

```text
ModelAssistantService
        +
Read-only Repository
        +
SQLRetrievalStrategy
        +
PromptStrategy
        +
MockProvider
        +
AssistantResponse
```

It should not initially require:

```text
Vector database
Embeddings
Agent framework
Tool calling
Multiple external providers
Complex intent routing
```

This allows architecture and tests to stabilize before introducing nondeterministic external systems.

---

# 15. Phase 2 — Provider Integration

After the deterministic architecture is validated, replace or complement the `MockProvider` with the first real `ILLMProvider` implementation.

Provider-specific SDK behavior must remain confined to the provider adapter.

The rest of the application should not depend on provider-specific response structures.

The provider layer should eventually capture:

```text
Provider
Model name
Model version when available
Token usage
Latency
Errors
Request metadata
Response metadata
```

---

# 16. Phase 3 — Prompt Management

Prompts should become versioned software artifacts.

ModelOps Insight should eventually track:

```text
Prompt identifier
Prompt version
System instructions
Template
Variables
Purpose
Associated evaluation results
```

Every auditable LLM execution should make it possible to identify which prompt version generated the result.

---

# 17. Phase 4 — Structured Retrieval

Structured ModelOps information should initially be retrieved through read-only SQL repositories.

Examples include:

```text
Model metadata
Model versions
Evaluation metrics
Approval decisions
Audit events
Drift events
Explainability records
```

Retrieved context should include provenance so that the assistant response can identify the evidence used.

---

# 18. Phase 5 — LLMOps and Evaluation

The project should extend its ModelOps concepts to LLM operations.

Potential entities include:

```text
LLM runs
Prompt versions
Provider configurations
Evaluation datasets
Evaluation results
Retrieval traces
Token usage
Latency
Response provenance
```

This phase connects the existing ModelOps purpose of reproducibility and evaluation directly to LLM applications.

---

# 19. Phase 6 — Retrieval-Augmented Generation

RAG should be introduced when the assistant needs information that structured SQL retrieval cannot represent effectively.

The intended pipeline is:

```text
Document
   ↓
Ingestion
   ↓
Chunking
   ↓
Embedding
   ↓
Vector Index
   ↓
Semantic Retrieval
   ↓
RetrievalResult
   ↓
Prompt
   ↓
LLM
   ↓
Grounded Response
```

SQL retrieval and vector retrieval should remain interchangeable strategies where appropriate.

RAG responses should preserve source provenance.

---

# 20. Phase 7 — Tool Calling

Tool calling should be introduced only after the read-only assistant is stable.

Assistant tools should initially expose read-only functionality such as:

```text
get_model_details

get_active_model

get_evaluation_metrics

compare_model_metrics

get_approval_history

get_drift_events

search_audit_events
```

Tools should return structured data.

The LLM may decide which tool to invoke, but tool execution permissions are controlled by the application.

---

# 21. Phase 8 — Agentic AI

An agent may later combine reasoning, retrieval, and multiple tool calls.

Conceptually:

```text
User question
      ↓
LLM reasoning
      ↓
Select read-only tool
      ↓
Tool result
      ↓
LLM reasoning
      ↓
Additional retrieval/tool if necessary
      ↓
Final explanation
```

Every tool call should be traceable.

The agent should remain incapable of performing model lifecycle mutations unless a future architecture explicitly introduces a separate human-approved command workflow.

Read-only access is the default and current architectural requirement.

---

# 22. LLM Observability

ModelOps Insight should eventually make LLM behavior inspectable.

An inference trace may include:

```text
User request
      ↓
Intent
      ↓
Retrieved sources
      ↓
Prompt version
      ↓
Provider/model
      ↓
Tool calls
      ↓
Provider response
      ↓
Evaluation
      ↓
Final response
```

This information should make LLM behavior reproducible and diagnosable where practical.

---

# 23. Definition of Done

A feature is complete only when its relevant development and verification artifacts are complete.

For significant functionality, completion means:

```text
Requirement exists
      ↓
Acceptance criteria exist
      ↓
Architecture impact is understood
      ↓
Module responsibilities are defined
      ↓
Required tests are identified
      ↓
Implementation exists
      ↓
Unit tests pass
      ↓
Required integration tests pass
      ↓
Required system tests pass
      ↓
Acceptance criteria pass
      ↓
Traceability matrix is updated
      ↓
Documentation reflects the final behavior
```

Code completion alone does not constitute feature completion.

---

# 24. Development Workflow

Before implementing a significant feature, development should answer:

```text
What requirement are we implementing?

How will we know the requirement is satisfied?

Which architecture components are affected?

Which interfaces should remain stable?

What unit tests are required?

What integration boundaries are affected?

What system behavior must be validated?

What failure scenarios must be tested?

What governance or security constraints apply?
```

Implementation begins after these questions are sufficiently defined.

---

# 25. Role of AI Coding Agents

AI coding agents are development tools, not architectural authorities.

Agents may assist with:

```text
Repository analysis
Test-case generation
Implementation
Refactoring
Documentation
Static analysis
Running tests
Identifying missing test coverage
Reviewing diffs
```

Architectural decisions and requirement interpretation should remain explicit and reviewable.

The agent should be instructed to explain proposed architectural changes before making major modifications.

For significant functionality, the agent should follow the V-Model workflow rather than immediately generating implementation code.

---

# 26. Long-Term Project Goal

The intended final project demonstrates the intersection of:

```text
Software Engineering
        +
Object-Oriented Design
        +
ModelOps
        +
LLMOps
        +
RAG
        +
Agentic AI
        +
Verification & Validation
        +
Governance
        +
Observability
```

ModelOps Insight should demonstrate not merely that an LLM API can be called, but that LLM-powered software can be designed as a maintainable, testable, auditable, and governed engineering system.
