"""Offline generation from a genuine D6 rerank and pinned source context."""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from uuid import uuid4

from src.evaluation.benchmark import RagArm
from src.evaluation.experiments import Artifact, ContextSpan, Receipt, Stage
from src.evaluation.production_adapters import OfflineDeadlineRunner, TimedValue
from src.evaluation.production_protocol import (
    Invocation,
    Operation,
    PhysicalReceipt,
    ProductionExecutionPlan,
    PublicExecutionInput,
)
from src.generation.answers import (
    GenerationRequest,
    MockAnswerProvider,
    assemble_context,
)
from src.retrieval.hybrid import HybridResults
from src.retrieval.rerank import FakeScorer, Reranker
from src.schemas.generation import (
    AnswerClaim,
    GeneratedAnswer,
    UserQuery,
    validate_answer,
)
from src.schemas.repository import SourceFile, SourceID
from src.schemas.retrieval import CodeChunk


@dataclass(frozen=True, slots=True)
class ScriptedAnswerProvider:
    """Synthetic claims with citations addressed by context position."""

    claims: tuple[tuple[str, tuple[int, ...]], ...]

    def generate(self, request: GenerationRequest) -> str:
        if type(self.claims) is not tuple:
            raise ValueError("expected immutable scripted claims")
        claims = []
        for text, indexes in self.claims:
            if type(indexes) is not tuple or any(
                type(i) is not int or not 0 <= i < len(request.sources) for i in indexes
            ):
                raise ValueError("scripted citation is outside the selected context")
            claims.append(
                AnswerClaim(
                    text=text,
                    evidence_ids=[
                        request.sources[i].evidence.evidence_id for i in indexes
                    ],
                )
            )
        return GeneratedAnswer(
            answer_id=request.answer_id, query_id=request.query.query_id, claims=claims
        ).model_dump_json()


def synthetic_token_count(text: str) -> int:
    """Count fixture words and punctuation, independently of provider telemetry."""
    return len(re.findall(r"\w+|[^\w\s]", text))


@dataclass(frozen=True, slots=True)
class GenerationAttempt:
    invocation: Invocation
    physical_receipt: PhysicalReceipt
    outcome: str
    remaining_ns_at_start: int
    synthetic_tokens: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class OfflineGeneration:
    case_id: str
    arm: RagArm
    request_json: str
    artifact_json: str | None
    attempts: tuple[GenerationAttempt, ...]
    disposition: str

    @property
    def artifact(self) -> Artifact | None:
        if self.artifact_json is None:
            return None
        return Artifact.model_validate_json(self.artifact_json)


def generate_offline(
    plan: ProductionExecutionPlan,
    case_id: str,
    arm: RagArm,
    hybrid: HybridResults,
    *,
    provider: MockAnswerProvider | ScriptedAnswerProvider,
    chunks: Mapping[SourceID, CodeChunk],
    files: Mapping[SourceID, SourceFile],
    source_texts: Mapping[SourceID, str],
    runner: OfflineDeadlineRunner,
    case_started_ns: int,
    max_chars: int,
) -> OfflineGeneration:
    """Generate for the legacy hybrid ranking lane, with one receipt per provider start."""
    if arm is not RagArm.HYBRID or type(hybrid) is not HybridResults:
        raise ValueError(
            "offline generation requires a genuine legacy hybrid ranking lane"
        )
    if type(provider) not in (MockAnswerProvider, ScriptedAnswerProvider):
        raise ValueError("expected a supported offline provider")
    if type(case_started_ns) is not int or not 0 <= case_started_ns <= runner.now_ns():
        raise ValueError("invalid case start")
    initial = json.loads(PublicExecutionInput(plan, case_id, arm).to_json())["initial"]
    query = UserQuery.model_validate(initial["query"])
    config = plan.arm_config(arm)
    files = dict(files)
    source_texts = dict(source_texts)
    chunks = dict(chunks)
    if any(key != chunk.chunk_id for key, chunk in chunks.items()):
        raise ValueError("chunk inventory key mismatch")
    ranked = Reranker(
        query.revision, chunks=chunks.values(), files=files, source_texts=source_texts
    ).rerank(
        query,
        FakeScorer(),
        hybrid=hybrid,
        top_k=config.top_k,
        shortlist_size=config.top_k,
    )
    request = assemble_context(
        query,
        ranked,
        answer_id=uuid4(),
        chunks=chunks,
        files=files,
        source_texts=source_texts,
        max_chars=max_chars,
        max_candidates=config.top_k,
    )
    request_json = request.model_dump_json()
    context = tuple(
        ContextSpan(evidence=row.evidence, text=row.text) for row in request.sources
    )
    evidence = {row.evidence.evidence_id: row.evidence for row in context}
    if len(evidence) != len(context):
        raise ValueError("generation context contains duplicate source spans")
    inputs = synthetic_token_count(request_json)
    budget = initial["budget"]
    if not context or inputs > budget["context_token_limit"]:
        return OfflineGeneration(
            case_id, arm, request_json, None, (), "context_unavailable"
        )

    case_deadline = case_started_ns + plan.budget.case_deadline_ns
    max_attempts = min(config.max_model_calls, plan.budget.generation_retries + 1)
    attempts = []
    for _ in range(max_attempts):
        now = runner.now_ns()
        deadline = min(case_deadline, now + plan.budget.generation_deadline_ns)
        if now >= deadline:
            break
        started = None
        duplicate = False
        returned = None

        def invoke(deadline: int = deadline) -> str:
            nonlocal started, duplicate, returned
            if started is not None:
                duplicate = True
                raise ValueError("generation dispatched twice")
            now = runner.now_ns()
            if not case_started_ns <= now < deadline:
                raise TimeoutError("generation budget exhausted")
            started = now
            returned = provider.generate(
                GenerationRequest.model_validate_json(request_json)
            )
            return returned

        outcome = "success"
        answer = None
        usage = None
        try:
            reply = runner.run_before(deadline, invoke)
            if runner.now_ns() > deadline:
                raise TimeoutError("generation timed out")
            if (
                started is None
                or duplicate
                or type(reply) is not TimedValue
                or type(reply.value) is not str
                or reply.value != returned
            ):
                raise ValueError("invalid generation dispatch response")
            answer = GeneratedAnswer.model_validate_json(reply.value)
            if answer.answer_id != request.answer_id:
                raise ValueError("provider returned a different answer identity")
            validate_answer(
                answer, query, evidence=evidence, files=files, source_texts=source_texts
            )
            outputs = synthetic_token_count(reply.value)
            if (
                outputs > budget["max_output_tokens"]
                or inputs + outputs > budget["max_model_tokens"]
            ):
                raise ValueError("synthetic output exceeds the configured allowance")
            usage = (inputs, outputs)
        except TimeoutError:
            outcome = "timeout"
        except (OSError, RuntimeError):
            outcome = "provider_failure"
        except (ValueError, TypeError):
            outcome = "invalid_output"
        if started is None:
            return OfflineGeneration(
                case_id, arm, request_json, None, tuple(attempts), outcome
            )
        end = runner.now_ns()
        if end < started:
            raise ValueError("offline clock moved backwards")
        call = Invocation(
            invocation_id=uuid4(),
            operation=Operation.GENERATE,
            offset_ns=started - case_started_ns,
            retry_of=attempts[-1].invocation.invocation_id if attempts else None,
        )
        physical = PhysicalReceipt(
            invocation_id=call.invocation_id,
            receipt=Receipt(
                stage=Stage.MODEL,
                accepted=outcome == "success",
                latency_ns=end - started,
            ),
        )
        attempts.append(
            GenerationAttempt(call, physical, outcome, deadline - started, usage)
        )
        if outcome == "success":
            artifact = Artifact(query=query, context=context, answer=answer)
            return OfflineGeneration(
                case_id,
                arm,
                request_json,
                artifact.model_dump_json(),
                tuple(attempts),
                outcome,
            )
    return OfflineGeneration(
        case_id,
        arm,
        request_json,
        None,
        tuple(attempts),
        attempts[-1].outcome if attempts else "timeout",
    )
