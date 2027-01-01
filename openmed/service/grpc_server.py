"""gRPC service surface for OpenMed analysis and de-identification.

Every server built here installs
:class:`~openmed.service.grpc_policy.GrpcSecurityInterceptor` ahead of any
caller interceptors and applies the message-size limits of its
:class:`~openmed.service.grpc_policy.GrpcLimits`.

``Deidentify`` responses and the final ``StreamDeidentify`` message carry a
value-free :class:`PolicyReceipt` built exactly as the REST routes build theirs
and signed with the same receipt key settings
(``OPENMED_SERVICE_RECEIPT_SIGNING_*``). :func:`policy_receipt_to_dict` turns
the message back into the canonical JSON envelope for
:func:`~openmed.core.schemas.policy_receipt.verify_policy_receipt`.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from concurrent import futures
from typing import Any, Callable, Optional

import grpc
from google.protobuf import struct_pb2

from openmed.core.capabilities import capability_descriptor
from openmed.core.deidentification_receipt import (
    OUTPUT_TEXT_DIGEST,
    content_digest_hasher,
)
from openmed.core.policy import canonical_policy_name, load_policy
from openmed.core.schemas.evidence_ref import EvidenceRef
from openmed.core.schemas.span import parse_span_evidence
from openmed.core.streaming import deidentify_stream

from .app import (
    _analyze_payload,
    _pii_deidentify_payload,
    _pii_extract_payload,
    _with_deidentification_receipt,
)
from .compatibility import (
    CURRENT_CONTRACT,
    PEER_CONTRACT_METADATA_KEY,
    peer_contract_decision,
)
from .drain import (
    SHUTTING_DOWN,
    CallAdmission,
    DrainContext,
    DrainParticipant,
    PhaseResult,
    ServiceShuttingDownError,
    resolve_drain_coordinator,
)
from .grpc_health import ReadinessGrpcServer
from .grpc_policy import (
    REASON_INTERNAL_ERROR,
    REASON_INVALID_REQUEST,
    REASON_MODEL_NOT_SERVED,
    GrpcLimits,
    GrpcPolicyError,
    GrpcSecurityInterceptor,
    GrpcServicePolicy,
    abort_rpc,
    listener_client_ca_certificates,
    require_authenticated_listener,
    validate_grpc_rpc_policies,
)
from .grpc_security import (
    GrpcCredentialReloader,
    GrpcListener,
    GrpcServerCredentials,
    GrpcStartupError,
    GrpcTLSConfig,
    bind_grpc_listener,
    resolve_grpc_listener,
)
from .proto.generated import openmed_pb2, openmed_pb2_grpc
from .receipts import (
    RECEIPT_MEMBER,
    receipt_issued_at,
    receipt_signing_keyring_from_env,
    stream_deidentification_receipt,
)
from .runtime import ModelNotServedError, ServiceRuntime
from .schemas import AnalyzeRequest, PIIDeidentifyRequest, PIIExtractRequest
from .signing_keys import SigningKey, SigningKeyError, SigningKeyResolver

DEFAULT_GRPC_ADDRESS = "127.0.0.1:50051"
DEFAULT_GRPC_MAX_WORKERS = 10
GRPC_RETRY_PUSHBACK_METADATA_KEY = "grpc-retry-pushback-ms"
GRPC_RETRYABLE_METADATA_KEY = "openmed-retryable"


class OpenMedGrpcServicer(openmed_pb2_grpc.OpenMedServiceServicer):
    """Synchronous grpcio servicer backed by the shared service runtime."""

    def __init__(
        self,
        runtime: ServiceRuntime | None = None,
        *,
        limits: GrpcLimits | None = None,
        admission: CallAdmission | None = None,
        receipt_signing_keyring: SigningKeyResolver | None = None,
    ) -> None:
        """Create the servicer.

        Args:
            runtime: Shared service runtime; defaults to ``ServiceRuntime.from_env``.
            limits: Text and stream budgets checked before any parsing or
                model work; defaults to :meth:`GrpcLimits.from_env`.
            admission: Admission gate shared with the drain coordinator. Once
                it closes, new calls end with ``UNAVAILABLE`` and a retry hint.
            receipt_signing_keyring: Keyring whose active key signs policy
                receipts; defaults to the ``OPENMED_SERVICE_RECEIPT_SIGNING_*``
                settings the REST service reads. Without one, receipts are
                unsigned.

        Raises:
            SigningKeyError: If the receipt signing settings are inconsistent.
        """
        self.runtime = runtime or ServiceRuntime.from_env()
        self.limits = (
            limits if limits is not None else GrpcLimits.from_env(runtime=self.runtime)
        )
        self.admission = admission or CallAdmission()
        self.receipt_signing = (
            receipt_signing_keyring
            if receipt_signing_keyring is not None
            else receipt_signing_keyring_from_env()
        )

    def Analyze(self, request, context):
        """Run the OpenMed analyze endpoint over gRPC."""
        return self._unary(context, lambda: self._analyze(request))

    def Extract(self, request, context):
        """Run the OpenMed PII extraction endpoint over gRPC."""
        return self._unary(context, lambda: self._extract(request))

    def Deidentify(self, request, context):
        """Run the OpenMed de-identification endpoint over gRPC."""
        return self._unary(context, lambda: self._deidentify(request))

    def StreamDeidentify(self, request, context):
        """Stream redacted text fragments for chunked de-identification.

        Chunk count, chunk size, total text and the caller's ``max_buffer``
        are checked against the server limits before chunks are joined,
        parsed, or handed to a model. A stream opened after drain closes
        admission ends with ``UNAVAILABLE``; one still open at the drain
        boundary stops before its next event.
        """
        _abort_incompatible_peer(context)
        if not self.admission.try_enter(streaming=True):
            _abort_shutting_down(context, self.admission.retry_after_seconds)
        try:
            yield from self._stream_deidentify(request, context)
        finally:
            self.admission.leave(streaming=True)

    def GetCapabilities(self, request, context):
        """Return the canonical capability descriptor of this server.

        The response carries the same fields and digest as REST
        ``GET /v1/capabilities`` for the same runtime, loads no model, and
        never contains hostnames, paths or environment values.
        """
        del request
        return self._unary(
            context,
            lambda: capabilities_response(
                capability_descriptor(served_models=self.runtime.served_model_ids())
            ),
        )

    def _unary(self, context: grpc.ServicerContext, operation: Callable[[], Any]):
        # Refuse incompatible peers before admission, parsing or model work.
        _abort_incompatible_peer(context)
        if not self.admission.try_enter():
            _abort_shutting_down(context, self.admission.retry_after_seconds)
        try:
            return _run_unary(context, operation)
        finally:
            self.admission.leave()

    def _stream_deidentify(self, request, context):
        try:
            chunks = self.limits.stream_chunks(request)
            max_buffer = self.limits.stream_buffer(request.max_buffer)
            fallback_text = "".join(chunks) if chunks else request.request.text
            payload = _parse_request(
                lambda proto: _deidentify_request_from_proto(
                    proto,
                    fallback_text=fallback_text,
                ),
                request.request,
            )
        except GrpcPolicyError as exc:
            abort_rpc(context, exc.reason)
        except ValueError:
            abort_rpc(context, REASON_INVALID_REQUEST)
        try:
            signing_key = self._receipt_signing_key()
            policy_profile = (
                load_policy(canonical_policy_name(payload.policy))
                if payload.policy
                else None
            )
        except _ReceiptKeyUnavailable:
            abort_rpc(context, REASON_INTERNAL_ERROR)
        except ValueError:
            abort_rpc(context, REASON_INVALID_REQUEST)
        receipt = _StreamReceipt(payload, policy_profile, signing_key)

        # Admission failures (warm-pool capacity, an open circuit breaker, a
        # model loader error) map exactly as they do for unary RPCs; nothing
        # may escape to grpcio, which would reflect the exception text.
        try:
            model_key = self.runtime.begin_model_request(payload.model_name)
        except ModelNotServedError:
            abort_rpc(context, REASON_MODEL_NOT_SERVED)
        except ServiceShuttingDownError as exc:
            _abort_shutting_down(context, exc.retry_after_seconds)
        except ValueError:
            abort_rpc(context, REASON_INVALID_REQUEST)
        except Exception:
            abort_rpc(context, REASON_INTERNAL_ERROR)
        terminated = False
        events = None
        try:
            events = deidentify_stream(
                chunks,
                max_buffer=max_buffer,
                method=payload.method,
                model_name=payload.model_name,
                confidence_threshold=payload.confidence_threshold,
                keep_year=payload.keep_year,
                **(
                    {}
                    if payload.shift_dates is None
                    else {"shift_dates": payload.shift_dates}
                ),
                date_shift_days=payload.date_shift_days,
                keep_mapping=payload.keep_mapping,
                config=self.runtime.config,
                use_smart_merging=payload.use_smart_merging,
                lang=payload.lang,
                normalize_accents=payload.normalize_accents,
                use_safety_sweep=payload.use_safety_sweep,
                loader=self.runtime.get_loader(),
                policy=payload.policy,
            )
            for event in events:
                if self.admission.streams_terminating:
                    # Drain boundary: drop the unsent event and never flush the
                    # core buffer, so no unsafe partial tail reaches the client.
                    terminated = True
                    break
                response = _stream_response(event)
                receipt.observe(response)
                if response.final:
                    # The receipt rides on the final message only; a stream
                    # that fails ends with a status and carries none.
                    response.receipt.CopyFrom(
                        policy_receipt_message(receipt.build(event))
                    )
                yield response
        except ValueError:
            abort_rpc(context, REASON_INVALID_REQUEST)
        except Exception:
            abort_rpc(context, REASON_INTERNAL_ERROR)
        finally:
            close = getattr(events, "close", None)
            if callable(close):
                close()
            self.runtime.finish_model_request(model_key, payload.keep_alive)
        if terminated:
            self.admission.record_terminated_stream()
            _abort_shutting_down(context, self.admission.retry_after_seconds)

    def _analyze(self, request) -> openmed_pb2.AnalyzeResponse:
        self.limits.check_text(request.text)
        payload = _parse_request(_analyze_request_from_proto, request)
        return _analyze_response(
            self.runtime.run_model_request(
                payload.model_name,
                payload.keep_alive,
                lambda: _analyze_payload(payload, self.runtime),
            )
        )

    def _extract(self, request) -> openmed_pb2.ExtractResponse:
        self.limits.check_text(request.text)
        payload = _parse_request(_extract_request_from_proto, request)
        return _extract_response(
            self.runtime.run_model_request(
                payload.model_name,
                payload.keep_alive,
                lambda: _pii_extract_payload(payload, self.runtime),
            )
        )

    def _deidentify(self, request) -> openmed_pb2.DeidentifyResponse:
        self.limits.check_text(request.text)
        payload = _parse_request(_deidentify_request_from_proto, request)
        # Resolve the receipt key before inference, as REST does, so an
        # unavailable keyring fails the call without running the model.
        signing_key = self._receipt_signing_key()
        body = self.runtime.run_model_request(
            payload.model_name,
            payload.keep_alive,
            lambda: _pii_deidentify_payload(payload, self.runtime),
        )
        # The same helper builds the REST receipt, so both surfaces return the
        # same receipt for the same input.
        return _deidentify_response(
            _with_deidentification_receipt(signing_key, payload, body)
        )

    def _receipt_signing_key(self) -> Optional[SigningKey]:
        """Return the active receipt key, or ``None`` when unconfigured."""
        if self.receipt_signing is None:
            return None
        try:
            return self.receipt_signing.current().signing_key()
        except SigningKeyError:
            raise _ReceiptKeyUnavailable() from None


class GrpcDrainParticipant(DrainParticipant):
    """Drain gRPC unary calls and server streams within the drain budget.

    Admission closes first, so new calls get ``UNAVAILABLE`` with a
    ``grpc-retry-pushback-ms`` hint while the port stays open. In-flight calls
    may finish until the settle deadline; open streams then stop at their next
    event boundary with the same typed status. The flush phase finally calls
    ``server.stop(grace)`` with the remaining budget.

    Args:
        admission: Admission gate shared with the servicer.
        server: Optional server to stop during the flush phase.
    """

    category = "grpc"
    priority = 30

    def __init__(
        self, admission: CallAdmission, server: grpc.Server | None = None
    ) -> None:
        super().__init__()
        self.admission = admission
        self.server = server
        self._initial = 0

    def stop_admission(self, ctx: DrainContext) -> PhaseResult:
        """Refuse new unary and streaming calls."""
        self._initial = self.admission.active
        self.admission.close()
        return PhaseResult()

    async def finish_in_flight(self, ctx: DrainContext) -> PhaseResult:
        """Wait for calls, then end streams that outlive the settle deadline."""
        admission = self.admission
        await ctx.wait_until(
            lambda: admission.active == 0, deadline=ctx.settle_deadline
        )
        if admission.active_streams:
            admission.terminate_streams()
        await ctx.wait_until(lambda: admission.active == 0)
        terminated = admission.terminated_streams
        unfinished = admission.active
        return PhaseResult.from_counts(
            completed=max(self._initial - terminated - unfinished, 0),
            cancelled=terminated,
            unfinished=unfinished,
        )

    async def flush(self, ctx: DrainContext) -> PhaseResult | None:
        """Stop the server, giving stragglers the remaining flush budget."""
        if self.server is None:
            return None
        stopped = self.server.stop(grace=ctx.remaining())
        try:
            await ctx.run_blocking(stopped.wait)
        except TimeoutError:
            return PhaseResult.from_counts(unfinished=max(self.admission.active, 1))
        return PhaseResult.from_counts(completed=1)

    def outstanding(self) -> int:
        """Return in-flight calls and open streams."""
        return self.admission.active


def create_grpc_server(
    *,
    runtime: ServiceRuntime | None = None,
    max_workers: int = DEFAULT_GRPC_MAX_WORKERS,
    interceptors: Sequence[grpc.ServerInterceptor] = (),
    policy: GrpcServicePolicy | None = None,
    listener: GrpcListener | None = None,
    options: Sequence[tuple[str, Any]] = (),
    admission: CallAdmission | None = None,
    receipt_signing_keyring: SigningKeyResolver | None = None,
) -> ReadinessGrpcServer:
    """Create an unbound grpcio server with OpenMed and not-serving health.

    The server always runs :class:`GrpcSecurityInterceptor` first, then the
    caller's interceptors, and applies the policy's message-size limits. Hosts
    bind a listener with
    :func:`openmed.service.grpc_security.bind_grpc_listener`, then call
    ``preload_runtime`` once the listener is up and ``begin_drain`` before a
    coordinated shutdown.

    The server joins the runtime's drain coordinator, so draining the runtime
    (for example from the REST lifespan) closes gRPC admission at the same time
    as REST and GraphQL, and health reports not serving as soon as readiness
    drops.

    Args:
        runtime: Shared service runtime; defaults to ``ServiceRuntime.from_env``.
        max_workers: Worker threads for the synchronous server.
        interceptors: Extra server interceptors applied to every RPC, in order,
            after authentication and admission.
        policy: Authentication, throttle and budget policy; defaults to
            :meth:`GrpcServicePolicy.from_env`, which reads the same
            environment as the REST service.
        listener: The listener this server will be bound to. When given, a
            listener that other hosts can reach is refused unless the policy
            authenticates callers, and a mutual-TLS listener's client CAs
            enable certificate principals.
        options: Extra grpcio channel arguments, such as the connection-age
            options from :meth:`GrpcCredentialReloader.server_options`. They
            are applied after the policy's message-size limits.
        admission: Optional admission gate to share with other surfaces.
        receipt_signing_keyring: Keyring whose active key signs the policy
            receipts on ``Deidentify`` and ``StreamDeidentify``; defaults to
            the ``OPENMED_SERVICE_RECEIPT_SIGNING_*`` settings.

    Returns:
        A server with no listener whose standard health service reports not
        serving until ``preload_runtime`` succeeds.

    Raises:
        GrpcStartupError: ``grpc_auth_required`` when ``listener`` is
            reachable from other hosts and nothing authenticates callers.
    """
    validate_grpc_rpc_policies()
    runtime = runtime if runtime is not None else ServiceRuntime.from_env()
    policy = (
        policy if policy is not None else GrpcServicePolicy.from_env(runtime=runtime)
    )
    if listener is not None:
        require_authenticated_listener(listener, policy)
    security = GrpcSecurityInterceptor(
        policy,
        client_ca_certificates=listener_client_ca_certificates(listener),
    )
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=max_workers),
        interceptors=(security, *interceptors),
        options=(*policy.limits.server_options(), *options),
    )
    servicer = OpenMedGrpcServicer(
        runtime,
        limits=policy.limits,
        admission=admission,
        receipt_signing_keyring=receipt_signing_keyring,
    )
    openmed_pb2_grpc.add_OpenMedServiceServicer_to_server(servicer, server)
    readiness = ReadinessGrpcServer(
        server,
        servicer.runtime,
        openmed_pb2.DESCRIPTOR.services_by_name["OpenMedService"].full_name,
    )
    try:
        coordinator = resolve_drain_coordinator(servicer.runtime)
    except TypeError:
        coordinator = None
    if coordinator is not None:
        coordinator.on_readiness_lost(readiness.begin_drain)
        coordinator.register(GrpcDrainParticipant(servicer.admission, readiness))
    return readiness


def serve(
    address: str = DEFAULT_GRPC_ADDRESS,
    *,
    runtime: ServiceRuntime | None = None,
    max_workers: int = DEFAULT_GRPC_MAX_WORKERS,
    tls: GrpcTLSConfig | GrpcServerCredentials | GrpcCredentialReloader | None = None,
    allow_insecure_remote_dev: bool = False,
    interceptors: Sequence[grpc.ServerInterceptor] = (),
    policy: GrpcServicePolicy | None = None,
    options: Sequence[tuple[str, Any]] = (),
) -> ReadinessGrpcServer:
    """Validate the listener, bind it, start, preload, and publish serving health.

    The default address is loopback-only plaintext. Any non-loopback address
    requires ``tls`` unless ``allow_insecure_remote_dev`` is set under the
    ``dev`` or ``test`` profile, and a non-loopback TLS listener also needs
    caller authentication: service API keys or JWTs, or mutual TLS. Health
    remains not serving if the runtime preload fails or once drain begins.

    Args:
        address: The gRPC bind address. Defaults to ``127.0.0.1:50051``.
        runtime: Shared service runtime; defaults to ``ServiceRuntime.from_env``.
        max_workers: Worker threads for the synchronous server.
        tls: Server TLS files, pre-validated credentials, or a
            :class:`GrpcCredentialReloader` whose credentials can be reloaded
            for new connections without a restart. Supplying a client CA
            enables mutual TLS.
        allow_insecure_remote_dev: Development-only override for plaintext on
            a non-loopback address; refused outside ``dev``/``test``.
        interceptors: Extra server interceptors applied to every RPC, in order,
            after authentication and admission.
        policy: Authentication, throttle and budget policy; defaults to
            :meth:`GrpcServicePolicy.from_env`.
        options: Extra grpcio channel arguments. A reloader's
            connection-age options are appended automatically.

    Returns:
        A started server that is listening on the requested address.

    Raises:
        GrpcStartupError: Before serving, when the listener policy refuses the
            configuration, credentials are invalid, a reachable listener has
            no caller authentication, or binding fails.
        RuntimeError: If the runtime preload fails; the server is stopped.
    """
    listener = resolve_grpc_listener(
        address,
        tls=tls,
        allow_insecure_remote_dev=allow_insecure_remote_dev,
        profile=runtime.profile if runtime is not None else None,
    )
    server_options = tuple(options)
    if isinstance(tls, GrpcCredentialReloader):
        server_options += tls.server_options()
    server = create_grpc_server(
        runtime=runtime,
        max_workers=max_workers,
        interceptors=interceptors,
        policy=policy,
        listener=listener,
        options=server_options,
    )
    try:
        bind_grpc_listener(server, listener)
    except GrpcStartupError:
        server.stop(None)
        raise
    server.start()
    try:
        server.preload_runtime()
    except RuntimeError:
        server.stop(0).wait()
        raise
    return server


def _abort_shutting_down(
    context: grpc.ServicerContext, retry_after_seconds: float
) -> None:
    """End a call with ``UNAVAILABLE`` plus a standard retry pushback hint."""
    setter = getattr(context, "set_trailing_metadata", None)
    if callable(setter):
        setter(
            (
                (
                    GRPC_RETRY_PUSHBACK_METADATA_KEY,
                    str(max(int(round(retry_after_seconds * 1000)), 0)),
                ),
                (GRPC_RETRYABLE_METADATA_KEY, "true"),
            )
        )
    context.abort(grpc.StatusCode.UNAVAILABLE, SHUTTING_DOWN)


def _peer_rejection(context: Any) -> tuple[grpc.StatusCode, str] | None:
    """Return a typed refusal for an announced peer outside the window."""
    metadata = getattr(context, "invocation_metadata", None)
    if not callable(metadata):
        return None
    values = [
        value for key, value in (metadata() or ()) if key == PEER_CONTRACT_METADATA_KEY
    ]
    if not values:
        return None
    decision = peer_contract_decision(CURRENT_CONTRACT, values)
    if decision.compatible:
        return None
    if decision.code == "peer_contract_malformed":
        return grpc.StatusCode.INVALID_ARGUMENT, decision.code
    return grpc.StatusCode.FAILED_PRECONDITION, decision.code


def _abort_incompatible_peer(context: Any) -> None:
    rejection = _peer_rejection(context)
    if rejection is not None:
        context.abort(*rejection)


def capabilities_response(
    descriptor: Mapping[str, Any],
) -> openmed_pb2.CapabilitiesResponse:
    """Convert a capability descriptor into its typed protobuf response.

    Args:
        descriptor: A descriptor from
            :func:`openmed.core.capabilities.capability_descriptor`.

    Returns:
        The response message, field for field, digest included.
    """
    return openmed_pb2.CapabilitiesResponse(
        schema=str(descriptor["schema"]),
        schema_version=int(descriptor["schema_version"]),
        backends=[
            openmed_pb2.CapabilityBackend(
                name=str(item["name"]),
                extra=str(item["extra"]),
                available=bool(item["available"]),
            )
            for item in descriptor["backends"]
        ],
        surfaces=[
            openmed_pb2.CapabilitySurface(
                name=str(item["name"]), available=bool(item["available"])
            )
            for item in descriptor["surfaces"]
        ],
        served_models=[str(item) for item in descriptor["served_models"]],
        schema_versions=[
            openmed_pb2.CapabilitySchemaVersion(
                name=str(item["name"]), version=int(item["version"])
            )
            for item in descriptor["schema_versions"]
        ],
        policy_profiles=[str(item) for item in descriptor["policy_profiles"]],
        digest=str(descriptor["digest"]),
    )


class _ReceiptKeyUnavailable(Exception):
    """The configured receipt signing key could not be read."""


class _StreamReceipt:
    """Accumulate value-free stream facts for the final message's receipt."""

    def __init__(
        self,
        payload: PIIDeidentifyRequest,
        policy_profile: Any,
        signing_key: Optional[SigningKey],
    ) -> None:
        self.payload = payload
        self.policy_profile = policy_profile
        self.signing_key = signing_key
        self.fragments = 0
        secret = signing_key.secret if signing_key is not None else None
        self.output = (
            content_digest_hasher(secret, OUTPUT_TEXT_DIGEST)
            if secret is not None
            else None
        )

    def observe(self, response: Any) -> None:
        text = response.redacted_text
        if text:
            self.fragments += 1
            if self.output is not None:
                self.output.update(text.encode("utf-8"))

    def build(self, event: Any) -> Mapping[str, Any]:
        payload = self.payload
        profile = self.policy_profile
        return stream_deidentification_receipt(
            input_text=payload.text,
            output_digest=(
                f"hmac-sha256:{self.output.hexdigest()}"
                if self.output is not None
                else None
            ),
            spans=tuple(getattr(event, "spans", ()) or ()),
            completed=True,
            failure_code=None,
            chunks=self.fragments,
            method="shift_dates" if payload.shift_dates else payload.method,
            policy=profile,
            language=payload.lang,
            model_name=payload.model_name,
            use_safety_sweep=bool(
                payload.use_safety_sweep
                or (profile is not None and profile.safety_sweep_mandatory)
            ),
            # DeidentifyStreamResponse has no mapping field, so a gRPC
            # stream never returns one.
            mapping_returned=False,
            issued_at=receipt_issued_at(time.time()),
            signing_key=self.signing_key,
        ).to_dict()


def _run_unary(context: grpc.ServicerContext, operation: Callable[[], Any]) -> Any:
    try:
        return operation()
    except _ReceiptKeyUnavailable:
        abort_rpc(context, REASON_INTERNAL_ERROR)
    except ServiceShuttingDownError as exc:
        _abort_shutting_down(context, exc.retry_after_seconds)
    except GrpcPolicyError as exc:
        abort_rpc(context, exc.reason)
    except ModelNotServedError:
        abort_rpc(context, REASON_MODEL_NOT_SERVED)
    except ValueError:
        abort_rpc(context, REASON_INVALID_REQUEST)
    except Exception:
        abort_rpc(context, REASON_INTERNAL_ERROR)


def _parse_request(factory: Callable[[Any], Any], request: Any) -> Any:
    try:
        return factory(request)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Invalid request") from exc


def _analyze_request_from_proto(request) -> AnalyzeRequest:
    payload = _request_payload(
        request,
        (
            "model_name",
            "confidence_threshold",
            "group_entities",
            "aggregation_strategy",
            "sentence_detection",
            "sentence_language",
            "sentence_clean",
            "use_fast_tokenizer",
            "keep_alive",
        ),
    )
    return AnalyzeRequest(**payload)


def _extract_request_from_proto(request) -> PIIExtractRequest:
    payload = _request_payload(
        request,
        (
            "model_name",
            "confidence_threshold",
            "use_smart_merging",
            "lang",
            "normalize_accents",
            "keep_alive",
        ),
    )
    return PIIExtractRequest(**payload)


def _deidentify_request_from_proto(
    request,
    *,
    fallback_text: str | None = None,
) -> PIIDeidentifyRequest:
    payload = _request_payload(
        request,
        (
            "method",
            "model_name",
            "confidence_threshold",
            "keep_year",
            "shift_dates",
            "date_shift_days",
            "keep_mapping",
            "policy",
            "use_smart_merging",
            "use_safety_sweep",
            "lang",
            "normalize_accents",
            "keep_alive",
        ),
        fallback_text=fallback_text,
    )
    return PIIDeidentifyRequest(**payload)


def _request_payload(
    request,
    optional_fields: Sequence[str],
    *,
    fallback_text: str | None = None,
) -> dict[str, Any]:
    text = request.text if request.text else fallback_text
    payload: dict[str, Any] = {"text": text}
    for field_name in optional_fields:
        if _has_field(request, field_name):
            payload[field_name] = getattr(request, field_name)
    return payload


def _has_field(message, field_name: str) -> bool:
    try:
        return bool(message.HasField(field_name))
    except ValueError:
        return getattr(message, field_name) is not None


def _optional_text(message, field_name: str) -> str | None:
    if _has_field(message, field_name):
        value = getattr(message, field_name)
        if value != "":
            return str(value)
    return None


def _analyze_response(payload: Mapping[str, Any]) -> openmed_pb2.AnalyzeResponse:
    response = openmed_pb2.AnalyzeResponse(
        text=str(payload.get("text") or ""),
        model_name=str(payload.get("model_name") or ""),
        timestamp=str(payload.get("timestamp") or ""),
    )
    _copy_optional_float(response, "processing_time", payload.get("processing_time"))
    response.metadata.CopyFrom(_struct_from_mapping(payload.get("metadata") or {}))
    response.entities.extend(
        _entity_prediction(entity) for entity in payload.get("entities") or ()
    )
    response.spans.extend(_openmed_span(span) for span in payload.get("spans") or ())
    return response


def _extract_response(payload: Mapping[str, Any]) -> openmed_pb2.ExtractResponse:
    response = openmed_pb2.ExtractResponse(
        text=str(payload.get("text") or ""),
        model_name=str(payload.get("model_name") or ""),
        timestamp=str(payload.get("timestamp") or ""),
    )
    _copy_optional_float(response, "processing_time", payload.get("processing_time"))
    response.metadata.CopyFrom(_struct_from_mapping(payload.get("metadata") or {}))
    response.entities.extend(
        _entity_prediction(entity) for entity in payload.get("entities") or ()
    )
    response.spans.extend(_openmed_span(span) for span in payload.get("spans") or ())
    return response


def _deidentify_response(
    payload: Mapping[str, Any],
) -> openmed_pb2.DeidentifyResponse:
    response = openmed_pb2.DeidentifyResponse(
        original_text=str(payload.get("original_text") or ""),
        deidentified_text=str(payload.get("deidentified_text") or ""),
        method=str(payload.get("method") or ""),
        timestamp=str(payload.get("timestamp") or ""),
        num_entities_redacted=int(payload.get("num_entities_redacted") or 0),
    )
    response.metadata.CopyFrom(_struct_from_mapping(payload.get("metadata") or {}))
    response.pii_entities.extend(
        _pii_entity(entity) for entity in payload.get("pii_entities") or ()
    )
    response.spans.extend(_openmed_span(span) for span in payload.get("spans") or ())
    mapping = payload.get("mapping")
    if isinstance(mapping, Mapping):
        response.mapping.CopyFrom(_struct_from_mapping(mapping))
    receipt = payload.get(RECEIPT_MEMBER)
    if isinstance(receipt, Mapping):
        response.receipt.CopyFrom(policy_receipt_message(receipt))
    return response


def policy_receipt_message(receipt: Mapping[str, Any]) -> openmed_pb2.PolicyReceipt:
    """Convert a canonical policy receipt JSON object to its protobuf message.

    Args:
        receipt: ``PolicyReceipt.to_dict()`` output.

    Returns:
        The ``openmed.service.v1.PolicyReceipt`` message. JSON nulls become
        unset optional or message fields.
    """

    message = openmed_pb2.PolicyReceipt(
        schema_version=int(receipt.get("schema_version") or 0),
        receipt_type=str(receipt.get("receipt_type") or ""),
        decision=str(receipt.get("decision") or ""),
        reason_codes=[str(code) for code in receipt.get("reason_codes") or ()],
    )
    for name in ("source_schema", "issued_at"):
        value = receipt.get(name)
        if value is not None:
            setattr(message, name, str(value))
    policy = receipt.get("policy")
    if isinstance(policy, Mapping):
        message.policy.policy_id = str(policy.get("policy_id") or "")
        for name in ("version", "digest"):
            if policy.get(name) is not None:
                setattr(message.policy, name, str(policy[name]))
    for name, value in (receipt.get("counts") or {}).items():
        message.counts[str(name)] = int(value)
    for member in ("count_bands", "digests", "labels"):
        target = getattr(message, member)
        for name, value in (receipt.get(member) or {}).items():
            target[str(name)] = str(value)
    for name, value in (receipt.get("flags") or {}).items():
        message.flags[str(name)] = bool(value)
    for item in receipt.get("evidence") or ():
        evidence = message.evidence.add(
            schema_version=int(item.get("schema_version") or 0),
            kind=str(item.get("kind") or ""),
            evidence_type=str(item.get("evidence_type") or ""),
            digest=str(item.get("digest") or ""),
        )
        for name in ("media_type", "evidence_schema", "locator"):
            if item.get(name) is not None:
                setattr(evidence, name, str(item[name]))
        location = item.get("location")
        if isinstance(location, Mapping):
            evidence.location.start = int(location.get("start") or 0)
            evidence.location.end = int(location.get("end") or 0)
    signature = receipt.get("signature")
    if isinstance(signature, Mapping):
        message.signature.algorithm = str(signature.get("algorithm") or "")
        message.signature.key_id = str(signature.get("key_id") or "")
        message.signature.value = str(signature.get("value") or "")
    return message


def policy_receipt_to_dict(message: Any) -> dict[str, Any]:
    """Convert a ``PolicyReceipt`` message back to the canonical JSON object.

    The result equals the ``PolicyReceipt.to_dict()`` output the server
    signed, so
    :func:`~openmed.core.schemas.policy_receipt.verify_policy_receipt` checks
    it directly.

    Args:
        message: An ``openmed.service.v1.PolicyReceipt`` message.

    Returns:
        The canonical receipt JSON object.
    """

    def optional(owner: Any, name: str) -> Optional[str]:
        return getattr(owner, name) if owner.HasField(name) else None

    evidence = []
    for item in message.evidence:
        ref: dict[str, Any] = {
            "schema_version": item.schema_version,
            "kind": item.kind,
            "evidence_type": item.evidence_type,
            "digest": item.digest,
        }
        for name in ("media_type", "evidence_schema", "locator"):
            if item.HasField(name):
                ref[name] = getattr(item, name)
        if item.HasField("location"):
            ref["location"] = {
                "start": item.location.start,
                "end": item.location.end,
            }
        evidence.append(ref)
    return {
        "count_bands": dict(message.count_bands),
        "counts": {name: int(value) for name, value in message.counts.items()},
        "decision": message.decision,
        "digests": dict(message.digests),
        "evidence": evidence,
        "flags": {name: bool(value) for name, value in message.flags.items()},
        "issued_at": optional(message, "issued_at"),
        "labels": dict(message.labels),
        "policy": (
            {
                "digest": optional(message.policy, "digest"),
                "policy_id": message.policy.policy_id,
                "version": optional(message.policy, "version"),
            }
            if message.HasField("policy")
            else None
        ),
        "reason_codes": list(message.reason_codes),
        "receipt_type": message.receipt_type,
        "schema_version": message.schema_version,
        "signature": (
            {
                "algorithm": message.signature.algorithm,
                "key_id": message.signature.key_id,
                "value": message.signature.value,
            }
            if message.HasField("signature")
            else None
        ),
        "source_schema": optional(message, "source_schema"),
    }


def _stream_response(event: Any) -> openmed_pb2.DeidentifyStreamResponse:
    response = openmed_pb2.DeidentifyStreamResponse(
        redacted_text=str(getattr(event, "redacted_text", "")),
        final=bool(getattr(event, "final", False)),
    )
    response.spans.extend(_openmed_span(span) for span in getattr(event, "spans", ()))
    audit_record = getattr(event, "audit_record", None)
    if isinstance(audit_record, Mapping):
        response.audit_record.CopyFrom(_struct_from_mapping(audit_record))
    return response


def _entity_prediction(item: Any) -> openmed_pb2.EntityPrediction:
    data = _plain_mapping(item)
    message = openmed_pb2.EntityPrediction(
        text=str(data.get("text") or ""),
        label=str(data.get("label") or ""),
        confidence=float(data.get("confidence") or 0.0),
    )
    _copy_optional_int(message, "start", data.get("start"))
    _copy_optional_int(message, "end", data.get("end"))
    message.metadata.CopyFrom(_struct_from_mapping(data.get("metadata") or {}))
    return message


def _pii_entity(item: Any) -> openmed_pb2.PIIEntity:
    data = _plain_mapping(item)
    message = openmed_pb2.PIIEntity(
        text=str(data.get("text") or ""),
        label=str(data.get("label") or ""),
        entity_type=str(data.get("entity_type") or data.get("label") or ""),
        confidence=float(data.get("confidence") or 0.0),
    )
    _copy_optional_int(message, "start", data.get("start"))
    _copy_optional_int(message, "end", data.get("end"))
    _copy_optional_text(message, "redacted_text", data.get("redacted_text"))
    _copy_optional_text(message, "canonical_label", data.get("canonical_label"))
    message.sources.extend(str(source) for source in data.get("sources") or ())
    message.evidence.CopyFrom(_struct_from_mapping(data.get("evidence") or {}))
    _copy_optional_float(message, "threshold", data.get("threshold"))
    _copy_optional_text(message, "action", data.get("action"))
    _copy_optional_text(message, "surrogate", data.get("surrogate"))
    _copy_optional_text(message, "reversible_id", data.get("reversible_id"))
    message.metadata.CopyFrom(_struct_from_mapping(data.get("metadata") or {}))
    return message


def _openmed_span(item: Any) -> openmed_pb2.OpenMedSpan:
    data = _plain_mapping(item)
    message = openmed_pb2.OpenMedSpan(
        schema_version=int(data.get("schema_version") or 1),
        doc_id=str(data.get("doc_id") or ""),
        start=int(data.get("start") or 0),
        end=int(data.get("end") or 0),
        text_hash=str(data.get("text_hash") or ""),
        entity_type=str(data.get("entity_type") or ""),
        canonical_label=str(data.get("canonical_label") or ""),
        action=str(data.get("action") or "keep"),
    )
    _copy_optional_text(message, "policy_label", data.get("policy_label"))
    message.regulatory_tags.extend(
        str(tag) for tag in data.get("regulatory_tags") or ()
    )
    _copy_optional_float(message, "score", data.get("score"))
    _copy_optional_text(message, "detector", data.get("detector"))
    message.evidence.extend(
        _evidence_ref(ref) for ref in parse_span_evidence(data.get("evidence"))
    )
    _copy_optional_text(message, "replacement", data.get("replacement"))
    _copy_optional_text(message, "reversible_id", data.get("reversible_id"))
    _copy_optional_text(message, "section", data.get("section"))
    message.metadata.CopyFrom(_struct_from_mapping(data.get("metadata") or {}))
    return message


def _evidence_ref(ref: EvidenceRef) -> openmed_pb2.EvidenceRef:
    """Return the typed protobuf form of one span evidence locator."""
    message = openmed_pb2.EvidenceRef(
        schema_version=ref.schema_version,
        kind=ref.kind,
        evidence_type=ref.evidence_type,
        digest=ref.digest,
    )
    _copy_optional_text(message, "media_type", ref.media_type)
    _copy_optional_text(message, "evidence_schema", ref.evidence_schema)
    _copy_optional_text(message, "locator", ref.locator)
    if ref.location is not None:
        message.location.start = int(ref.location["start"])
        message.location.end = int(ref.location["end"])
    return message


def _copy_optional_text(message: Any, field_name: str, value: Any) -> None:
    if value is not None:
        setattr(message, field_name, str(value))


def _copy_optional_int(message: Any, field_name: str, value: Any) -> None:
    if value is not None:
        setattr(message, field_name, int(value))


def _copy_optional_float(message: Any, field_name: str, value: Any) -> None:
    if value is not None:
        setattr(message, field_name, float(value))


def _struct_from_mapping(value: Mapping[str, Any]) -> struct_pb2.Struct:
    structure = struct_pb2.Struct()
    if value:
        structure.update(_json_safe(value))
    return structure


def _plain_mapping(item: Any) -> dict[str, Any]:
    if hasattr(item, "to_dict") and callable(item.to_dict):
        item = item.to_dict()
    if isinstance(item, Mapping):
        return dict(item)
    return dict(vars(item))


def _json_safe(value: Mapping[str, Any]) -> dict[str, Any]:
    safe: dict[str, Any] = {}
    for key, item in value.items():
        safe[str(key)] = _json_safe_value(item)
    return safe


def _json_safe_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


__all__ = [
    "DEFAULT_GRPC_ADDRESS",
    "DEFAULT_GRPC_MAX_WORKERS",
    "GRPC_RETRYABLE_METADATA_KEY",
    "GRPC_RETRY_PUSHBACK_METADATA_KEY",
    "GrpcDrainParticipant",
    "OpenMedGrpcServicer",
    "create_grpc_server",
    "policy_receipt_message",
    "policy_receipt_to_dict",
    "serve",
]
