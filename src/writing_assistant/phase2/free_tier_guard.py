import asyncio
import inspect
import os
from collections.abc import Awaitable, Callable, Collection, Iterator
from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch

import httpx


class FreeTierGuardError(RuntimeError):
    pass


class InfrastructurePause(RuntimeError):
    pass


ALLOWED_MODAL_PROFILES = frozenset({"haowjy", "jimmyhaoyao"})


def guard_modal_profile() -> None:
    profile = os.getenv("MODAL_PROFILE")
    if profile not in ALLOWED_MODAL_PROFILES:
        raise FreeTierGuardError(f"Forbidden or missing Modal profile: {profile!r}")


def workers_ai_credentials() -> tuple[str, str]:
    account = os.getenv("CF_WORKERS_AI_ACCOUNT_ID", "").strip()
    token = os.getenv("CF_WORKERS_AI_API_TOKEN", "").strip()
    if not (account.isalnum() and token):
        raise FreeTierGuardError("Missing dedicated CF_WORKERS_AI credentials")
    return account, token


def validate_url(url: str) -> httpx.URL:
    parsed = httpx.URL(url)
    if parsed.host.rstrip(".") == "api.fireworks.ai":
        raise FreeTierGuardError("Blocked Fireworks public inference endpoint")
    if parsed.scheme not in {"http", "https"} or not parsed.host or parsed.userinfo or parsed.query or parsed.fragment:
        raise FreeTierGuardError("Invalid sampling endpoint")
    return parsed


def guard_transfer(backend: str, url: str, permitted_uses: Collection[str]) -> None:
    endpoint = validate_url(url)
    if backend == "local_openai" and endpoint.host in {"localhost", "127.0.0.1"}:
        return
    if isinstance(permitted_uses, str) or "external_hosted_processing" not in permitted_uses:
        raise FreeTierGuardError("Missing external_hosted_processing permission")


# The owner must verify the exact saved step-0 path against the live free session,
# not just a cached run id or a checkpoint name.
CheckpointVerifier = Callable[[str], bool]


def require_checkpoint(model_path: str | None, verify_active_run: CheckpointVerifier | None) -> None:
    if not isinstance(model_path, str) or not model_path.strip():
        raise FreeTierGuardError("Missing step-0 checkpoint")
    if verify_active_run is None or verify_active_run(model_path) is not True:
        raise FreeTierGuardError("Not an owned checkpoint of an active free run")


@contextmanager
def guard_free_tier_sampling(
    client_class: type | None = None, *, verify_active_run: CheckpointVerifier | None = None,
    url: str | None = None,
) -> Iterator[None]:
    if url is not None:
        validate_url(url)
    if client_class is None:
        try:
            from fireworks.training.sdk import FiretitanServiceClient
        except ModuleNotFoundError as exc:
            if exc.name not in {"fireworks", "fireworks.training", "fireworks.training.sdk"}:
                raise
        else:
            client_class = FiretitanServiceClient

    def wrap(method):
        signature = inspect.signature(method)

        @wraps(method)
        def guarded(self, *args, **kwargs):
            bound = signature.bind_partial(self, *args, **kwargs)
            deployment_sampler = bound.arguments.get("deployment_sampler", kwargs.get("deployment_sampler"))
            if deployment_sampler is not None:
                raise FreeTierGuardError("External deployment_sampler is forbidden under free-tier guard")
            path = bound.arguments.get("model_path", kwargs.get("model_path"))
            if "model_path" not in signature.parameters and args and any(
                p.kind == inspect.Parameter.VAR_POSITIONAL for p in signature.parameters.values()
            ):
                path = args[0]
            require_checkpoint(path, verify_active_run)
            return method(self, *args, **kwargs)
        return guarded

    def block_deployment_sampler_for_model(self, *args, **kwargs):
        raise FreeTierGuardError("Blocked unguarded Fireworks deployment sampler for arbitrary model/URL")

    with ExitStack() as stack:
        if client_class is not None:
            for name in (
                "create_sampling_client",
                "create_sampling_client_async",
                "_create_sampling_client",
                "create_deployment_sampler",
            ):
                method = getattr(client_class, name, None)
                if method is not None:
                    stack.enter_context(patch.object(client_class, name, wrap(method)))
            for blocked_name in (
                "create_deployment_sampler_for_model",
                "create_inference_deployment_sampler",
            ):
                if getattr(client_class, blocked_name, None) is not None:
                    stack.enter_context(
                        patch.object(
                            client_class,
                            blocked_name,
                            block_deployment_sampler_for_model,
                        )
                    )
        yield


async def with_backoff[T](call: Callable[[], Awaitable[T]], *, sleep=asyncio.sleep) -> T:
    for delay in (1, 2, 4, None):
        try:
            return await call()
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if isinstance(exc, httpx.HTTPStatusError):
                status = exc.response.status_code
            if status in {401, 402, 403, 412}:
                raise FreeTierGuardError(f"Sampling stopped: HTTP {status}") from exc
            if not (status == 429 or (status and 500 <= status < 600)
                    or isinstance(exc, (httpx.TransportError, TimeoutError, ConnectionError))):
                raise
            if delay is None:
                raise InfrastructurePause("Sampling unavailable; resume this shard later") from exc
            await sleep(delay)
