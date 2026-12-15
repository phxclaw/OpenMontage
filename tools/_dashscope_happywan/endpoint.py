"""Workspace-domain endpoint and credential validation for HappyWan.

HappyWan is served only from the workspace-dedicated domain
``{WorkspaceId}.{region}.maas.aliyuncs.com``; the shared DashScope domain
(``dashscope.aliyuncs.com``) is not supported. There is deliberately no base
URL override: the host is always assembled from a validated workspace ID and a
region from the documented list, so the API key can never be sent elsewhere.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass

API_KEY_ENV = "DASHSCOPE_API_KEY"
WORKSPACE_ENV = "DASHSCOPE_WORKSPACE_ID"
REGION_ENV = "DASHSCOPE_REGION"

# Regions listed in the official API reference (verified 2026-12-15).
REGIONS = (
    "cn-beijing",
    "ap-southeast-1",
    "ap-northeast-1",
    "eu-central-1",
    "us-east-1",
    "cn-hongkong",
)

DOMAIN_SUFFIX = "maas.aliyuncs.com"
CREATE_PATH = "/api/v1/services/aigc/video-generation/video-synthesis"
TASK_PATH = "/api/v1/tasks/"
WORKSPACE_PLACEHOLDER = "{WorkspaceId}"

# One RFC 1123 DNS label: nothing that could add a dot, port, path or userinfo.
_WORKSPACE_PATTERN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")
_API_KEY_PATTERN = re.compile(r"[\x21-\x7e]{1,512}")
_TASK_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")


class ConfigError(ValueError):
    """Local configuration is missing or unsafe. Never contains a secret."""


@dataclass(frozen=True)
class Endpoint:
    """A validated workspace-dedicated HappyWan endpoint."""

    workspace_id: str
    region: str

    @property
    def base_url(self) -> str:
        return f"https://{self.workspace_id}.{self.region}.{DOMAIN_SUFFIX}"

    @property
    def create_url(self) -> str:
        return f"{self.base_url}{CREATE_PATH}"

    def task_url(self, task_id: str) -> str:
        return f"{self.base_url}{TASK_PATH}{validate_task_id(task_id)}"

    @property
    def masked_base_url(self) -> str:
        """Base URL safe for logs, dry runs and error messages."""
        return f"https://{WORKSPACE_PLACEHOLDER}.{self.region}.{DOMAIN_SUFFIX}"


def resolve_endpoint(env: Mapping[str, str] | None = None) -> Endpoint:
    """Build the endpoint from the environment, failing closed on any doubt."""
    source = os.environ if env is None else env
    workspace_id = source.get(WORKSPACE_ENV) or ""
    region = source.get(REGION_ENV) or ""

    if not workspace_id.strip():
        raise ConfigError(
            f"{WORKSPACE_ENV} is not set. HappyWan is only served from the "
            "workspace-dedicated domain, so the Model Studio workspace ID is required."
        )
    if not _WORKSPACE_PATTERN.fullmatch(workspace_id):
        raise ConfigError(
            f"{WORKSPACE_ENV} must be the bare workspace ID (letters, digits "
            "and hyphens only) - not a URL, a domain or the documentation placeholder."
        )
    if not region:
        raise ConfigError(
            f"{REGION_ENV} is not set. Use the region the model, endpoint and "
            f"API key all belong to: {', '.join(REGIONS)}."
        )
    if region not in REGIONS:
        raise ConfigError(
            f"{REGION_ENV} must be exactly one of: {', '.join(REGIONS)}."
        )
    return Endpoint(workspace_id=workspace_id, region=region)


def resolve_api_key(env: Mapping[str, str] | None = None) -> str:
    """Return the API key, validating its shape without ever echoing it."""
    source = os.environ if env is None else env
    api_key = source.get(API_KEY_ENV) or ""
    if not api_key.strip():
        raise ConfigError(f"{API_KEY_ENV} is not set.")
    if api_key.lower().startswith("bearer"):
        raise ConfigError(
            f"{API_KEY_ENV} must contain only the API key; remove the 'Bearer' prefix."
        )
    if not _API_KEY_PATTERN.fullmatch(api_key):
        raise ConfigError(
            f"{API_KEY_ENV} contains whitespace or non-ASCII characters; "
            "paste the key exactly as issued."
        )
    return api_key


def validate_task_id(task_id: object) -> str:
    """Reject anything that could change the path of the task query URL."""
    if not isinstance(task_id, str) or not _TASK_ID_PATTERN.fullmatch(task_id):
        raise ValueError("task_id is missing or invalid")
    return task_id
