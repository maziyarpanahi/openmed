"""Schema contracts for packaged ``*.schema.json`` files.

Each entry of :data:`PACKAGED_SCHEMA_CONTRACTS` registers one packaged schema
file with :mod:`openmed.core.schemas.contract_registry` as a ``file``
contract. The ``$id`` and declared version are written out here, not read
from the file, so :meth:`SchemaContractRegistry.check` catches a schema that
drifts from its registration. The module is standard-library only and reads
no file until a contract is checked.
"""

from __future__ import annotations

from typing import Final

from openmed.core.schemas.contract_registry import (
    SchemaContract,
    SchemaContractRegistry,
)

PACKAGED_SCHEMA_CONTRACTS: Final[tuple[SchemaContract, ...]] = (
    SchemaContract(
        name="privacy_proxy_config",
        schema_id="https://openmed.life/schemas/privacy_proxy_config.schema.json",
        owner="privacy-proxy",
        stability="experimental",
        declared_version="1",
        kind="file",
        source="openmed/core/schemas/json/privacy_proxy_config.schema.json",
    ),
)
"""Packaged schema files registered in the default contract registry."""


def register_schema_contracts(registry: SchemaContractRegistry) -> None:
    """Register every packaged schema contract in ``registry``.

    Args:
        registry: Registry to populate, normally
            :func:`openmed.core.schemas.contract_registry.default_schema_contract_registry`.

    Raises:
        SchemaContractError: If a name or id is already registered.
    """

    for contract in PACKAGED_SCHEMA_CONTRACTS:
        registry.register(contract)


__all__ = ["PACKAGED_SCHEMA_CONTRACTS", "register_schema_contracts"]
