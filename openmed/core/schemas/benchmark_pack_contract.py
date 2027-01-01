"""Public registry registration for the packaged benchmark manifest schema."""

from openmed.core.schemas.contract_registry import (
    SchemaContract,
    SchemaContractRegistry,
)


def register_schema_contracts(registry: SchemaContractRegistry) -> None:
    """Register the versioned metadata-only benchmark pack contract."""
    registry.register(
        SchemaContract(
            name="benchmark_pack",
            schema_id="https://openmed.dev/schemas/benchmark-pack/1.0.0",
            owner="evaluation",
            stability="experimental",
            declared_version="1.0.0",
            kind="file",
            source="openmed/core/schemas/json/benchmark_pack.schema.json",
        )
    )
