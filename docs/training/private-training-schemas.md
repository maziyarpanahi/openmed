# Private-training JSON schemas

External coordinators and air-gapped clients can validate the structure of
private-training metadata against versioned Draft 2020-12 JSON Schemas.
OpenMed exports one self-contained catalog covering round lifecycle, round
scheduling, round status, dense update metadata, and aggregate metric envelopes.

The catalog is import-light and deterministic. Each schema:

- has a unique, version-bound `urn:openmed:training:` identifier;
- uses only fragment-local references and requires no external resolution;
- pins `additionalProperties: false` and exact schema-version constants;
- binds enum values, field sets and individual bounds to the Python sources;
- renders byte-identically, so it can be embedded in offline artifacts.

The schemas describe public JSON projections. They never read model contents,
tensors, gradients, client identifiers, or local metrics. Metric schemas reject
released values in suppressed participant bands, enforce uncertainty presence,
exclude confidence endpoints, and constrain count and rate fields. Status
schemas enforce state-specific reason codes and suppressed participant counts.

## Catalog

```python
from openmed.training.private_training_schemas import (
    build_private_training_schemas,
    build_schema,
    render_private_training_schemas,
    render_schema,
)

catalog = build_private_training_schemas()
# keys: federated_round_lifecycle, federated_round_schedule,
#       federated_round_status, federated_update_metadata,
#       federated_aggregate_metric
lifecycle = build_schema("federated_round_lifecycle")
stable = render_private_training_schemas()
```

Each builder returns a fresh mapping. Mutating an export cannot affect later
builds. Unknown names raise `PrivateTrainingSchemaError` without echoing input.

## Experimental round-manifest schema

The catalog also has one experimental entry, `federated_round_manifest`, for
the [federated round manifests](federated-round-manifests.md) a site checks
before it runs anything. It lives in
`EXPERIMENTAL_PRIVATE_TRAINING_SCHEMA_BUILDERS`, outside the stable catalog:

```python
from openmed.training.private_training_schemas import (
    build_private_training_schemas,
    build_schema,
    render_private_training_schemas,
)

manifest_schema = build_schema("federated_round_manifest")
everything = build_private_training_schemas(include_experimental=True)
stable = render_private_training_schemas()  # unchanged, no experimental entry
```

The default `build_private_training_schemas()` and
`render_private_training_schemas()` output is byte-identical to the stable
catalog. Experimental work never changes an embedded stable artifact. The
manifest schema has a `$comment` marking it experimental, and it may change
in a minor release until private learning reaches general availability.

The schema binds the manifest's field sets at every level, the schema
version, the digest pattern, the optimizer and example-count-band enums, and
the numeric bounds to the Python sources. It embeds the stable schedule and
update-parameter subschemas without their `$id`, so everything resolves
offline. Building it imports the experimental manifest module, while
importing the catalog module and building the stable catalog do not.

These checks stay in the Python validator
(`FederatedRoundManifest.from_dict()` and `verify_round_manifest()`):

- round binding: round 0 has no previous digest, and later rounds must name
  one;
- a clipping norm is set exactly when the update policy requires clipping;
- noise requires clipping, and a budget requires noise;
- the quorum is at least the minimum group size, and the maximum cohort is
  at least the quorum;
- the parameter element budget;
- digest drift against a trusted reference, and protocol-profile binding.

## Offline structural validation

Reject non-finite JSON literals and overflowing floats at the parsing boundary.
Enable format checking for calendar-valid schedule timestamps, and use a
registry that rejects external fetches:

```python
import json
import math

from jsonschema import Draft202012Validator
from referencing import Registry
from openmed.training.private_training_schemas import build_schema


def reject_nonfinite(value):
    raise ValueError("non-finite JSON number")


def parse_finite_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("non-finite JSON number")
    return parsed


def reject_remote_resolution(uri):
    raise ValueError("external schema resolution is disabled")


raw_json = '{"schema_version":"openmed.training.federated_round.v1","state":"collecting"}'
payload = json.loads(
    raw_json, parse_constant=reject_nonfinite, parse_float=parse_finite_float
)
validator = Draft202012Validator(
    build_schema("federated_round_lifecycle"),
    registry=Registry(retrieve=reject_remote_resolution),
    format_checker=Draft202012Validator.FORMAT_CHECKER,
)
validator.validate(payload)
```

## Semantic validation

Schema validation is the first gate. Draft 2020-12 cannot express arbitrary
comparisons or arithmetic between fields. Python constructors and validators
remain required for schedule ordering and phase durations, count thresholds
and completion bands, sorted digest references, clipping and interval ordering,
shape products, total element counts, unique parameter names and update-policy
compatibility. JSON Schema also treats integral numbers such as `1.0` as
integers, while some Python contracts require actual `int` values.

For aggregate metrics, pass the structurally validated mapping to
`FederatedMetricEnvelope.from_dict(payload)`. For updates, use
`FederatedUpdateMetadata.from_dict(payload, policy=policy)` with the caller's
local `FederatedUpdatePolicy`. For lifecycle, scheduling and round status,
construct them through the existing Python APIs from validated aggregate
inputs. All these checks run locally; no schema registry or network is needed.
