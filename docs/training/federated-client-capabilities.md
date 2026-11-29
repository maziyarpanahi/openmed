# Federated client capabilities

!!! note "Experimental"
    `openmed.training.federated.capabilities` is part of experimental private
    learning. It may change in a minor release until general availability,
    targeted for OpenMed 7.0. See
    [Experimental APIs](../compliance/api-deprecation-policy.md#experimental-apis).

A capability envelope tells a coordinator what one client can run, without
saying anything about the data the site holds. `FederatedClientCapabilities`
is a frozen, versioned record. It has no field for a site identifier, path,
endpoint, exact example count, local metric, hardware detail or example.
Strict parsing rejects any field it does not define, so an over-disclosing
report fails closed instead of being silently trimmed.

```python
from openmed.training.federated.capabilities import (
    FederatedAdapterFormat,
    FederatedClientCapabilities,
    FederatedPrivacyLimits,
    FederatedResourceClass,
    FederatedTrainingBackend,
    example_count_band,
    require_profile_support,
)
from openmed.training.federated.protocol import (
    DEFAULT_FEDERATED_PROTOCOL_PROFILE,
    FederatedMechanism,
)

capabilities = FederatedClientCapabilities(
    protocol_versions=("v1",),
    mechanisms=tuple(FederatedMechanism),
    training_backends=(FederatedTrainingBackend.TORCH,),
    adapter_formats=(FederatedAdapterFormat.DENSE,),
    resource_class=FederatedResourceClass.MEDIUM,
    deterministic_kernels=True,
    example_count_band=example_count_band(2500),  # computed on the site
    privacy_limits=FederatedPrivacyLimits(
        minimum_group_size=10,
        requires_clipping=True,
        requires_dp_noise=True,
        max_epsilon=8.0,
        max_delta=1e-6,
    ),
)
report = capabilities.to_json()  # what the site sends
require_profile_support(capabilities, DEFAULT_FEDERATED_PROTOCOL_PROFILE)
```

## Fields

| Field | Rule |
| --- | --- |
| `schema_version` | Exactly `openmed.training.federated.client_capabilities.v1`. |
| `protocol_versions` | One to eight unique versions such as `v1`, matching the [protocol profile](federated-protocol-profile.md) versions. |
| `mechanisms` | Supported `FederatedMechanism` values. Every v1 required mechanism must be present. |
| `training_backends` | One or more of `torch`, `mlx`, `onnx`, `coreml`. |
| `adapter_formats` | Currently only `dense`, the format the released [update metadata](federated-update-metadata.md) accepts. |
| `resource_class` | One coarse compute class: `small`, `medium`, `large` or `xlarge`. |
| `deterministic_kernels` | Whether the client can run deterministic kernels. |
| `example_count_band` | `below_100`, `100_to_999`, `1000_to_9999`, `10000_to_99999` or `100000_or_more`. |
| `privacy_limits` | The limits below. |

Set-valued fields are stored sorted, so `to_json()` is byte-stable and
`digest` (a domain-separated `sha256:` reference) does not depend on input
order. `example_count_band()` turns an exact count into its band on the site,
so the exact count never has to leave it.

### Privacy limits

`FederatedPrivacyLimits` records what the site insists on:

- `minimum_group_size`: the smallest group the site accepts for any release,
  between 5 (the default minimum group size) and 10,000.
- `requires_clipping`: updates must be L2 clipped.
- `requires_dp_noise`: rounds must add Gaussian noise. This implies clipping
  and needs `max_epsilon` (0 < epsilon <= 100) and `max_delta`
  (0 < delta <= 0.001).

A budget without noise is rejected. So is an envelope whose limits need a
mechanism the client does not list, for example noise without
`gaussian_dp_noise`.

## Rejections

Every rejection raises `FederatedCapabilityError` with a stable `code` from
`FEDERATED_CAPABILITY_ERROR_CODES` and a message that never contains submitted
values. For example, `invalid_fields` means a missing or extra field, including
any identifying one, and `inconsistent_privacy_limits` means the limits
contradict each other or the declared mechanisms. `from_json()` also limits
input to 16 KiB and rejects duplicate keys and non-finite numbers.

`require_profile_support()` checks the envelope against a protocol profile. It
raises `unsupported_protocol_version` when the client does not support the
profile's version, and `privacy_limits_not_allowed` when the profile does not
allow a mechanism the site requires. Comparing an envelope with one round's
requirements, such as a backend or a resource class, is the job of the planned
capability-compatibility preflight (#2982). Its field names
`training_backends`, `adapter_formats`, `resource_class` and
`deterministic_kernels`, and their values, match this envelope.

An enrollment record binds a site to the `digest` of its envelope; see
[Federated site lifecycle](federated-site-lifecycle.md). A changed envelope
takes effect only through a signed renegotiation.

Run the offline checks with:

```sh
uv run --frozen --extra dev python -m pytest tests/unit/training/federated/test_capabilities.py -q
```
