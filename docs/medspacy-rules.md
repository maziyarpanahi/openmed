# Import medspaCy ConText cues

Use a local UTF-8 JSON file containing a `context_rules` array or a bare array.
Conversion requires no medspaCy installation. It reads JSON without resolving
callbacks, downloading models or modifying the global language registry.

```python
from openmed.interop.medspacy_rules import load_medspacy_rules

pack, losses = load_medspacy_rules("context_rules.json", language="en")
print(len(pack.negation), losses)
```

Review the counts before using the pack. Registering a pack replaces the
existing cues for that language. The returned pack contains only imported
literals, deduplicated in file order.

| medspaCy input | OpenMed field |
| --- | --- |
| NEGATED_EXISTENCE | negation |
| POSSIBLE_EXISTENCE or UNCERTAINTY | uncertainty |
| HISTORICAL, HYPOTHETICAL, RECENT | historical, hypothetical, recent |
| PSEUDO direction | pseudo_negation |
| TERMINATE direction | scope_terminators |

PSEUDO and TERMINATE take precedence over the ordinary category mapping.
BACKWARD and BIDIRECTIONAL also populate the shared `backward` list.
An omitted direction defaults to BIDIRECTIONAL. This is a cue vocabulary,
so exact per-rule direction and category-specific termination can be lost.
Set `token_boundaries=False` for substring matching.

Patterns, callbacks, family or experiencer rules and per-rule scope restrictions
are skipped. A family rule with a token pattern increments both `family` and
`pattern`. Malformed entries and unsupported categories or directions are
also counted. The report contains only fixed reason names and counts.
Unreadable files, invalid JSON and missing rule arrays raise `ValueError`.
