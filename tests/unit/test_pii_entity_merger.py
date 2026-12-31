"""Tests for PII entity merger with context-aware scoring."""

import re

import pytest

from openmed.core.pii_entity_merger import (
    ADJACENT_SPAN_FAMILIES,
    PII_PATTERNS,
    PIIPattern,
    calculate_dominant_label,
    find_context_words,
    find_semantic_units,
    is_labelled_value,
    merge_adjacent_identifier_spans,
    merge_entities_with_semantic_units,
    validate_luhn,
    validate_npi,
    validate_phone_us,
    validate_ssn,
)


class TestValidators:
    """Test validation functions."""

    def test_validate_ssn_valid(self):
        """Test valid SSN."""
        assert validate_ssn("123-45-6789") == True
        assert validate_ssn("123 45 6789") == True

    def test_validate_ssn_invalid(self):
        """Test invalid SSN patterns."""
        assert validate_ssn("000-45-6789") == False  # Area code 000
        assert validate_ssn("666-45-6789") == False  # Area code 666
        assert validate_ssn("123-00-6789") == False  # Group 00
        assert validate_ssn("123-45-0000") == False  # Serial 0000
        assert validate_ssn("900-45-6789") == False  # Area code starts with 9

    def test_validate_phone_us_valid(self):
        """Test valid US phone numbers."""
        assert validate_phone_us("(555) 123-4567") == True
        assert validate_phone_us("555-123-4567") == True
        assert validate_phone_us("5551234567") == True
        assert validate_phone_us("1-555-123-4567") == True

    def test_validate_phone_us_invalid(self):
        """Test invalid US phone numbers."""
        assert validate_phone_us("(055) 123-4567") == False  # Area code starts with 0
        assert validate_phone_us("(155) 123-4567") == False  # Area code starts with 1
        assert validate_phone_us("555-023-4567") == False  # Exchange starts with 0
        assert validate_phone_us("555-123-456") == False  # Too short

    def test_validate_luhn_valid(self):
        """Test valid credit card numbers with Luhn checksum."""
        # Valid test credit card numbers
        assert validate_luhn("4532015112830366") == True  # Visa
        assert validate_luhn("6011111111111117") == True  # Discover

    def test_validate_luhn_invalid(self):
        """Test invalid credit card numbers."""
        assert validate_luhn("4532015112830367") == False  # Wrong checksum
        assert validate_luhn("1234567890123456") == False  # Wrong checksum

    def test_validate_npi_valid(self):
        """Test valid NPI numbers."""
        # Valid NPI with correct checksum
        assert validate_npi("1234567893") == True

    def test_validate_npi_invalid(self):
        """Test invalid NPI numbers."""
        assert validate_npi("1234567890") == False  # Wrong checksum
        assert validate_npi("123456789") == False  # Too short


class TestContextDetection:
    """Test context word detection."""

    def test_find_context_words_found(self):
        """Test finding context words near entity."""
        text = "Patient SSN: 123-45-6789"
        # SSN is at positions 13-24
        assert find_context_words(text, 13, 24, ["ssn", "social security"]) == True

    def test_find_context_words_not_found(self):
        """Test when context words are not present."""
        text = "Patient ID: 123-45-6789"
        assert find_context_words(text, 12, 23, ["ssn", "social security"]) == False

    def test_find_context_words_outside_window(self):
        """Test context words outside the search window."""
        text = "A" * 150 + "SSN" + "B" * 150 + "123-45-6789"
        ssn_start = 303
        ssn_end = 314
        # SSN keyword is 150 chars away, outside default 100-char window
        assert (
            find_context_words(text, ssn_start, ssn_end, ["ssn"], context_window=100)
            == False
        )
        # But found with larger window
        assert (
            find_context_words(text, ssn_start, ssn_end, ["ssn"], context_window=200)
            == True
        )

    def test_find_context_words_word_boundary(self):
        """Test that context matching respects word boundaries."""
        text = "Assignment number: 123-45-6789"
        # Should NOT match "ssn" inside "assignment"
        assert find_context_words(text, 19, 30, ["ssn"]) == False

    @pytest.mark.parametrize(
        "text",
        [
            "NIN 12345678901",
            "Patient NIN: 12345678901",
            "nin #12345678901",
            "NIN - 12345678901",
            "NIN \u206612345678901\u2069",
            "ቁጥር፡ 12345678901",
        ],
    )
    def test_is_labelled_value_accepts_label_separators(self, text):
        start = text.index("12345678901")

        assert is_labelled_value(text, start, ["nin", "ቁጥር"])

    @pytest.mark.parametrize(
        "text",
        [
            # The keyword labels a different value or sits elsewhere nearby.
            "NIN 1, phone 12345678901",
            "phone 12345678901 (NIN on file)",
            # The keyword ends inside a longer word.
            "Kanin 12345678901",
            "12345678901",
        ],
    )
    def test_is_labelled_value_requires_an_adjacent_whole_word_label(self, text):
        start = text.index("12345678901")

        assert not is_labelled_value(text, start, ["nin"])

    def test_is_labelled_value_applies_the_context_normalizer(self):
        text = "كد ملي 1234567890"
        start = text.index("1234567890")

        def fold(value: str) -> str:
            return value.replace("ك", "ک").replace("ي", "ی")

        assert not is_labelled_value(text, start, ["کد ملی"])
        assert is_labelled_value(text, start, ["کد ملی"], normalizer=fold)


class TestSemanticUnitsWithScoring:
    """Test semantic unit detection with context-aware scoring."""

    def test_ssn_with_context(self):
        """Test SSN detection with context boosts score."""
        text = "Patient SSN: 123-45-6789"

        patterns = [
            PIIPattern(
                r"\b\d{3}-\d{2}-\d{4}\b",
                "ssn",
                priority=10,
                base_score=0.3,
                context_words=["ssn", "social security"],
                context_boost=0.55,
                validator=validate_ssn,
            )
        ]

        units = find_semantic_units(text, patterns)
        assert len(units) == 1
        start, end, entity_type, score, pattern = units[0][:5]

        assert entity_type == "ssn"
        assert text[start:end] == "123-45-6789"
        # Should have boosted score: 0.3 + 0.55 = 0.85
        assert score >= 0.8  # Allow small tolerance

    def test_ssn_without_context(self):
        """Test SSN detection without context has lower score."""
        text = "The number is 123-45-6789"

        patterns = [
            PIIPattern(
                r"\b\d{3}-\d{2}-\d{4}\b",
                "ssn",
                priority=10,
                base_score=0.3,
                context_words=["ssn", "social security"],
                context_boost=0.55,
                validator=validate_ssn,
            )
        ]

        units = find_semantic_units(text, patterns)
        assert len(units) == 1
        start, end, entity_type, score, pattern = units[0][:5]

        assert entity_type == "ssn"
        # Should have only base score: 0.3
        assert 0.25 <= score <= 0.35

    def test_ssn_invalid_checksum(self):
        """Test that invalid SSN gets reduced score."""
        text = "Patient SSN: 000-45-6789"  # Invalid area code

        patterns = [
            PIIPattern(
                r"\b\d{3}-\d{2}-\d{4}\b",
                "ssn",
                priority=10,
                base_score=0.3,
                context_words=["ssn", "social security"],
                context_boost=0.55,
                validator=validate_ssn,
            )
        ]

        units = find_semantic_units(text, patterns)
        assert len(units) == 1
        start, end, entity_type, score, pattern = units[0][:5]

        # Failed validation, so score reduced to 30% of (base + context)
        # (0.3 + 0.55) * 0.3 = 0.255
        assert score < 0.3  # Significantly reduced

    @staticmethod
    def _labelled_rejection_patterns():
        return [
            PIIPattern(
                r"\b\d{5}-\d{5}\b",
                "national_id",
                priority=10,
                context_words=["card id"],
                validator=lambda value: False,
                reject_on_validation_failure=True,
            ),
            PIIPattern(r"\b\d{5}\b", "postcode", priority=5),
            PIIPattern(r"\b\d{5}\b", "account_number", priority=10),
        ]

    def test_labelled_rejection_blocks_lower_priority_segments(self):
        text = "Card ID: 12345-67890"

        units = find_semantic_units(text, self._labelled_rejection_patterns())

        # Equal-priority patterns are not suppressed; lower-priority ones are.
        assert [(text[u[0] : u[1]], u[2]) for u in units] == [
            ("12345", "account_number"),
            ("67890", "account_number"),
        ]

    def test_unlabelled_rejection_keeps_lower_priority_segments(self):
        text = "Card ID on file; reference 12345-67890"
        patterns = self._labelled_rejection_patterns()[:2]

        units = find_semantic_units(text, patterns)

        assert [(text[u[0] : u[1]], u[2]) for u in units] == [
            ("12345", "postcode"),
            ("67890", "postcode"),
        ]

    def test_phone_vs_npi_ambiguity(self):
        """Test that 10-digit numbers prioritize by context and validation."""
        # Test NPI with context
        text_npi = "Provider NPI: 1234567893"

        patterns = [
            PIIPattern(
                r"\b\d{10}\b",
                "phone_number",
                priority=5,
                base_score=0.2,
                context_words=["phone", "tel", "telephone"],
                context_boost=0.5,
                validator=validate_phone_us,
            ),
            PIIPattern(
                r"\b\d{10}\b",
                "npi",
                priority=6,  # Higher priority
                base_score=0.15,
                context_words=["npi", "national provider", "provider"],
                context_boost=0.65,
                validator=validate_npi,
            ),
        ]

        units = find_semantic_units(text_npi, patterns)
        # Should detect as NPI (higher priority, has context)
        assert len(units) == 1
        assert units[0][2] == "npi"  # entity_type
        assert units[0][3] >= 0.7  # Good score with context


class TestMergeWithContextAwareScoring:
    """Test entity merging with context-aware pattern scoring."""

    def test_merge_combines_model_and_pattern_scores(self):
        """Test that merged entities combine model and pattern confidence."""
        text = "Patient SSN: 123-45-6789"

        # Model predictions (fragmented)
        entities = [
            {"entity_type": "ssn", "score": 0.9, "start": 13, "end": 16, "word": "123"},
            {"entity_type": "ssn", "score": 0.85, "start": 17, "end": 19, "word": "45"},
            {
                "entity_type": "ssn",
                "score": 0.88,
                "start": 20,
                "end": 24,
                "word": "6789",
            },
        ]

        patterns = [
            PIIPattern(
                r"\b\d{3}-\d{2}-\d{4}\b",
                "ssn",
                priority=10,
                base_score=0.3,
                context_words=["ssn", "social security"],
                context_boost=0.55,
                validator=validate_ssn,
            )
        ]

        merged = merge_entities_with_semantic_units(entities, text, patterns=patterns)

        assert len(merged) == 1
        assert merged[0]["entity_type"] == "ssn"
        assert merged[0]["word"] == "123-45-6789"
        assert merged[0]["start"] == 13
        assert merged[0]["end"] == 24

        # Score should be combination of model (~0.877) and pattern (0.85 with context)
        # final = 0.6 * 0.877 + 0.4 * 0.85 = 0.526 + 0.34 = 0.866
        assert 0.8 <= merged[0]["score"] <= 0.95

    def test_merge_with_default_patterns(self):
        """Test merging with default PII_PATTERNS from module."""
        text = "DOB: 01/15/1970, Email: john@example.com"

        # Model predictions
        entities = [
            {"entity_type": "date", "score": 0.8, "start": 5, "end": 7, "word": "01"},
            {
                "entity_type": "date",
                "score": 0.75,
                "start": 7,
                "end": 15,
                "word": "/15/1970",
            },
            {
                "entity_type": "email",
                "score": 0.95,
                "start": 24,
                "end": 40,
                "word": "john@example.com",
            },
        ]

        # Use default patterns (PII_PATTERNS)
        merged = merge_entities_with_semantic_units(
            entities, text, use_semantic_patterns=True
        )

        # Should have merged the date fragments
        date_entities = [e for e in merged if e["entity_type"] == "date"]
        email_entities = [e for e in merged if e["entity_type"] == "email"]

        assert len(date_entities) == 1
        assert date_entities[0]["word"] == "01/15/1970"

        assert len(email_entities) == 1
        assert email_entities[0]["word"] == "john@example.com"

    def test_equal_span_rows_have_a_total_order(self):
        """Equivalent detector sets must not inherit adapter iteration order."""
        text = "Taylor Example"
        entities = [
            {
                "entity_type": "PATIENT",
                "score": 0.9,
                "start": 0,
                "end": len(text),
                "word": text,
            },
            {
                "entity_type": "NAME",
                "score": 0.9,
                "start": 0,
                "end": len(text),
                "word": text,
            },
        ]

        forward = merge_entities_with_semantic_units(
            entities,
            text,
            use_semantic_patterns=False,
        )
        reverse = merge_entities_with_semantic_units(
            list(reversed(entities)),
            text,
            use_semantic_patterns=False,
        )

        assert forward == reverse
        assert [entity["entity_type"] for entity in forward] == ["NAME", "PATIENT"]

    def test_dominant_label_confidence_tie_is_order_independent(self):
        entities = [
            {"entity_type": "PATIENT", "score": 0.9},
            {"entity_type": "NAME", "score": 0.9},
        ]

        assert calculate_dominant_label(entities) == calculate_dominant_label(
            list(reversed(entities))
        )


class TestMultilingualPatterns:
    """Test multilingual pattern matching and label normalization."""

    def test_normalize_label_national_id_variants(self):
        """Test normalize_label handles national ID types."""
        from openmed.core.pii_entity_merger import normalize_label

        assert normalize_label("national_id") == "national_id"
        assert normalize_label("nir") == "national_id"
        assert normalize_label("insee") == "national_id"
        assert normalize_label("steuer_id") == "national_id"
        assert normalize_label("steuernummer") == "national_id"
        assert normalize_label("codice_fiscale") == "national_id"
        assert normalize_label("cpf") == "national_id"
        assert normalize_label("cnpj") == "national_id"
        assert normalize_label("teudat_zehut") == "national_id"

    def test_normalize_label_postcode_variants(self):
        """Test normalize_label handles postcode variants."""
        from openmed.core.pii_entity_merger import normalize_label

        assert normalize_label("postcode") == "postcode"
        assert normalize_label("zipcode") == "postcode"
        assert normalize_label("zip") == "postcode"
        assert normalize_label("postal_code") == "postcode"

    def test_is_more_specific_national_id(self):
        """Test is_more_specific with national_id hierarchy."""
        from openmed.core.pii_entity_merger import is_more_specific

        assert is_more_specific("nir", "national_id") is True
        assert is_more_specific("steuer_id", "national_id") is True
        assert is_more_specific("codice_fiscale", "national_id") is True
        assert is_more_specific("cpf", "national_id") is True
        assert is_more_specific("cnpj", "national_id") is True
        assert is_more_specific("teudat_zehut", "national_id") is True
        assert is_more_specific("national_id", "nir") is False

    def test_french_date_pattern_with_context(self):
        """Test French date pattern detection with context scoring."""
        from openmed.core.pii_i18n import LANGUAGE_PII_PATTERNS

        text = "Patient né le 15/01/1970"
        fr_date_patterns = [
            p
            for p in LANGUAGE_PII_PATTERNS["fr"]
            if p.entity_type == "date" and "\\d{1,2}/\\d{1,2}" in p.pattern
        ]

        units = find_semantic_units(text, fr_date_patterns)
        assert len(units) >= 1
        # Should detect "15/01/1970"
        matched_text = text[units[0][0] : units[0][1]]
        assert "15/01/1970" in matched_text

    def test_german_date_pattern_dot_format(self):
        """Test German DD.MM.YYYY date pattern."""
        from openmed.core.pii_i18n import LANGUAGE_PII_PATTERNS

        text = "Geburtsdatum: 15.01.1970"
        de_date_patterns = [
            p for p in LANGUAGE_PII_PATTERNS["de"] if p.entity_type == "date"
        ]

        units = find_semantic_units(text, de_date_patterns)
        assert len(units) >= 1
        matched_text = text[units[0][0] : units[0][1]]
        assert "15.01.1970" in matched_text

    def test_italian_codice_fiscale_pattern(self):
        """Test Italian Codice Fiscale pattern detection."""
        from openmed.core.pii_i18n import LANGUAGE_PII_PATTERNS

        text = "Codice fiscale: RSSMRA85M01H501Z"
        it_patterns = [
            p for p in LANGUAGE_PII_PATTERNS["it"] if p.entity_type == "national_id"
        ]

        units = find_semantic_units(text, it_patterns)
        assert len(units) >= 1
        matched_text = text[units[0][0] : units[0][1]]
        assert matched_text == "RSSMRA85M01H501Z"

    def test_merge_with_french_patterns(self):
        """Test entity merging with French language patterns."""
        from openmed.core.pii_i18n import get_patterns_for_language

        text = "Né le 15/01/1970, email: patient@exemple.fr"
        entities = [
            {"entity_type": "date", "score": 0.8, "start": 6, "end": 8, "word": "15"},
            {
                "entity_type": "date",
                "score": 0.75,
                "start": 8,
                "end": 16,
                "word": "/01/1970",
            },
            {
                "entity_type": "email",
                "score": 0.95,
                "start": 25,
                "end": 43,
                "word": "patient@exemple.fr",
            },
        ]

        fr_patterns = get_patterns_for_language("fr")
        merged = merge_entities_with_semantic_units(
            entities,
            text,
            patterns=fr_patterns,
            use_semantic_patterns=True,
        )

        date_entities = [e for e in merged if "date" in e["entity_type"].lower()]
        email_entities = [e for e in merged if e["entity_type"] == "email"]

        assert len(date_entities) == 1
        assert date_entities[0]["word"] == "15/01/1970"
        assert len(email_entities) == 1

    def test_pattern_label_overrides_conflicting_model_label(self):
        """Conflicting model labels should not override a strong pattern label."""
        from openmed.core.pii_i18n import get_patterns_for_language

        text = "BSN: 123456782"
        entities = [
            {
                "entity_type": "ssn",
                "score": 0.88,
                "start": 5,
                "end": 14,
                "word": "123456782",
            },
        ]

        nl_patterns = get_patterns_for_language("nl")
        merged = merge_entities_with_semantic_units(
            entities,
            text,
            patterns=nl_patterns,
            use_semantic_patterns=True,
            prefer_model_labels=True,
        )

        assert len(merged) == 1
        assert merged[0]["entity_type"] == "national_id"

    def test_merge_can_disable_semantic_only_matches(self):
        """Semantic regex should not invent entities when disabled."""
        text = "Patient SSN: 123-45-6789"

        merged = merge_entities_with_semantic_units(
            [],
            text,
            allow_semantic_only_matches=False,
        )

        assert merged == []

    def test_merge_can_preserve_model_label_taxonomy(self):
        """Regex may expand spans without upgrading to a new label family."""
        text = "DOB: 01/15/1970"
        entities = [
            {
                "entity_type": "private_date",
                "score": 0.92,
                "start": 8,
                "end": 15,
                "word": "/15/1970",
            },
        ]

        merged = merge_entities_with_semantic_units(
            entities,
            text,
            prefer_model_labels=True,
            allow_label_expansion=False,
        )

        assert len(merged) == 1
        assert merged[0]["entity_type"] == "private_date"
        assert merged[0]["word"] == "01/15/1970"
        assert merged[0]["start"] == 5
        assert merged[0]["end"] == 15

    def test_semantic_submatch_never_shrinks_model_span(self):
        """A regex submatch cannot discard part of a model-detected identifier."""
        text = "MRN-ZZ-90210-777"
        entities = [
            {
                "entity_type": "ID",
                "score": 0.99,
                "start": 0,
                "end": len(text),
                "word": text,
            }
        ]
        postcode = PIIPattern(
            r"\b90210\b",
            "postcode",
            priority=10,
            base_score=0.8,
        )

        merged = merge_entities_with_semantic_units(
            entities,
            text,
            patterns=[postcode],
            prefer_model_labels=True,
        )

        assert len(merged) == 1
        assert merged[0]["start"] == 0
        assert merged[0]["end"] == len(text)
        assert merged[0]["word"] == text

    def test_transitive_semantic_expansions_preserve_full_union(self):
        """Two semantic units sharing a model span become one safe union."""
        text = "111xxx222"
        entities = [
            {
                "entity_type": "ID",
                "score": 0.99,
                "start": 2,
                "end": 7,
                "word": text[2:7],
            }
        ]
        patterns = [
            PIIPattern(r"111", "first", priority=10, base_score=0.8),
            PIIPattern(r"222", "second", priority=9, base_score=0.8),
        ]

        merged = merge_entities_with_semantic_units(
            entities,
            text,
            patterns=patterns,
            prefer_model_labels=True,
        )

        assert len(merged) == 1
        assert merged[0]["start"] == 0
        assert merged[0]["end"] == len(text)
        assert merged[0]["word"] == text

    def test_heterogeneous_semantic_union_is_marked_for_safe_redaction(self):
        """A greedy semantic match spanning two model labels must be explicit."""
        text = "Patientzzq-sentinel@fuzz.invalidPatientZzyxx Qwerty"
        email = "zzq-sentinel@fuzz.invalid"
        name = "Zzyxx Qwerty"
        entities = [
            {
                "entity_type": "EMAIL",
                "score": 0.99,
                "start": text.index(email),
                "end": text.index(email) + len(email),
                "word": email,
            },
            {
                "entity_type": "NAME",
                "score": 0.99,
                "start": text.index(name),
                "end": text.index(name) + len(name),
                "word": name,
            },
        ]

        merged = merge_entities_with_semantic_units(entities, text)

        assert len(merged) == 1
        assert merged[0]["start"] <= text.index(email)
        assert merged[0]["end"] >= text.index(name) + len(name)
        assert merged[0]["mixed_label_union"] is True
        assert set(merged[0]["source_labels"]) >= {"EMAIL", "NAME", "email"}

    def test_dutch_bsn_pattern(self):
        """Test Dutch BSN pattern detection."""
        from openmed.core.pii_i18n import LANGUAGE_PII_PATTERNS

        text = "BSN: 123456782"
        nl_patterns = [
            p for p in LANGUAGE_PII_PATTERNS["nl"] if p.entity_type == "national_id"
        ]

        units = find_semantic_units(text, nl_patterns)
        assert len(units) >= 1
        matched_text = text[units[0][0] : units[0][1]]
        assert matched_text == "123456782"

    def test_hindi_phone_pattern(self):
        """Test Hindi phone pattern detection."""
        from openmed.core.pii_i18n import LANGUAGE_PII_PATTERNS

        text = "फ़ोन: +91 9876543210"
        hi_patterns = [
            p for p in LANGUAGE_PII_PATTERNS["hi"] if p.entity_type == "phone_number"
        ]

        units = find_semantic_units(text, hi_patterns)
        assert len(units) >= 1
        matched_text = text[units[0][0] : units[0][1]]
        assert matched_text.endswith("9876543210")

    def test_telugu_pin_code_pattern(self):
        """Test Telugu PIN code pattern detection."""
        from openmed.core.pii_i18n import LANGUAGE_PII_PATTERNS

        text = "పిన్ కోడ్: 500001"
        te_patterns = [
            p for p in LANGUAGE_PII_PATTERNS["te"] if p.entity_type == "postcode"
        ]

        units = find_semantic_units(text, te_patterns)
        assert len(units) >= 1
        matched_text = text[units[0][0] : units[0][1]]
        assert matched_text == "500001"

    def test_portuguese_cpf_pattern(self):
        """Test Portuguese CPF pattern detection."""
        from openmed.core.pii_i18n import LANGUAGE_PII_PATTERNS

        text = "CPF: 123.456.789-09"
        pt_patterns = [
            p for p in LANGUAGE_PII_PATTERNS["pt"] if p.entity_type == "national_id"
        ]

        units = find_semantic_units(text, pt_patterns)
        assert len(units) >= 1
        matched_text = text[units[0][0] : units[0][1]]
        assert matched_text == "123.456.789-09"

    def test_portuguese_phone_pattern(self):
        """Test Portuguese phone pattern detection."""
        from openmed.core.pii_i18n import LANGUAGE_PII_PATTERNS

        text = "Telefone: +351 912 345 678"
        pt_patterns = [
            p for p in LANGUAGE_PII_PATTERNS["pt"] if p.entity_type == "phone_number"
        ]

        units = find_semantic_units(text, pt_patterns)
        assert len(units) >= 1
        matched_text = text[units[0][0] : units[0][1]]
        assert matched_text == "+351 912 345 678"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestBicPatternRequiresContext:
    """SWIFT/BIC regex must not fire on all-caps clinical section headers."""

    @staticmethod
    def _bic_pattern():
        return next(p for p in PII_PATTERNS if p.entity_type == "bic")

    def test_section_headers_are_not_bic_units(self, subtests):
        for text in [
            "FINDINGS: The lungs are clear bilaterally.",
            "DIAGNOSIS: Community-acquired pneumonia.",
            "PROCEDURE: Colonoscopy with biopsy.",
            "ALLERGIES: No known drug allergies.",
            "MEDICATIONS: Lisinopril 10 mg daily.",
            "COMPLAINT: Chest pain for two days.",
            "DISCHARGE DIAGNOSES: Sepsis, resolved.",
        ]:
            with subtests.test(text=text):
                units = find_semantic_units(text, [self._bic_pattern()])
                assert units == []

    def test_section_headers_are_not_emitted_as_pattern_only_entities(self, subtests):
        for text in [
            "FINDINGS: The lungs are clear bilaterally.",
            "DIAGNOSIS: Community-acquired pneumonia.",
        ]:
            with subtests.test(text=text):
                merged = merge_entities_with_semantic_units(
                    [],
                    text,
                    prefer_model_labels=True,
                    allow_semantic_only_matches=True,
                )
                assert merged == []

    def test_bic_with_banking_context_is_still_detected(self, subtests):
        for text, expected in [
            ("Wire transfer via SWIFT/BIC DEUTDEFF500.", "DEUTDEFF500"),
            ("Bank identifier: COBADEFFXXX", "COBADEFFXXX"),
            ("Remit to BIC AGRIFRPPXXX before Friday.", "AGRIFRPPXXX"),
        ]:
            with subtests.test(text=text):
                units = find_semantic_units(text, [self._bic_pattern()])
                assert len(units) == 1
                start, end, entity_type, score, _pattern, validated = units[0]
                assert entity_type == "bic"
                assert text[start:end] == expected
                assert validated is True
                assert score >= 0.85

    def test_model_entities_survive_without_banking_context(self, subtests):
        for text, word, label in [
            ("FINDINGS: Seen by Dr. Smith.", "Smith", "person"),
            ("FINDINGS: synthetic heading.", "FINDINGS", "person"),
            ("DEUTDEFF500", "DEUTDEFF500", "bic"),
        ]:
            with subtests.test(word=word, label=label):
                start = text.index(word)
                entities = [
                    {
                        "entity_type": label,
                        "score": 0.9,
                        "start": start,
                        "end": start + len(word),
                        "word": word,
                    }
                ]
                merged = merge_entities_with_semantic_units(
                    entities,
                    text,
                    prefer_model_labels=True,
                    allow_semantic_only_matches=True,
                )
                assert [(e["entity_type"], e["word"]) for e in merged] == [
                    (label, word)
                ]


def _span(text, surface, label, score=0.9, occurrence=0):
    start = -1
    for _ in range(occurrence + 1):
        start = text.index(surface, start + 1)
    return {
        "entity_type": label,
        "score": score,
        "start": start,
        "end": start + len(surface),
        "word": surface,
    }


def _spans(text, labelled_surfaces):
    """Build spans for ``(surface, label)`` pairs, in text order."""
    entities = []
    seen = {}
    for surface, label in labelled_surfaces:
        entities.append(_span(text, surface, label, occurrence=seen.get(surface, 0)))
        seen[surface] = seen.get(surface, 0) + 1
    return entities


def _assert_offsets_match_text(entities, text):
    for entity in entities:
        assert text[entity["start"] : entity["end"]] == entity["word"]


class TestAdjacentIdentifierSpanMerging:
    """Opt-in: adjacent same-family identifier fragments become one span."""

    def test_first_and_last_name_fragments_merge_into_one_span(self):
        text = "Patient Imani Underhill was seen today."
        entities = [
            _span(text, "Imani", "first_name", 1.0),
            _span(text, "Underhill", "last_name", 1.0),
        ]

        merged = merge_adjacent_identifier_spans(entities, text)

        assert [(e["word"], e["start"], e["end"]) for e in merged] == [
            ("Imani Underhill", 8, 23)
        ]
        assert merged[0]["adjacent_span_merge"] == {"family": "name", "fragments": 2}
        assert merged[0]["source_labels"] == ["first_name", "last_name"]
        assert merged[0]["merged_from"] == 2

    def test_untagged_middle_initial_is_covered_by_the_merged_name(self):
        text = "Seen by Dr. Maria J. Delgado-Ruiz on 03/14/2024."
        entities = [
            _span(text, "Dr", "occupation", 0.51),
            _span(text, "Maria", "first_name", 0.64),
            _span(text, "Delgado-Ruiz", "last_name", 0.99),
        ]

        merged = merge_adjacent_identifier_spans(entities, text)

        assert [(e["entity_type"], e["word"]) for e in merged] == [
            ("occupation", "Dr"),
            ("last_name", "Maria J. Delgado-Ruiz"),
        ]

    def test_address_fragments_merge_within_their_policy_class_only(self):
        text = "Lives at 42 Oak Street, Springfield, IL 62704. MRN: 93363534."
        entities = [
            _span(text, "42 Oak Street", "street_address", 0.96),
            _span(text, "Springfield", "city", 1.0),
            _span(text, "IL", "state", 1.0),
            _span(text, "62704", "postcode", 0.76),
            _span(text, "MRN: 93363534", "medical_record_number", 0.67),
        ]

        merged = merge_adjacent_identifier_spans(entities, text)

        # The direct-identifier street address is not widened into the
        # quasi-identifier city/state/ZIP, which a Limited Data Set keeps.
        assert [(e["entity_type"], e["word"]) for e in merged] == [
            ("street_address", "42 Oak Street"),
            ("city", "Springfield, IL 62704"),
            ("medical_record_number", "MRN: 93363534"),
        ]
        assert merged[1]["adjacent_span_merge"] == {
            "family": "geographic_subdivision",
            "fragments": 3,
        }

    def test_street_address_fragments_on_one_line_merge(self):
        text = "Admitted from 1180 Harbor View Rd, Apt 4B, Portland, OR 97209."
        entities = [
            _span(text, "1180 Harbor View Rd", "street_address", 0.87),
            _span(text, "Apt 4B", "street_address", 0.98),
            _span(text, "Portland", "city", 1.0),
            _span(text, "OR", "state", 1.0),
            _span(text, "97209", "postcode", 0.76),
        ]

        merged = merge_adjacent_identifier_spans(entities, text)

        assert [(e["word"], e["start"], e["end"]) for e in merged] == [
            ("1180 Harbor View Rd, Apt 4B", 14, 41),
            ("Portland, OR 97209", 43, 61),
        ]
        _assert_offsets_match_text(merged, text)

    def test_street_address_lines_stay_separate_across_a_line_break(self):
        text = "Admitted from 1180 Harbor View Rd\nApt 4B, Portland, OR 97209."
        entities = [
            _span(text, "1180 Harbor View Rd", "street_address", 0.87),
            _span(text, "Apt 4B", "street_address", 0.98),
            _span(text, "Portland", "city", 1.0),
            _span(text, "OR", "state", 1.0),
            _span(text, "97209", "postcode", 0.76),
        ]

        merged = merge_adjacent_identifier_spans(entities, text)

        # The line break is a hard stop. The fragments on one line still merge.
        assert [(e["word"], e["start"], e["end"]) for e in merged] == [
            ("1180 Harbor View Rd", 14, 33),
            ("Apt 4B", 34, 40),
            ("Portland, OR 97209", 42, 60),
        ]
        _assert_offsets_match_text(merged, text)

    @pytest.mark.parametrize(
        ("text", "labels", "expected_words"),
        [
            # Two people, one at the end of a sentence and one at the start
            # of the next.
            (
                "Seen by John. Mary came later.",
                [("John", "first_name"), ("Mary", "first_name")],
                ["John", "Mary"],
            ),
            (
                "Referred by Smith. Jones will follow up.",
                [("Smith", "last_name"), ("Jones", "last_name")],
                ["Smith", "Jones"],
            ),
            # Whole names still merge inside each sentence.
            (
                "Consulted John Smith. Mary Jones agreed.",
                [
                    ("John", "first_name"),
                    ("Smith", "last_name"),
                    ("Mary", "first_name"),
                    ("Jones", "last_name"),
                ],
                ["John Smith", "Mary Jones"],
            ),
            # The stop does not depend on capital letters or on one space.
            (
                "seen by john. mary came later",
                [("john", "first_name"), ("mary", "first_name")],
                ["john", "mary"],
            ),
            (
                "Seen by John.  Mary came later.",
                [("John", "first_name"), ("Mary", "first_name")],
                ["John", "Mary"],
            ),
            # A longer word before the full stop is not an initial.
            (
                "Seen by Dr Lee. Kim came later.",
                [("Lee", "last_name"), ("Kim", "last_name")],
                ["Lee", "Kim"],
            ),
            # Other sentence ends.
            (
                "Is this John? Mary came later.",
                [("John", "first_name"), ("Mary", "first_name")],
                ["John", "Mary"],
            ),
            (
                "Call John! Mary came later.",
                [("John", "first_name"), ("Mary", "first_name")],
                ["John", "Mary"],
            ),
            # The same stop for places.
            (
                "Discharged to Springfield. Boston clinic to follow.",
                [("Springfield", "city"), ("Boston", "city")],
                ["Springfield", "Boston"],
            ),
        ],
    )
    def test_separate_identifiers_across_a_sentence_end_stay_separate(
        self, text, labels, expected_words
    ):
        entities = _spans(text, labels)

        merged = merge_adjacent_identifier_spans(entities, text)

        assert [e["word"] for e in merged] == expected_words
        _assert_offsets_match_text(merged, text)

    @pytest.mark.parametrize(
        "line_break",
        [
            "\n",
            "\r\n",
            "\r",
            "\v",
            "\f",
            "\x1c",
            "\x1d",
            "\x1e",
            "\x85",
            "\N{LINE SEPARATOR}",
            "\N{PARAGRAPH SEPARATOR}",
        ],
    )
    def test_separate_names_across_a_line_break_stay_separate(self, line_break):
        text = f"Attending: John Smith{line_break}Mary Jones, RN"
        entities = _spans(
            text,
            [
                ("John", "first_name"),
                ("Smith", "last_name"),
                ("Mary", "first_name"),
                ("Jones", "last_name"),
            ],
        )

        merged = merge_adjacent_identifier_spans(entities, text)

        assert [e["word"] for e in merged] == ["John Smith", "Mary Jones"]
        _assert_offsets_match_text(merged, text)

    @pytest.mark.parametrize(
        ("text", "labels", "expected_words"),
        [
            # One surname per line.
            (
                "Smith\nJones",
                [("Smith", "last_name"), ("Jones", "last_name")],
                ["Smith", "Jones"],
            ),
            # A line break next to a connective is still a line break.
            (
                "Smith,\nJones",
                [("Smith", "last_name"), ("Jones", "last_name")],
                ["Smith", "Jones"],
            ),
            # The initial rule does not reach across a line break either.
            (
                "John\nA. Smith",
                [("John", "first_name"), ("Smith", "last_name")],
                ["John", "Smith"],
            ),
            (
                "John A.\nSmith",
                [("John", "first_name"), ("Smith", "last_name")],
                ["John", "Smith"],
            ),
            # One city per line.
            (
                "Springfield\nBoston",
                [("Springfield", "city"), ("Boston", "city")],
                ["Springfield", "Boston"],
            ),
        ],
    )
    def test_no_gap_rule_joins_spans_across_a_line_break(
        self, text, labels, expected_words
    ):
        entities = _spans(text, labels)

        merged = merge_adjacent_identifier_spans(entities, text)

        assert [e["word"] for e in merged] == expected_words
        assert all("adjacent_span_merge" not in e for e in merged)
        _assert_offsets_match_text(merged, text)

    @pytest.mark.parametrize(
        ("text", "labels", "expected_word"),
        [
            # The full stop of a middle initial is not a sentence end.
            (
                "Seen by Maria J. Delgado-Ruiz today.",
                [("Maria", "first_name"), ("Delgado-Ruiz", "last_name")],
                "Maria J. Delgado-Ruiz",
            ),
            # The initial is inside the first fragment and its full stop is not.
            (
                "Seen by Maria J. Delgado-Ruiz today.",
                [("Maria J", "first_name"), ("Delgado-Ruiz", "last_name")],
                "Maria J. Delgado-Ruiz",
            ),
            # A leading initial.
            (
                "Seen by J. Smith today.",
                [("J", "first_name"), ("Smith", "last_name")],
                "J. Smith",
            ),
            # A full stop with no whitespace after it does not end a sentence.
            (
                "Signed maria.lopez today.",
                [("maria", "first_name"), ("lopez", "last_name")],
                "maria.lopez",
            ),
        ],
    )
    def test_full_stop_of_an_initial_is_not_a_sentence_end(
        self, text, labels, expected_word
    ):
        entities = _spans(text, labels)

        merged = merge_adjacent_identifier_spans(entities, text)

        assert [e["word"] for e in merged] == [expected_word]
        assert merged[0]["adjacent_span_merge"] == {"family": "name", "fragments": 2}
        _assert_offsets_match_text(merged, text)

    @pytest.mark.parametrize(
        ("text", "left", "right", "same_sentence"),
        [
            ("Seen by John. Mary came later.", "John", "Mary", False),
            ("Referred by Smith. Jones will follow up.", "Smith", "Jones", False),
            ("seen by john. mary came later", "john", "mary", False),
            ("Seen by John.  Mary came later.", "John", "Mary", False),
            ("Seen by Dr Lee. Kim came later.", "Lee", "Kim", False),
            ("Is this John? Mary came later.", "John", "Mary", False),
            ("Call John! Mary came later.", "John", "Mary", False),
            (
                "Discharged to Springfield. Boston clinic to follow.",
                "Springfield",
                "Boston",
                False,
            ),
            ("Seen by Maria J. Delgado-Ruiz today.", "Maria", "Delgado-Ruiz", True),
            ("Seen by J. Smith today.", "J", "Smith", True),
            ("Signed maria.lopez today.", "maria", "lopez", True),
        ],
    )
    def test_sentence_stop_agrees_with_the_sentence_segmenter(
        self, text, left, right, same_sentence
    ):
        """The local rule and ``segment_text`` agree on every case above."""
        from openmed.core.pii_entity_merger import _gap_has_line_or_sentence_boundary
        from openmed.processing.sentences import segment_text

        left_end = text.index(left) + len(left)
        right_start = text.index(right, left_end)
        sentence_starts = {span.start for span in segment_text(text)}
        segmenter_says_same = not any(
            left_end <= start <= right_start for start in sentence_starts
        )

        assert segmenter_says_same is same_sentence
        assert (
            _gap_has_line_or_sentence_boundary(text, left_end, right_start)
            is not same_sentence
        )

    @pytest.mark.parametrize(
        "mark",
        [
            "!",
            "?",
            "\N{HORIZONTAL ELLIPSIS}",
            "\N{IDEOGRAPHIC FULL STOP}",
            "\N{HALFWIDTH IDEOGRAPHIC FULL STOP}",
            "\N{FULLWIDTH EXCLAMATION MARK}",
            "\N{FULLWIDTH QUESTION MARK}",
            "\N{DEVANAGARI DANDA}",
            "\N{DEVANAGARI DOUBLE DANDA}",
        ],
    )
    def test_every_sentence_end_mark_is_a_hard_stop(self, mark):
        """The stop itself sees each mark; it does not rely on the gap rules."""
        from openmed.core.pii_entity_merger import _gap_has_line_or_sentence_boundary

        for gap in (mark, f"{mark} ", f" {mark} "):
            text = f"John{gap}Mary"
            entities = _spans(text, [("John", "first_name"), ("Mary", "first_name")])

            assert _gap_has_line_or_sentence_boundary(text, 4, 4 + len(gap))
            merged = merge_adjacent_identifier_spans(entities, text)
            assert [e["word"] for e in merged] == ["John", "Mary"]

    @pytest.mark.parametrize(
        ("text", "labels", "expected_words"),
        [
            # A title is not part of the name family.
            (
                "Dr Smith reviewed the film.",
                [("Dr", "occupation"), ("Smith", "last_name")],
                ["Dr", "Smith"],
            ),
            # A name next to a city is not an address.
            (
                "Smith, Boston",
                [("Smith", "last_name"), ("Boston", "city")],
                ["Smith", "Boston"],
            ),
            # Two connectives or a long gap are not bridged.
            (
                "Smith -- Jones",
                [("Smith", "last_name"), ("Jones", "last_name")],
                ["Smith", "Jones"],
            ),
            (
                "Smith      Jones",
                [("Smith", "last_name"), ("Jones", "last_name")],
                ["Smith", "Jones"],
            ),
            # Only a single capitalised initial bridges name fragments.
            (
                "Maria de Delgado",
                [("Maria", "first_name"), ("Delgado", "last_name")],
                ["Maria", "Delgado"],
            ),
        ],
    )
    def test_non_adjacent_or_mixed_family_spans_are_left_alone(
        self, text, labels, expected_words
    ):
        entities = []
        seen = {}
        for surface, label in labels:
            entities.append(
                _span(text, surface, label, occurrence=seen.get(surface, 0))
            )
            seen[surface] = seen.get(surface, 0) + 1

        merged = merge_adjacent_identifier_spans(entities, text)

        assert [e["word"] for e in merged] == expected_words
        assert all("adjacent_span_merge" not in e for e in merged)

    def test_people_joined_by_a_word_become_separate_whole_names(self):
        text = "Consulted John Smith and Mary Jones."
        entities = [
            _span(text, "John", "first_name"),
            _span(text, "Smith", "last_name"),
            _span(text, "Mary", "first_name"),
            _span(text, "Jones", "last_name"),
        ]

        merged = merge_adjacent_identifier_spans(entities, text)

        assert [e["word"] for e in merged] == ["John Smith", "Mary Jones"]
        assert all(e["adjacent_span_merge"]["fragments"] == 2 for e in merged)

    def test_semantic_unit_merging_leaves_adjacent_fragments_apart(self):
        text = "Patient Imani Underhill, DOB 01/15/1970"
        entities = [
            _span(text, "Imani", "first_name", 1.0),
            _span(text, "Underhill", "last_name", 1.0),
            _span(text, "01/15/1970", "date_of_birth", 0.9),
        ]

        merged = merge_entities_with_semantic_units(
            entities, text, prefer_model_labels=True
        )

        assert [(e["word"], e["start"], e["end"]) for e in merged] == [
            ("Imani", 8, 13),
            ("Underhill", 14, 23),
            ("01/15/1970", 29, 39),
        ]
        assert all("adjacent_span_merge" not in e for e in merged)

    @pytest.mark.parametrize(
        ("text", "merge_kwargs"),
        [
            # A semantic unit (the date) is found and merged first.
            ("Patient Imani Underhill, DOB 01/15/1970", {}),
            # No semantic unit in the text.
            ("Patient Imani Underhill was seen today.", {}),
            # Semantic patterns switched off.
            (
                "Patient Imani Underhill was seen today.",
                {"use_semantic_patterns": False},
            ),
            # The India route runs its own bridge before this step.
            (
                "Patient Imani Underhill was seen today.",
                {"use_semantic_patterns": False, "india_clinical": True},
            ),
        ],
    )
    def test_fragments_join_only_in_the_separate_adjacent_step(
        self, text, merge_kwargs
    ):
        """The adjacent step runs on the output of semantic unit merging."""
        entities = [
            _span(text, "Imani", "first_name", 1.0),
            _span(text, "Underhill", "last_name", 1.0),
        ]

        semantic = merge_entities_with_semantic_units(
            entities, text, prefer_model_labels=True, **merge_kwargs
        )
        joined = merge_adjacent_identifier_spans(semantic, text)

        # The date pattern adds its own span after the name in the first case.
        assert [e["word"] for e in semantic[:2]] == ["Imani", "Underhill"]
        assert len(joined) == len(semantic) - 1
        assert (joined[0]["word"], joined[0]["start"], joined[0]["end"]) == (
            "Imani Underhill",
            8,
            23,
        )
        assert joined[0]["adjacent_span_merge"] == {
            "family": "name",
            "fragments": 2,
        }

    def test_adjacent_step_after_semantic_units_stops_at_boundaries(self):
        text = "Seen by John. Mary came later.\nSmith\nJones, DOB 01/15/1970"
        entities = _spans(
            text,
            [
                ("John", "first_name"),
                ("Mary", "first_name"),
                ("Smith", "last_name"),
                ("Jones", "last_name"),
                ("01/15/1970", "date_of_birth"),
            ],
        )

        merged = merge_adjacent_identifier_spans(
            merge_entities_with_semantic_units(
                entities, text, prefer_model_labels=True
            ),
            text,
        )

        assert [e["word"] for e in merged] == [
            "John",
            "Mary",
            "Smith",
            "Jones",
            "01/15/1970",
        ]
        assert all("adjacent_span_merge" not in e for e in merged)
        _assert_offsets_match_text(merged, text)

    def test_adjacent_merge_never_changes_the_policy_action_of_a_fragment(self):
        """Every family maps to one action per bundled profile, by construction."""
        from openmed.core.policy import CANONICAL_POLICY_NAMES, load_policy

        for policy_name in CANONICAL_POLICY_NAMES:
            profile = load_policy(policy_name)
            for family, labels in ADJACENT_SPAN_FAMILIES.items():
                actions = {label: profile.action_for(label) for label in labels}
                assert len(set(actions.values())) == 1, (policy_name, family, actions)

    @pytest.mark.parametrize(
        ("source_gap", "joined"),
        [
            (" ", True),
            ("   ", True),
            ("      ", False),
            ("\t", True),
            ("\t\t\t\t\t", False),
            ("\n", False),
            ("\r\n", False),
            ("\n\n", False),
            (" \n ", False),
            ("\N{LINE SEPARATOR}", False),
        ],
    )
    def test_gap_of_normalized_spans_is_read_from_the_source_text(
        self, source_gap, joined
    ):
        """A collapsed whitespace run is judged by what the source really holds."""
        from openmed.core.pii_entity_merger import _adjacent_span_groups

        source = f"Seen by Maria{source_gap}Delgado today."
        normalized, to_source_offsets = _collapse_whitespace(source)
        assert normalized == "Seen by Maria Delgado today."
        entities = _spans(
            normalized, [("Maria", "first_name"), ("Delgado", "last_name")]
        )

        groups = _adjacent_span_groups(
            entities,
            normalized,
            source_text=source,
            to_source_offsets=to_source_offsets,
        )

        if joined:
            assert [group.members for group in groups] == [(0, 1)]
            # The union stays in the coordinates of the normalized text.
            assert groups[0].entity["word"] == "Maria Delgado"
            assert (groups[0].entity["start"], groups[0].entity["end"]) == (8, 21)
        else:
            assert [group.members for group in groups] == [(0,), (1,)]
            assert [group.entity["word"] for group in groups] == ["Maria", "Delgado"]
        # Without the source text the same spans always look adjacent.
        assert len(merge_adjacent_identifier_spans(entities, normalized)) == 1

    def test_span_that_overlaps_another_span_is_not_merged(self):
        """A union must not overlap a span that is not one of its fragments."""
        text = "Seen by Maria Delgado today."
        fragments = _spans(text, [("Maria", "first_name"), ("Delgado", "last_name")])
        duplicate = _span(text, "Delgado", "ssn", 0.99)
        partial = {
            "entity_type": "organization",
            "score": 0.8,
            "start": text.index("ria"),
            "end": text.index("Delgado") + 3,
            "word": "ria Del",
        }

        for other in (duplicate, partial):
            merged = merge_adjacent_identifier_spans([*fragments, other], text)

            assert len(merged) == 3
            assert all("adjacent_span_merge" not in entity for entity in merged)

        assert len(merge_adjacent_identifier_spans(fragments, text)) == 1

    def test_caller_can_veto_a_pair_that_the_gap_rules_accept(self):
        from openmed.core.pii_entity_merger import _adjacent_span_groups

        text = "Moved to Springfield, IL 62704 last year."
        entities = _spans(
            text, [("Springfield", "city"), ("IL", "state"), ("62704", "postcode")]
        )

        def never_join_a_postcode(left, right):
            return "postcode" not in (left["entity_type"], right["entity_type"])

        groups = _adjacent_span_groups(entities, text, can_join=never_join_a_postcode)

        assert [group.members for group in groups] == [(0, 1), (2,)]
        assert [group.entity["word"] for group in groups] == [
            "Springfield, IL",
            "62704",
        ]

    def test_group_records_its_members_and_the_fragment_whose_label_it_keeps(self):
        from openmed.core.pii_entity_merger import _adjacent_span_groups

        text = "Moved to Springfield, IL 62704 last year."
        # Deliberately not in offset order.
        entities = [
            _span(text, "62704", "postcode", 0.99),
            _span(text, "Springfield", "city", 0.90),
            _span(text, "IL", "state", 0.95),
        ]

        groups = _adjacent_span_groups(entities, text)

        assert len(groups) == 1
        assert groups[0].members == (1, 2, 0)
        assert groups[0].winner == 0
        assert groups[0].entity["entity_type"] == "postcode"
        assert groups[0].entity["adjacent_span_merge"] == {
            "family": "geographic_subdivision",
            "fragments": 3,
        }


def _collapse_whitespace(source):
    """Collapse whitespace runs like pipeline stage 1 and map offsets back."""
    normalized = []
    source_spans = []
    for match in re.finditer(r"\s+|\S", source):
        normalized.append(" " if match.group().isspace() else match.group())
        source_spans.append(match.span())

    def to_source_offsets(start, end):
        covered = source_spans[start:end]
        return covered[0][0], covered[-1][1]

    return "".join(normalized), to_source_offsets
