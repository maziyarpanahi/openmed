"""Unit tests for core functionality."""

from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest

from openmed.core.config import OpenMedConfig, get_config, set_config
from openmed.core.models import ModelLoader, load_model
from openmed.processing.sentences import SentenceSpan


class TestOpenMedConfig:
    """Test cases for OpenMedConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = OpenMedConfig()
        assert config.default_org == "OpenMed"
        assert config.log_level == "INFO"
        assert config.timeout == 300
        assert config.cache_dir is not None

    def test_custom_config(self):
        """Test custom configuration values."""
        config = OpenMedConfig(default_org="TestOrg", log_level="DEBUG", timeout=60)
        assert config.default_org == "TestOrg"
        assert config.log_level == "DEBUG"
        assert config.timeout == 60

    def test_from_dict(self):
        """Test creating config from dictionary."""
        config_dict = {"default_org": "TestOrg", "log_level": "DEBUG", "timeout": 120}
        config = OpenMedConfig.from_dict(config_dict)
        assert config.default_org == "TestOrg"
        assert config.log_level == "DEBUG"
        assert config.timeout == 120

    def test_to_dict(self):
        """Test converting config to dictionary."""
        config = OpenMedConfig(default_org="TestOrg")
        config_dict = config.to_dict()
        assert isinstance(config_dict, dict)
        assert config_dict["default_org"] == "TestOrg"

    def test_global_config_management(self, sample_config):
        """Test global configuration management."""
        set_config(sample_config)
        retrieved_config = get_config()
        assert retrieved_config.default_org == sample_config.default_org


class TestModelLoader:
    """Test cases for ModelLoader."""

    @patch("openmed.core.models.HF_AVAILABLE", True)
    def test_init_with_config(self, sample_config):
        """Test ModelLoader initialization with config."""
        loader = ModelLoader(sample_config)
        assert loader.config == sample_config

    @patch("openmed.core.models.HF_AVAILABLE", False)
    @patch("openmed.core.backends.OnnxBackend.is_available", return_value=False)
    def test_init_without_transformers(self, _onnx_available):
        """Test ModelLoader initialization without any inference runtime."""
        with pytest.raises(ImportError, match="HuggingFace transformers is required"):
            ModelLoader()

    @patch("openmed.core.models.HF_AVAILABLE", True)
    @patch("openmed.core.models.get_all_models")
    def test_list_available_models(self, mock_get_all_models):
        """Test listing available models."""
        mock_get_all_models.return_value = {
            "model1": Mock(model_id="OpenMed/model1"),
            "model2": Mock(model_id="OpenMed/model2"),
        }

        loader = ModelLoader()
        models = loader.list_available_models()

        assert len(models) == 2
        assert "OpenMed/model1" in models
        assert "OpenMed/model2" in models

    @patch("openmed.core.models.HF_AVAILABLE", True)
    @patch("openmed.core.models.get_all_models", return_value={})
    def test_list_models_empty_registry(self, mock_get_all_models):
        """Test listing when the committed registry has no entries."""
        loader = ModelLoader()
        models = loader.list_available_models()

        assert models == []

    @patch("openmed.core.models.HF_AVAILABLE", True)
    @patch("openmed.core.models.get_all_models")
    def test_list_available_models_include_remote_compat(self, mock_get_all_models):
        """Ensure registry listing ignores remote discovery while keeping the flag."""
        mock_get_all_models.return_value = {
            "disease_detection": Mock(model_id="OpenMed/model1")
        }

        loader = ModelLoader()
        models = loader.list_available_models(include_remote=True)

        assert models == ["OpenMed/model1"]

    @patch("openmed.core.models.HF_AVAILABLE", True)
    def test_resolve_model_name_preserves_local_directory_without_separator(
        self,
        tmp_path,
        monkeypatch,
    ):
        """Relative local dirs should not be expanded to the default org."""
        model_dir = tmp_path / "local_model"
        model_dir.mkdir()
        monkeypatch.chdir(tmp_path)

        loader = ModelLoader()

        assert loader._resolve_model_name("local_model") == "local_model"

    @patch("openmed.core.models.HF_AVAILABLE", True)
    @patch("openmed.core.models.AutoConfig")
    @patch("openmed.core.models.AutoTokenizer")
    @patch("openmed.core.models.AutoModelForTokenClassification")
    def test_load_model_uses_local_files_only_for_local_path(
        self,
        mock_model_class,
        mock_tokenizer_class,
        mock_config_class,
        tmp_path,
    ):
        """Local model loading should not probe the Hugging Face Hub."""
        model_dir = tmp_path / "local-model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}")

        mock_config = Mock()
        mock_config.num_labels = 5
        mock_config.problem_type = "token_classification"
        mock_config.architectures = ["BertForTokenClassification"]
        mock_config_class.from_pretrained.return_value = mock_config

        mock_model = Mock()
        mock_model.config = mock_config
        mock_model_class.from_pretrained.return_value = mock_model

        loader = ModelLoader()
        loader.load_model(str(model_dir))

        assert (
            mock_config_class.from_pretrained.call_args.kwargs["local_files_only"]
            is True
        )
        assert (
            mock_tokenizer_class.from_pretrained.call_args.kwargs["local_files_only"]
            is True
        )
        assert (
            mock_model_class.from_pretrained.call_args.kwargs["local_files_only"]
            is True
        )

    @patch("openmed.core.models.HF_AVAILABLE", True)
    @patch("openmed.core.backends._module_available", lambda _: True)
    @patch("openmed.core.models.pipeline")
    def test_create_pipeline_uses_local_files_only_for_local_path(
        self,
        mock_pipeline,
        tmp_path,
    ):
        """HF pipeline construction should stay local for filesystem paths."""
        model_dir = tmp_path / "local-model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}")

        loader = ModelLoader(OpenMedConfig(backend="hf"))
        loader.create_pipeline(str(model_dir))

        kwargs = mock_pipeline.call_args.kwargs
        assert kwargs["model"] == str(model_dir)
        assert "local_files_only" not in kwargs
        assert kwargs["model_kwargs"]["cache_dir"] == loader.config.cache_dir
        assert "local_files_only" not in kwargs["model_kwargs"]

    @patch("openmed.core.models.HF_AVAILABLE", True)
    @patch("openmed.core.models.AutoTokenizer")
    def test_get_max_sequence_length_from_tokenizer(
        self,
        mock_auto_tokenizer,
    ):
        """Tokenizer-derived max length should be returned when available."""

        tokenizer = Mock()
        tokenizer.model_max_length = 384
        tokenizer.init_kwargs = {}
        tokenizer.config = None
        mock_auto_tokenizer.from_pretrained.return_value = tokenizer
        loader = ModelLoader()
        max_len = loader.get_max_sequence_length("test-model")

        assert max_len == 384

    @patch("openmed.core.models.HF_AVAILABLE", True)
    @patch("openmed.core.models.AutoTokenizer")
    def test_get_max_sequence_length_uses_local_files_only_for_local_path(
        self,
        mock_auto_tokenizer,
        tmp_path,
    ):
        """Tokenizer max-length probing should stay local for path models."""
        model_dir = tmp_path / "local-model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}")

        tokenizer = Mock()
        tokenizer.model_max_length = 384
        tokenizer.init_kwargs = {}
        tokenizer.config = None
        mock_auto_tokenizer.from_pretrained.return_value = tokenizer

        loader = ModelLoader()
        max_len = loader.get_max_sequence_length(str(model_dir))

        assert max_len == 384
        assert (
            mock_auto_tokenizer.from_pretrained.call_args.kwargs["local_files_only"]
            is True
        )

    @patch("openmed.core.models.HF_AVAILABLE", True)
    @patch("openmed.core.models.AutoTokenizer")
    @patch("openmed.core.models.AutoConfig")
    def test_get_max_sequence_length_falls_back_to_config(
        self, mock_auto_config, mock_auto_tokenizer, *_
    ):
        """Configuration attributes provide a fallback when tokenizer lacks data."""

        config = Mock()
        config.max_position_embeddings = 1024
        mock_auto_config.from_pretrained.return_value = config
        mock_auto_tokenizer.from_pretrained.side_effect = Exception("no tokenizer")

        loader = ModelLoader()
        max_len = loader.get_max_sequence_length("test-model")

        assert max_len == 1024
        mock_auto_config.from_pretrained.assert_called_once()


class TestGetModelMaxLengthFunction:
    """Tests for the top-level get_model_max_length helper."""

    @patch("openmed.ModelLoader")
    def test_get_model_max_length_wrapper(self, mock_loader_cls):
        instance = Mock()
        instance.get_max_sequence_length.return_value = 256
        mock_loader_cls.return_value = instance

        from openmed import get_model_max_length

        assert get_model_max_length("model") == 256
        instance.get_max_sequence_length.assert_called_once_with("model")


class TestAnalyzeTextBehaviour:
    """Behavioural tests for the public analyze_text helper."""

    @patch("openmed.ModelLoader")
    def test_analyze_text_accepts_model_id_alias_for_local_path(
        self,
        mock_loader_cls,
        tmp_path,
    ):
        """model_id should select the model, not leak into pipeline kwargs."""
        model_dir = tmp_path / "local-model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text("{}")

        loader = Mock()
        loader.config = OpenMedConfig(use_medical_tokenizer=False)
        pipeline = Mock(return_value=[])
        pipeline.tokenizer = Mock()
        loader.create_pipeline.return_value = pipeline
        loader.get_max_sequence_length.return_value = 256
        mock_loader_cls.return_value = loader

        from openmed import analyze_text

        result = analyze_text(
            "Patient has diabetes.",
            model_id=str(model_dir),
            sentence_detection=False,
        )

        loader.create_pipeline.assert_called_once_with(
            str(model_dir),
            task="token-classification",
            aggregation_strategy="simple",
            use_fast_tokenizer=True,
        )
        assert result.model_name == str(model_dir)

    def test_analyze_text_context_stage_is_explicit_and_attaches_all_axes(self):
        text = "No evidence of pneumonia."
        start = text.index("pneumonia")
        loader = Mock()
        loader.config = OpenMedConfig(use_medical_tokenizer=False)
        pipeline = Mock(
            return_value=[
                {
                    "entity_group": "CONDITION",
                    "score": 0.99,
                    "start": start,
                    "end": start + len("pneumonia"),
                    "word": "pneumonia",
                }
            ]
        )
        pipeline.tokenizer = Mock()
        loader.create_pipeline.return_value = pipeline
        loader.get_max_sequence_length.return_value = 128

        from openmed import analyze_text

        plain = analyze_text(
            text,
            model_name="model",
            loader=loader,
            sentence_detection=False,
        )
        contextualized = analyze_text(
            text,
            model_name="model",
            loader=loader,
            sentence_detection=False,
            assert_context=True,
        )

        assert "clinical_context" not in plain.entities[0].metadata
        assert contextualized.entities[0].metadata["clinical_context"] == {
            "negation": "negated",
            "uncertainty": "certain",
            "experiencer": "patient",
            "temporality": "recent",
        }
        assert "assert_context" not in loader.create_pipeline.call_args.kwargs

    def test_analyze_text_rejects_model_name_and_model_id_together(self):
        """Ambiguous model selection should fail before loading anything."""
        from openmed import analyze_text

        with pytest.raises(ValueError, match="Pass only one of model_name or model_id"):
            analyze_text(
                "Patient has diabetes.",
                model_name="OpenMed/some-model",
                model_id="OpenMed/other-model",
            )

    @patch("openmed.processing.sentences.segment_text")
    @patch("openmed.format_predictions")
    @patch("openmed.ModelLoader")
    def test_analyze_text_attaches_max_length(
        self,
        mock_loader_cls,
        mock_format_predictions,
        mock_segment_text,
    ):
        loader = Mock()
        pipeline = Mock(return_value=[{"entity": "LABEL", "score": 0.9, "word": "foo"}])
        pipeline.tokenizer = Mock()
        loader.create_pipeline.return_value = pipeline
        loader.get_max_sequence_length.return_value = 256
        mock_loader_cls.return_value = loader
        mock_format_predictions.return_value = "ok"
        mock_segment_text.return_value = [
            SentenceSpan("sample text", 0, len("sample text"))
        ]

        from openmed import analyze_text

        analyze_text("sample text", model_name="model")

        pipeline.assert_called_once()
        call_args, call_kwargs = pipeline.call_args
        assert call_args == (["sample text"],)
        assert call_kwargs == {}
        assert mock_format_predictions.called
        kwargs = mock_format_predictions.call_args.kwargs
        assert kwargs["metadata"]["max_length"] == 256
        assert kwargs["metadata"]["sentence_detection"] is True
        assert pipeline.tokenizer.model_max_length == 256

    @patch("openmed.processing.sentences.segment_text")
    @patch("openmed.format_predictions")
    @patch("openmed.ModelLoader")
    def test_analyze_text_respects_truncation_flag(
        self,
        mock_loader_cls,
        mock_format_predictions,
        mock_segment_text,
    ):
        loader = Mock()
        pipeline = Mock(return_value=[{"entity": "LABEL", "score": 0.9, "word": "foo"}])
        loader.create_pipeline.return_value = pipeline
        loader.get_max_sequence_length.return_value = 1024
        mock_loader_cls.return_value = loader
        mock_format_predictions.return_value = "ok"
        mock_segment_text.return_value = [
            SentenceSpan("sample text", 0, len("sample text"))
        ]
        pipeline.tokenizer = Mock()

        from openmed import analyze_text

        analyze_text(
            "sample text",
            model_name="model",
            max_length=128,
            truncation=False,
            sentence_detection=False,
        )

        pipeline.assert_called_once()
        call_args, call_kwargs = pipeline.call_args
        assert call_args == ("sample text",)
        assert call_kwargs == {}
        loader.get_max_sequence_length.assert_not_called()
        assert pipeline.tokenizer.model_max_length == 0

    @patch("openmed.processing.sentences.segment_text")
    @patch("openmed.ModelLoader")
    def test_sentence_detection_attaches_metadata(
        self,
        mock_loader_cls,
        mock_segment_text,
    ):
        loader = Mock()
        pipeline = Mock(
            return_value=[
                {
                    "entity": "COND",
                    "score": 0.9,
                    "word": "First",
                    "start": 0,
                    "end": 5,
                },
                {
                    "entity": "COND",
                    "score": 0.85,
                    "word": "Second",
                    "start": 17,
                    "end": 23,
                },
            ]
        )
        pipeline.tokenizer = Mock()
        loader.create_pipeline.return_value = pipeline
        loader.get_max_sequence_length.return_value = 384
        mock_loader_cls.return_value = loader

        text = "First sentence. Second sentence."
        mock_segment_text.return_value = [
            SentenceSpan("First sentence.", 0, 15),
            SentenceSpan("Second sentence.", 16, 32),
        ]

        from openmed import analyze_text

        result = analyze_text(
            text,
            model_name="model",
            output_format="dict",
        )

        assert len(result.entities) == 2
        first, second = result.entities
        assert first.start == 0
        assert first.metadata["sentence_index"] == 0
        assert first.metadata["sentence_text"] == "First sentence."
        assert second.metadata["sentence_index"] == 1
        assert second.metadata["sentence_text"] == "Second sentence."
        assert second.start >= second.metadata["sentence_start"]
        assert result.metadata["sentence_count"] == 2
        assert result.metadata["sentence_detection"] is True
        assert pipeline.tokenizer.model_max_length == 384

    @patch("openmed.processing.sentences.segment_text")
    @patch("openmed.ModelLoader")
    def test_analyze_text_forwards_explicit_sentence_backend(
        self,
        mock_loader_cls,
        mock_segment_text,
    ):
        loader = Mock()
        pipeline = Mock(return_value=[])
        pipeline.tokenizer = Mock()
        loader.create_pipeline.return_value = pipeline
        loader.get_max_sequence_length.return_value = 384
        mock_loader_cls.return_value = loader
        mock_segment_text.return_value = [SentenceSpan("sample text", 0, 11)]

        from openmed import analyze_text

        analyze_text(
            "sample text",
            model_name="model",
            sentence_backend="yasbd",
        )

        mock_segment_text.assert_called_once_with(
            "sample text",
            language="en",
            clean=False,
            segmenter=None,
            backend="yasbd",
        )

    @patch("openmed.processing.sentences.segment_text")
    @patch("openmed.ModelLoader")
    def test_analyze_text_explicit_yasbd_missing_dependency_fails_clearly(
        self,
        mock_loader_cls,
        mock_segment_text,
    ):
        loader = Mock()
        pipeline = Mock(return_value=[])
        pipeline.tokenizer = Mock()
        loader.create_pipeline.return_value = pipeline
        loader.get_max_sequence_length.return_value = 384
        mock_loader_cls.return_value = loader
        mock_segment_text.side_effect = ImportError(
            "Install the optional extra with `pip install 'openmed[yasbd]'`."
        )

        from openmed import analyze_text

        with pytest.raises(ImportError, match=r"openmed\[yasbd\]"):
            analyze_text(
                "sample text",
                model_name="model",
                sentence_backend="yasbd",
            )

    @patch("openmed.processing.sentences.segment_text")
    @patch("openmed.ModelLoader")
    def test_analyze_text_auto_keeps_optional_sentence_fallback(
        self,
        mock_loader_cls,
        mock_segment_text,
    ):
        loader = Mock()
        pipeline = Mock(return_value=[])
        pipeline.tokenizer = Mock()
        loader.create_pipeline.return_value = pipeline
        loader.get_max_sequence_length.return_value = 384
        mock_loader_cls.return_value = loader
        mock_segment_text.side_effect = ImportError("pySBD unavailable")

        from openmed import analyze_text

        result = analyze_text("sample text", model_name="model")

        assert result.metadata["sentence_detection"] is False

    @pytest.mark.parametrize("use_medical_tokenizer", [False, True])
    @patch("openmed.processing.sentences.segment_text")
    def test_aggregated_entity_is_split_at_sentence_and_line_boundaries(
        self,
        mock_segment_text,
        use_medical_tokenizer,
    ):
        text = "Cyclopalm\nOndam"
        mock_segment_text.return_value = [
            SentenceSpan("Cyclopalm", 0, 9),
            SentenceSpan("Ondam", 10, 15),
        ]

        loader = Mock()
        loader.config = OpenMedConfig(use_medical_tokenizer=use_medical_tokenizer)
        pipeline = Mock(
            return_value=[
                {
                    "entity_group": "CHEM",
                    "score": 0.954,
                    "word": text,
                    "start": 0,
                    "end": len(text),
                }
            ]
        )
        pipeline.tokenizer = Mock()
        loader.create_pipeline.return_value = pipeline
        loader.get_max_sequence_length.return_value = 384

        from openmed import analyze_text

        result = analyze_text(text, model_name="model", loader=loader)

        assert [
            (entity.text, entity.start, entity.end) for entity in result.entities
        ] == [
            ("Cyclopalm", 0, 9),
            ("Ondam", 10, 15),
        ]
        assert [entity.metadata["sentence_index"] for entity in result.entities] == [
            0,
            1,
        ]

    @patch("openmed.processing.sentences.segment_text")
    @patch("openmed.format_predictions")
    @patch("openmed.ModelLoader")
    def test_sentence_detection_batches_large_inputs(
        self,
        mock_loader_cls,
        mock_format_predictions,
        mock_segment_text,
    ):
        loader = Mock()
        sentences_fixture = (
            Path(__file__).resolve().parents[1] / "fixtures" / "long_clinical_note.txt"
        )
        long_text = sentences_fixture.read_text().strip()
        sentence_lines = [
            line.strip() for line in long_text.splitlines() if line.strip()
        ]

        segments = []
        cursor = 0
        for sentence in sentence_lines:
            start = long_text.index(sentence, cursor)
            end = start + len(sentence)
            segments.append(SentenceSpan(sentence, start, end))
            cursor = end

        mock_segment_text.return_value = segments

        pipeline = Mock(return_value=[[] for _ in segments])
        pipeline.tokenizer = Mock()
        loader.create_pipeline.return_value = pipeline
        loader.get_max_sequence_length.return_value = 512
        mock_loader_cls.return_value = loader
        mock_format_predictions.return_value = "ok"

        from openmed import analyze_text

        analyze_text(long_text, model_name="model")

        pipeline.assert_called_once()
        call_args, call_kwargs = pipeline.call_args
        assert isinstance(call_args[0], list)
        assert 0 < len(call_args[0]) < len(segments)
        assert call_kwargs == {}

        fmt_kwargs = mock_format_predictions.call_args.kwargs
        assert fmt_kwargs["metadata"]["sentence_count"] == len(segments)

    @patch("openmed.core.models.HF_AVAILABLE", True)
    @patch("openmed.core.models.AutoConfig")
    @patch("openmed.core.models.AutoTokenizer")
    @patch("openmed.core.models.AutoModelForTokenClassification")
    def test_load_model_success(
        self, mock_model_class, mock_tokenizer_class, mock_config_class
    ):
        """Test successful model loading."""
        # Setup mocks
        mock_config = Mock()
        mock_config.num_labels = 5
        mock_config.problem_type = "token_classification"
        mock_config.architectures = ["BertForTokenClassification"]
        mock_config_class.from_pretrained.return_value = mock_config

        mock_tokenizer = Mock()
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer

        mock_model = Mock()
        mock_model.config = mock_config
        mock_model_class.from_pretrained.return_value = mock_model

        loader = ModelLoader()
        result = loader.load_model("test-model")

        assert "model" in result
        assert "tokenizer" in result
        assert "config" in result
        assert result["model"] == mock_model
        assert result["tokenizer"] == mock_tokenizer
        assert result["config"] == mock_config

    @patch("openmed.core.models.HF_AVAILABLE", True)
    @patch("openmed.core.models.AutoConfig")
    def test_load_model_failure(self, mock_config_class):
        """Test model loading failure."""
        mock_config_class.from_pretrained.side_effect = Exception("Model not found")

        loader = ModelLoader()
        with pytest.raises(ValueError, match="Could not load model"):
            loader.load_model("nonexistent-model")

    @patch("openmed.core.models.HF_AVAILABLE", True)
    @patch("openmed.core.backends._module_available", lambda _: True)
    @patch("openmed.core.models.pipeline")
    def test_create_pipeline(self, mock_pipeline):
        """Test pipeline creation."""
        mock_pipeline_instance = Mock()
        mock_pipeline.return_value = mock_pipeline_instance

        loader = ModelLoader(OpenMedConfig(backend="hf"))

        # Mock the load_model method
        with patch.object(loader, "load_model") as mock_load:
            mock_load.return_value = {
                "model": Mock(),
                "tokenizer": Mock(),
                "config": Mock(),
            }

            result = loader.create_pipeline("test-model")

            assert result == mock_pipeline_instance
            mock_pipeline.assert_called_once()

    @patch("openmed.core.models.HF_AVAILABLE", True)
    @patch("openmed.core.backends._module_available", lambda _: True)
    @patch("openmed.core.models.pipeline")
    def test_create_pipeline_reuses_cached_pipeline(self, mock_pipeline):
        """Repeated pipeline creation should reuse the cached pipeline."""
        first_pipeline = Mock()
        second_pipeline = Mock()
        mock_pipeline.side_effect = [first_pipeline, second_pipeline]

        loader = ModelLoader(OpenMedConfig(backend="hf"))

        result_one = loader.create_pipeline("test-model", aggregation_strategy="simple")
        result_two = loader.create_pipeline("test-model", aggregation_strategy="simple")

        assert result_one is first_pipeline
        assert result_two is first_pipeline
        mock_pipeline.assert_called_once()

    @patch("openmed.core.models.HF_AVAILABLE", True)
    def test_unload_model_releases_matching_cache_entries(self):
        """Unloading one model should keep other cached models intact."""
        loader = ModelLoader(OpenMedConfig(default_org="OpenMed"))
        model_name = "OpenMed/test-model"
        other_name = "OpenMed/other-model"
        loader._models[model_name] = Mock()
        loader._tokenizers[model_name] = Mock()
        loader._pipelines[(model_name, "token-classification", "simple")] = Mock()
        loader._pipelines[(other_name, "token-classification", "simple")] = Mock()

        with patch.object(loader, "_release_cached_memory") as release_memory:
            released = loader.unload_model("test-model")

        assert released == {
            "model_name": model_name,
            "models": 1,
            "tokenizers": 1,
            "pipelines": 1,
        }
        assert model_name not in loader._models
        assert model_name not in loader._tokenizers
        assert (model_name, "token-classification", "simple") not in loader._pipelines
        assert (other_name, "token-classification", "simple") in loader._pipelines
        release_memory.assert_called_once()

    @patch("openmed.core.models.HF_AVAILABLE", True)
    def test_unload_all_models_clears_all_cache_entries(self):
        """Unloading all models should clear every loader cache."""
        loader = ModelLoader()
        loader._models["OpenMed/test-model"] = Mock()
        loader._tokenizers["OpenMed/test-model"] = Mock()
        loader._pipelines[("OpenMed/test-model", "token-classification")] = Mock()
        loader._pipelines[("OpenMed/other-model", "token-classification")] = Mock()

        with patch.object(loader, "_release_cached_memory") as release_memory:
            released = loader.unload_all_models()

        assert released == {"models": 1, "tokenizers": 1, "pipelines": 2}
        assert loader._models == {}
        assert loader._tokenizers == {}
        assert loader._pipelines == {}
        release_memory.assert_called_once()

    @patch("openmed.core.models.HF_AVAILABLE", True)
    def test_loaded_models_reports_cache_counts_by_model(self):
        """Loaded model reporting should aggregate cache state by model id."""
        loader = ModelLoader()
        loader._models["OpenMed/test-model"] = Mock()
        loader._tokenizers["OpenMed/test-model"] = Mock()
        loader._pipelines[("OpenMed/test-model", "token-classification")] = Mock()
        loader._pipelines[("OpenMed/test-model", "token-classification", "max")] = (
            Mock()
        )

        assert loader.loaded_models() == {
            "OpenMed/test-model": {
                "models": 1,
                "tokenizers": 1,
                "pipelines": 2,
            }
        }

    @patch("openmed.core.models.HF_AVAILABLE", True)
    @patch("openmed.core.backends.get_backend")
    def test_create_pipeline_dispatches_non_hf_backend(self, mock_get_backend):
        """Non-HF backends should be routed through the backend registry."""
        backend = Mock()
        backend.create_pipeline.return_value = Mock()
        mock_get_backend.return_value = backend

        loader = ModelLoader(OpenMedConfig(backend="mlx"))
        result = loader.create_pipeline("test-model", aggregation_strategy="simple")

        assert result is backend.create_pipeline.return_value
        backend.create_pipeline.assert_called_once_with(
            "test-model",
            task="token-classification",
            aggregation_strategy="simple",
            use_fast_tokenizer=True,
        )

    @patch("openmed.core.models.HF_AVAILABLE", True)
    @patch("openmed.core.models.pipeline")
    @patch("openmed.core.backends.get_backend")
    def test_create_pipeline_auto_falls_back_to_hf_when_backend_fails(
        self,
        mock_get_backend,
        mock_pipeline,
    ):
        """Auto-detect should fall back to HF if the preferred backend errors."""
        backend = Mock()
        backend.create_pipeline.side_effect = RuntimeError("mlx failed")
        mock_get_backend.return_value = backend

        loader = ModelLoader(OpenMedConfig())
        result = loader.create_pipeline("test-model", aggregation_strategy="simple")

        assert result is mock_pipeline.return_value
        mock_pipeline.assert_called_once()

    @patch("openmed.core.models.HF_AVAILABLE", True)
    @patch("openmed.core.backends.get_backend")
    def test_create_pipeline_explicit_backend_does_not_fallback(
        self,
        mock_get_backend,
    ):
        """Explicit backend selection should surface backend failures."""
        backend = Mock()
        backend.create_pipeline.side_effect = RuntimeError("mlx failed")
        mock_get_backend.return_value = backend

        loader = ModelLoader(OpenMedConfig(backend="mlx"))
        with pytest.raises(RuntimeError, match="mlx failed"):
            loader.create_pipeline("test-model", aggregation_strategy="simple")

    @patch("openmed.core.models.HF_AVAILABLE", True)
    def test_get_model_info_success(self):
        """Test successful model info retrieval from the committed registry."""
        loader = ModelLoader()
        result = loader.get_model_info("disease_detection_tiny")

        assert result is not None
        assert result.model_id == "OpenMed/OpenMed-NER-DiseaseDetect-TinyMed-135M"

    @patch("openmed.core.models.HF_AVAILABLE", True)
    def test_get_model_info_failure(self):
        """Test model info lookup failure."""
        loader = ModelLoader()
        result = loader.get_model_info("nonexistent-model")

        assert result is None


class TestLoadModelFunction:
    """Test cases for the load_model convenience function."""

    @patch("openmed.core.models.ModelLoader")
    def test_load_model_function(self, mock_loader_class):
        """Test the load_model convenience function."""
        mock_loader = Mock()
        mock_result = {"model": Mock(), "tokenizer": Mock(), "config": Mock()}
        mock_loader.load_model.return_value = mock_result
        mock_loader_class.return_value = mock_loader

        result = load_model("test-model")

        assert result == mock_result
        mock_loader_class.assert_called_once()
        mock_loader.load_model.assert_called_once_with("test-model")
