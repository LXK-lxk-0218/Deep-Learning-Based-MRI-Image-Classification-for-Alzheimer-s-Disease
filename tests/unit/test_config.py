from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from tests.helpers import MiniProject, write_yaml

from alzheimer_mri.common.errors import ConfigError
from alzheimer_mri.common.yaml_io import load_yaml_mapping
from alzheimer_mri.data.config import load_dataset_config, load_exclude_list
from alzheimer_mri.models.manifest import load_models_manifest
from alzheimer_mri.train.config import load_train_config


def test_duplicate_yaml_key_is_rejected(tmp_path: Path) -> None:
    config = tmp_path / "duplicate.yaml"
    config.write_text("a: 1\na: 2\n", encoding="utf-8")
    with pytest.raises(ConfigError) as error:
        load_yaml_mapping(config)
    assert "重复键" in str(error.value)
    assert "a" in str(error.value)
    assert "duplicate.yaml" in str(error.value)


def test_unquoted_yes_is_not_a_boolean(
    mini_project: MiniProject,
) -> None:
    text = mini_project.config_path.read_text(encoding="utf-8")
    assert "enabled: true" in text
    mini_project.config_path.write_text(
        text.replace("enabled: true", "enabled: yes", 1),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError) as error:
        load_dataset_config(mini_project.config_path, mini_project.root)
    message = str(error.value)
    assert "checks.readable.enabled" in message
    assert "应为布尔值" in message


def test_unknown_key_suggests_the_intended_field(
    mini_project: MiniProject,
) -> None:
    data = yaml.safe_load(mini_project.train_config_path.read_text(encoding="utf-8"))
    data["seeed"] = 99
    write_yaml(mini_project.train_config_path, data)
    with pytest.raises(ConfigError) as error:
        load_train_config(mini_project.train_config_path, mini_project.root)
    message = str(error.value)
    assert "seeed" in message
    assert "是不是想写 'seed'" in message
    assert "configs/train/mini.yaml" in message


def test_unknown_check_name_is_rejected(mini_project: MiniProject) -> None:
    data = yaml.safe_load(mini_project.config_path.read_text(encoding="utf-8"))
    data["checks"]["readble"] = data["checks"].pop("readable")
    write_yaml(mini_project.config_path, data)
    with pytest.raises(ConfigError) as error:
        load_dataset_config(mini_project.config_path, mini_project.root)
    assert "checks.readble" in str(error.value)
    assert "未知检查项" in str(error.value)


def test_unknown_model_is_rejected_at_config_load(
    mini_project: MiniProject,
) -> None:
    data = yaml.safe_load(mini_project.train_config_path.read_text(encoding="utf-8"))
    data["model"] = "resnett18"
    write_yaml(mini_project.train_config_path, data)
    with pytest.raises(ConfigError) as error:
        load_train_config(mini_project.train_config_path, mini_project.root)
    message = str(error.value)
    assert "未知模型" in message
    assert "resnett18" in message


def test_unknown_model_parameter_is_rejected_at_config_load(
    mini_project: MiniProject,
) -> None:
    data = yaml.safe_load(mini_project.models_path.read_text(encoding="utf-8"))
    data["models"]["small_cnn"]["params"]["dropoutt"] = 0.3
    write_yaml(mini_project.models_path, data)
    with pytest.raises(ConfigError) as error:
        load_train_config(mini_project.train_config_path, mini_project.root)
    message = str(error.value)
    assert "models.small_cnn.params" in message
    assert "未知模型参数" in message


def test_training_config_fingerprint_changes_with_effective_value(
    mini_project: MiniProject,
) -> None:
    first = load_train_config(mini_project.train_config_path, mini_project.root)
    second = load_train_config(
        mini_project.train_config_path,
        mini_project.root,
        overrides={"lr": 0.02},
    )
    assert first.fingerprint != second.fingerprint
    assert second.raw["optimizer"]["lr"] == 0.02


def test_models_manifest_enabled_flag_is_validated(
    mini_project: MiniProject,
) -> None:
    manifest = load_models_manifest(mini_project.root)
    assert manifest.entries["small_cnn"].enabled is True


def test_disabled_model_cannot_be_used_for_training(
    mini_project: MiniProject,
) -> None:
    data = yaml.safe_load(mini_project.models_path.read_text(encoding="utf-8"))
    data["models"]["small_cnn"]["enabled"] = False
    write_yaml(mini_project.models_path, data)
    with pytest.raises(ConfigError, match="模型已停用"):
        load_train_config(mini_project.train_config_path, mini_project.root)


def test_exclude_list_requires_paths_under_the_dataset_root(
    mini_project: MiniProject,
) -> None:
    write_yaml(
        mini_project.exclude_path,
        {
            "format_version": 1,
            "exclude": [{"path": "../outside.png", "reason": "bad path"}],
        },
    )
    with pytest.raises(ConfigError):
        load_exclude_list(
            mini_project.exclude_path,
            label="configs/datasets/mini/exclude.yaml",
        )
