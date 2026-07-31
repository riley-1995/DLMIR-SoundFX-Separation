"""Every configuration key is also a command-line flag."""

from __future__ import annotations

import argparse

import pytest
import yaml

from core.experiment import parse_config_and_args


@pytest.fixture
def config_file(base_config, tmp_path):
    path = tmp_path / "conf.yml"
    path.write_text(yaml.safe_dump(base_config, sort_keys=False), encoding="utf-8")
    return path


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tag", default=None)
    parser.add_argument("--debug", action="store_true")


def test_config_is_returned_unchanged_without_overrides(base_config, config_file) -> None:
    conf, _ = parse_config_and_args(argv=["--config", str(config_file)])

    assert conf["training"]["batch_size"] == base_config["training"]["batch_size"]
    assert conf["model"]["name"] == "ConvTasNet"


def test_any_key_can_be_overridden(config_file) -> None:
    conf, _ = parse_config_and_args(
        argv=[
            "--config",
            str(config_file),
            "--batch_size",
            "8",
            "--n_repeats",
            "5",
            "--learning_rate",
            "0.01",
        ]
    )

    assert conf["training"]["batch_size"] == 8
    assert conf["model"]["n_repeats"] == 5
    assert conf["training"]["learning_rate"] == pytest.approx(0.01)


def test_overrides_keep_the_type_of_the_configured_value(config_file) -> None:
    conf, _ = parse_config_and_args(argv=["--config", str(config_file), "--batch_size", "8"])

    assert isinstance(conf["training"]["batch_size"], int)
    assert isinstance(conf["training"]["learning_rate"], float)
    assert isinstance(conf["model"]["causal"], bool)


def test_booleans_accept_string_spellings(config_file) -> None:
    conf, _ = parse_config_and_args(
        argv=["--config", str(config_file), "--causal", "True", "--save_predictions", "false"]
    )

    assert conf["model"]["causal"] is True
    assert conf["evaluation"]["save_predictions"] is False


def test_script_arguments_are_separated_from_config(config_file) -> None:
    conf, args = parse_config_and_args(
        add_arguments,
        argv=["--config", str(config_file), "--tag", "baseline", "--debug"],
    )

    assert args.tag == "baseline"
    assert args.debug is True
    assert args.config == str(config_file)
    assert "tag" not in conf and "main_args" not in conf


def test_section_names_survive_parsing(base_config, config_file) -> None:
    conf, _ = parse_config_and_args(argv=["--config", str(config_file)])

    assert set(conf) == set(base_config)


def test_unknown_flags_are_rejected(config_file) -> None:
    with pytest.raises(SystemExit):
        parse_config_and_args(argv=["--config", str(config_file), "--not_a_key", "1"])
