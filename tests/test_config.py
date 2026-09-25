from src.data import TRAINING_DEFAULTS, load_yaml_config


def test_missing_training_keys_and_text_column_get_defaults(tmp_path):
    path = tmp_path / "minimal.yaml"
    path.write_text(
        "dataset: {train: a, validation: b, test: c}\n"
        "questions: [{name: q, type: yesno, label_column: q}]\n"
        "training: {epochs: 2}\n"
    )
    config = load_yaml_config(str(path))
    assert config["dataset"]["text_column"] == "text"
    assert config["training"]["epochs"] == 2
    assert config["training"]["model"] == TRAINING_DEFAULTS["model"]
