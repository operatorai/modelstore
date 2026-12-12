import logging
from unittest.mock import Mock

from click.testing import CliRunner

from modelstore import __main__ as cli_module


def test_debug_option_is_scoped_to_the_invocation(monkeypatch):
    logger = logging.getLogger("modelstore")
    default_level = logger.level
    levels = []
    store = Mock()

    def upload(domain, model):
        levels.append(logger.level)
        return {"model": {"model_id": "example"}}

    store.upload.side_effect = upload
    monkeypatch.setattr(cli_module.modelstorecli, "model_store_from_env", lambda: store)
    runner = CliRunner()
    args = ["upload", "test", __file__]
    normal = runner.invoke(cli_module.cli, args)
    debug = runner.invoke(cli_module.cli, ["--debug", *args])

    assert normal.exit_code == 0, normal.output
    assert debug.exit_code == 0, debug.output
    assert levels == [default_level, logging.DEBUG]
    assert logger.level == default_level
