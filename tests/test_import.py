from importlib import import_module


def test_package_import() -> None:
    assert import_module("echothread").__name__ == "echothread"
