import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def app(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts/setup_joycon_bluetooth.py"
    spec = importlib.util.spec_from_file_location("joycon_bluetooth_setup_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.RULE_PATH = tmp_path / "joycon.rules"
    module.USB_ROOT = tmp_path / "usb"
    module.USB_ROOT.mkdir()
    monkeypatch.setattr(module.os, "geteuid", lambda: 0)
    calls = []
    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    return module, calls


def test_admin_permission_is_required_before_any_change(app, monkeypatch):
    module, calls = app
    monkeypatch.setattr(module.os, "geteuid", lambda: 1000)
    with pytest.raises(SystemExit, match="管理员权限"):
        module.main()
    assert not module.RULE_PATH.exists()
    assert calls == []


def test_existing_different_rule_is_preserved(app):
    module, calls = app
    module.RULE_PATH.write_text("existing administrator configuration\n")
    with pytest.raises(SystemExit, match="未覆盖"):
        module.main()
    assert module.RULE_PATH.read_text() == "existing administrator configuration\n"
    assert calls == []


def test_only_the_realtek_bluetooth_receiver_is_changed_and_install_is_repeatable(app):
    module, calls = app
    for name, vendor, product in [("3-6", "0bda", "a725"), ("3-14", "13d3", "3602"), ("3-9", "0bda", "c811")]:
        device = module.USB_ROOT / name
        (device / "power").mkdir(parents=True)
        (device / "idVendor").write_text(vendor)
        (device / "idProduct").write_text(product)
        (device / "power/control").write_text("auto\n")
    (module.USB_ROOT / "3-6:1.0").mkdir()
    module.main()
    module.main()
    assert (module.USB_ROOT / "3-6/power/control").read_text().strip() == "on"
    assert (module.USB_ROOT / "3-14/power/control").read_text().strip() == "auto"
    assert (module.USB_ROOT / "3-9/power/control").read_text().strip() == "auto"
    assert module.RULE_PATH.read_text() == module.RULES
    assert module.RULE_PATH.stat().st_mode & 0o777 == 0o644
    assert len(calls) == 2


def test_rule_is_installed_even_when_the_receiver_is_unplugged(app, capsys):
    module, _ = app
    module.main()
    assert module.RULE_PATH.read_text() == module.RULES
    assert "下次插入时自动应用" in capsys.readouterr().out
