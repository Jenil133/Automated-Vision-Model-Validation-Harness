import pytest

from harness.registry import Registry, RegistryError


def test_register_get_roundtrip():
    reg = Registry("thing")

    @reg.register("a")
    def make_a():
        return "A"

    assert reg.get("a") is make_a
    assert reg.names() == ["a"]


def test_duplicate_registration_raises():
    reg = Registry("thing")
    reg.register("a")(lambda: 1)
    with pytest.raises(RegistryError, match="duplicate thing registration"):
        reg.register("a")(lambda: 2)


def test_unknown_name_lists_available():
    reg = Registry("thing")
    reg.register("alpha")(lambda: 1)
    reg.register("beta")(lambda: 2)
    with pytest.raises(RegistryError, match=r"unknown thing 'gamma'.*alpha.*beta"):
        reg.get("gamma")
