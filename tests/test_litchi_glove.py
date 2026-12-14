from __future__ import annotations

import builtins
import sys
from typing import Any

import pytest

from stator_teleop.inputs import (
    LitchiGloveHandInput,
    create_hand_input,
    list_hand_inputs,
)


def test_litchi_glove_placeholder_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "litchi-glove" in list_hand_inputs()

    adapter = create_hand_input("litchi-glove", sides=("left",))
    assert isinstance(adapter, LitchiGloveHandInput)
    assert adapter.name == "litchi_glove"
    assert adapter.poll(1.0) == {}

    real_import = builtins.__import__

    def forbid_legacy_sdk(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "litchi_glove_sdk" or name.startswith("litchi_glove_sdk."):
            raise AssertionError("Placeholder must not import legacy litchi_glove_sdk")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "litchi_glove_sdk", raising=False)
    monkeypatch.setattr(builtins, "__import__", forbid_legacy_sdk)

    with pytest.raises(NotImplementedError, match="placeholder"):
        adapter.start()

    adapter.close()
    adapter.close()


def test_litchi_glove_placeholder_readonly_surface_and_validation() -> None:
    public_attrs = [a for a in dir(LitchiGloveHandInput) if not a.startswith("_")]
    assert set(public_attrs) == {"name", "start", "poll", "close"}

    with pytest.raises(ValueError, match="Unknown hand side"):
        LitchiGloveHandInput(sides=("middle",))  # type: ignore[arg-type]
