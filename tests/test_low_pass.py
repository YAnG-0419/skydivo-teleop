from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stator_teleop.cli import main as cli_main
from stator_teleop.core import (
    FRANKA_LSHARPA_RG20_PROFILE,
    FRANKA_WUJI_PROFILE,
    HandGroupProfile,
    HandInputFrame,
    HandInputSample,
    SessionConfig,
)
from stator_teleop.mapping import (
    DirectJointHandRetargeter,
    FirstOrderLowPassFilter,
    HandRetargeter,
    LowPassHandRetargeter,
    WujiHandRetargeter,
    get_hand_retargeter,
    make_synthetic_human_hand_frame,
    register_hand_retargeter,
    resolve_hand_retargeter,
    validate_lp_alpha,
)
import stator_teleop.mapping.registry as retarget_registry

cli_main_module = importlib.import_module("stator_teleop.cli.main")


@pytest.mark.parametrize(
    "bad_alpha",
    [
        0.0,
        -0.01,
        -1.0,
        1.01,
        2.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        "0.5",
    ],
)
def test_validate_lp_alpha_rejects_invalid_values(bad_alpha: Any) -> None:
    with pytest.raises(ValueError, match="lp_alpha"):
        validate_lp_alpha(bad_alpha)
    with pytest.raises(ValueError, match="alpha"):
        FirstOrderLowPassFilter(bad_alpha)


def test_first_order_low_pass_filter_seed_smooth_reset_and_copy() -> None:
    lpf = FirstOrderLowPassFilter(0.25)
    assert lpf.alpha == pytest.approx(0.25)

    first = lpf.update([0.0, 2.0, 4.0])
    np.testing.assert_allclose(first, [0.0, 2.0, 4.0])
    first[0] = 999.0  # Mutating caller copy must not corrupt filter state.

    second = lpf.update([4.0, 2.0, 0.0])
    np.testing.assert_allclose(second, [1.0, 2.0, 3.0])

    third = lpf.update([4.0, 2.0, 0.0])
    np.testing.assert_allclose(third, [1.75, 2.0, 2.25])

    lpf.reset()
    reseeded = lpf.update([10.0, -5.0, 1.0])
    np.testing.assert_allclose(reseeded, [10.0, -5.0, 1.0])

    with pytest.raises(ValueError, match="shape"):
        lpf.update([1.0, 2.0])


def test_first_order_low_pass_filter_alpha_one_is_passthrough() -> None:
    lpf = FirstOrderLowPassFilter(1.0)
    np.testing.assert_allclose(lpf.update([0.1, 0.2]), [0.1, 0.2])
    np.testing.assert_allclose(lpf.update([0.9, -0.4]), [0.9, -0.4])


class _CountingStubRetargeter:
    name: str = "counting-stub"
    supported_models: tuple[str, ...] = ("wuji",)

    def __init__(self, *, scale: float = 1.0) -> None:
        self.scale = scale
        self.reset_calls = 0

    def retarget(
        self,
        sample: HandInputFrame,
        profile: HandGroupProfile,
    ) -> tuple[float, ...] | None:
        if not isinstance(sample, HandInputSample):
            return None
        return tuple(float(v) * self.scale for v in sample.positions)

    def reset(self) -> None:
        self.reset_calls += 1


def test_low_pass_hand_retargeter_decorator_behavior_none_and_reset() -> None:
    profile = FRANKA_WUJI_PROFILE.hands["left"]
    inner = _CountingStubRetargeter()
    wrapped = LowPassHandRetargeter(inner, alpha=0.5)

    assert isinstance(wrapped, HandRetargeter)
    assert wrapped.inner is inner
    assert wrapped.alpha == pytest.approx(0.5)
    assert wrapped.name == "counting-stub"
    assert wrapped.supported_models == ("wuji",)

    zeros = HandInputSample(
        side="left",
        joint_names=profile.canonical_joints,
        positions=(0.0,) * 20,
        stamp_s=1.0,
    )
    ones = HandInputSample(
        side="left",
        joint_names=profile.canonical_joints,
        positions=(1.0,) * 20,
        stamp_s=1.02,
    )

    out0 = wrapped.retarget(zeros, profile)
    assert out0 == pytest.approx((0.0,) * 20)

    # Wrong sample type yields None without mutating LPF state.
    wrong_frame = make_synthetic_human_hand_frame("left", curl=1.0, stamp_s=1.03)
    assert wrapped.retarget(wrong_frame, profile) is None

    out1 = wrapped.retarget(ones, profile)
    assert out1 == pytest.approx((0.5,) * 20)

    out2 = wrapped.retarget(ones, profile)
    assert out2 == pytest.approx((0.75,) * 20)

    # Reset clears both LPF state and delegates to inner.reset().
    wrapped.reset()
    assert inner.reset_calls == 1
    out_after_reset = wrapped.retarget(ones, profile)
    assert out_after_reset == pytest.approx((1.0,) * 20)


def test_low_pass_hand_retargeter_passthrough_and_joint_limit_preservation() -> None:
    base_profile = FRANKA_WUJI_PROFILE.hands["left"]
    tight_profile = HandGroupProfile(
        side=base_profile.side,
        group=base_profile.group,
        canonical_joints=base_profile.canonical_joints,
        home_positions=base_profile.home_positions,
        hand_model=base_profile.hand_model,
        unit=base_profile.unit,
        joint_limits=((0.0, 0.5),) * 20,
    )

    open_frame = make_synthetic_human_hand_frame("left", curl=0.0, stamp_s=1.0)
    fist_frame = make_synthetic_human_hand_frame("left", curl=1.0, stamp_s=1.02)

    raw_ret = WujiHandRetargeter()
    pass_ret = LowPassHandRetargeter(WujiHandRetargeter(), alpha=1.0)
    smooth_ret = LowPassHandRetargeter(WujiHandRetargeter(), alpha=0.4)

    raw_open = raw_ret.retarget(open_frame, tight_profile)
    raw_fist = raw_ret.retarget(fist_frame, tight_profile)
    assert raw_open is not None and raw_fist is not None

    assert pass_ret.retarget(open_frame, tight_profile) == pytest.approx(raw_open)
    assert pass_ret.retarget(fist_frame, tight_profile) == pytest.approx(raw_fist)

    s0 = smooth_ret.retarget(open_frame, tight_profile)
    s1 = smooth_ret.retarget(fist_frame, tight_profile)
    assert s0 is not None and s1 is not None
    expected_s1 = tuple(
        a + 0.4 * (b - a) for a, b in zip(raw_open, raw_fist, strict=True)
    )
    assert s1 == pytest.approx(expected_s1)
    assert all(0.0 <= v <= 0.5 for v in s0)
    assert all(0.0 <= v <= 0.5 for v in s1)


def test_registry_pops_validates_and_wraps_lp_alpha() -> None:
    caller_cfg = {"lp_alpha": 0.35}
    ret = get_hand_retargeter("wuji-skeleton", config=caller_cfg)
    assert caller_cfg == {"lp_alpha": 0.35}  # Caller mapping not mutated.
    assert isinstance(ret, LowPassHandRetargeter)
    assert isinstance(ret.inner, WujiHandRetargeter)
    assert ret.name == "wuji-skeleton"
    assert ret.supported_models == ("wuji",)
    assert ret.alpha == pytest.approx(0.35)

    # alpha == 1.0 disables filtering and returns unwrapped inner retargeter.
    unwrapped = get_hand_retargeter("wuji-skeleton", config={"lp_alpha": 1.0})
    assert isinstance(unwrapped, WujiHandRetargeter)
    assert not isinstance(unwrapped, LowPassHandRetargeter)

    # alpha is None also returns unwrapped inner retargeter.
    unwrapped_none = get_hand_retargeter("direct-joint", config={"lp_alpha": None})
    assert isinstance(unwrapped_none, DirectJointHandRetargeter)

    # Auto resolution wraps when lp_alpha < 1.0.
    g20_profile = FRANKA_LSHARPA_RG20_PROFILE.hands["right"]
    g20_frame = make_synthetic_human_hand_frame("right", curl=0.5, stamp_s=1.0)
    auto_ret = resolve_hand_retargeter(
        "auto", g20_frame, g20_profile, config={"lp_alpha": 0.4}
    )
    assert isinstance(auto_ret, LowPassHandRetargeter)
    assert auto_ret.name == "linker_g20-skeleton"

    # Custom factory receives remaining kwargs while lp_alpha is stripped.
    prev = retarget_registry._HAND_RETARGETERS.get("test-lpf-custom")
    called = False

    def _factory(**kwargs: Any) -> HandRetargeter:
        nonlocal called
        called = True
        return _CountingStubRetargeter(**kwargs)

    try:
        register_hand_retargeter("test-lpf-custom", _factory)
        custom = get_hand_retargeter(
            "test-lpf-custom", config={"scale": 2.5, "lp_alpha": 0.6}
        )
        assert isinstance(custom, LowPassHandRetargeter)
        assert isinstance(custom.inner, _CountingStubRetargeter)
        assert custom.inner.scale == pytest.approx(2.5)
        assert custom.alpha == pytest.approx(0.6)

        called = False
        with pytest.raises(ValueError, match="lp_alpha"):
            get_hand_retargeter("test-lpf-custom", config={"lp_alpha": 0.0})
        assert called is False
    finally:
        if prev is None:
            retarget_registry._HAND_RETARGETERS.pop("test-lpf-custom", None)
        else:
            retarget_registry._HAND_RETARGETERS["test-lpf-custom"] = prev


def test_cli_hand_lp_alpha_precedence_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_yaml = tmp_path / "retargeter.yaml"
    cfg_yaml.write_text(
        "default:\n  lp_alpha: 0.8\nleft:\n  lp_alpha: 0.2\n",
        encoding="utf-8",
    )

    captured: dict[str, Any] = {}

    class _CapturingSession:
        def __init__(
            self,
            profile: Any,
            config: SessionConfig,
            sink: Any,
            **kwargs: Any,
        ) -> None:
            captured["config"] = config

        def run(self, **kwargs: Any) -> Any:
            from stator_teleop.session.session import SessionStats

            return SessionStats(ticks=1)

    monkeypatch.setattr(cli_main_module, "TeleopSession", _CapturingSession)

    rc = cli_main(
        [
            "run",
            "--profile",
            "franka-wuji",
            "--arm-input",
            "none",
            "--hand-input",
            "synthetic-skeleton",
            "--retargeter-config",
            str(cfg_yaml),
            "--hand-lp-alpha",
            "0.4",
            "--no-tui",
            "--max-ticks",
            "1",
        ]
    )
    assert rc == 0
    cfg: SessionConfig = captured["config"]
    # CLI overrides YAML default, while explicit per-side YAML block stays intact.
    assert cfg.hand_retargeter_config == {"lp_alpha": 0.4}
    assert cfg.hand_retargeter_side_configs == {"left": {"lp_alpha": 0.2}}

    # --hand-lp-alpha 1.0 is valid (disables base filtering).
    rc_one = cli_main(
        [
            "run",
            "--profile",
            "franka-wuji",
            "--arm-input",
            "none",
            "--hand-lp-alpha",
            "1.0",
            "--no-tui",
            "--max-ticks",
            "1",
        ]
    )
    assert rc_one == 0
    assert captured["config"].hand_retargeter_config == {"lp_alpha": 1.0}

    for bad in ("0.0", "-0.2", "1.5", "nan"):
        with pytest.raises(ValueError, match="--hand-lp-alpha"):
            cli_main(
                [
                    "run",
                    "--profile",
                    "franka-wuji",
                    "--arm-input",
                    "none",
                    "--hand-lp-alpha",
                    bad,
                    "--no-tui",
                    "--max-ticks",
                    "1",
                ]
            )
