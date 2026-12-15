"""Hot 60 Hz control-loop tick execution, profile-state binding, and hand retargeter cache."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
import logging
import threading
import time
from typing import Any

from stator_teleop.core import (
    ArmInputSample,
    ArmJointSample,
    ArmSide,
    EmbodimentProfile,
    HandGroupProfile,
    HandInputFrame,
    HumanHandFrame,
    OneEuroConfig,
    Pose,
    SessionConfig,
    TeleopCommand,
)
from stator_teleop.inputs import ArmInputAdapter
from stator_teleop.mapping import (
    HandRetargeter,
    IncrementalArmMapper,
    JointArmMapper,
    LowPassHandRetargeter,
    resolve_hand_retargeter,
    validate_lp_alpha,
)
from stator_teleop.session.sharpa_v4 import (
    SHARPA_V4_RETARGETER_NAME,
    AsyncSharpaV4HandRetargeter,
    SideScopedHandRetargeter,
    probe_sharpa_v4_available,
)
from stator_teleop.session.wuji_sdk import (
    WUJI_SDK_RETARGETER_NAME,
    WujiSdkHandRetargeter,
    probe_wuji_sdk_available,
)
from stator_teleop.sink.base import verify_stop_confirmed

logger = logging.getLogger(__name__)

_V4_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "assets_dir",
        "worker_python",
        "filter_alpha",
        "startup_timeout_s",
        "response_timeout_s",
    }
)
_SIDE_RESETTABLE_TYPES: tuple[type[Any], ...] = (
    AsyncSharpaV4HandRetargeter,
    WujiSdkHandRetargeter,
)


def build_profile_state(
    profile: EmbodimentProfile,
    config: SessionConfig,
    arm_input: ArmInputAdapter | None,
) -> tuple[
    dict[ArmSide, IncrementalArmMapper | JointArmMapper],
    dict[ArmSide, bool],
    dict[ArmSide, bool],
    dict[ArmSide, int],
    dict[ArmSide, bool],
]:
    mappers: dict[ArmSide, IncrementalArmMapper | JointArmMapper] = {}
    side_sens = getattr(arm_input, "side_joint_sensitivity", None)
    side_max_delta = getattr(arm_input, "side_max_relative_delta", None)
    side_max_vel = getattr(arm_input, "side_max_target_velocity", None)
    side_filter_cutoff = getattr(arm_input, "side_filter_min_cutoff", None)
    side_mapping_mode = getattr(arm_input, "side_mapping_mode", None)
    for side, arm_prof in profile.arms.items():
        if arm_prof.control_space == "joint":
            dof = len(arm_prof.joint_names)
            if dof <= 0:
                raise ValueError(
                    f"Joint-space arm profile {arm_prof.group!r} must declare joint_names"
                )
            side_joint_cfg = config.joint_arm_mapping_overrides.get(
                side, config.joint_arm_mapping
            )
            if side not in config.joint_arm_mapping_overrides:
                sens = (
                    side_joint_cfg.joint_sensitivity
                    if side_joint_cfg.joint_sensitivity is not None
                    else (
                        side_sens.get(side) if isinstance(side_sens, Mapping) else None
                    )
                )
                max_delta = (
                    side_joint_cfg.max_relative_delta_rad
                    if side_joint_cfg.max_relative_delta_rad is not None
                    else (
                        side_max_delta.get(side)
                        if isinstance(side_max_delta, Mapping)
                        else None
                    )
                )
                max_vels = (
                    side_joint_cfg.max_target_velocities_rad_s
                    if side_joint_cfg.max_target_velocities_rad_s is not None
                    else (
                        side_max_vel.get(side)
                        if (
                            side_joint_cfg.max_target_velocity_rad_s <= 0.0
                            and isinstance(side_max_vel, Mapping)
                        )
                        else None
                    )
                )
                one_euro = side_joint_cfg.one_euro
                if (
                    isinstance(side_filter_cutoff, Mapping)
                    and side in side_filter_cutoff
                ):
                    cutoff = float(side_filter_cutoff[side])
                    one_euro = (
                        None
                        if cutoff <= 0.0
                        else OneEuroConfig(min_cutoff=cutoff, beta=0.3, d_cutoff=1.0)
                    )
                mode = side_joint_cfg.mode
                if (
                    not config.explicit_joint_mode
                    and isinstance(side_mapping_mode, Mapping)
                    and side in side_mapping_mode
                ):
                    mode = side_mapping_mode[side]
                if (
                    sens is not side_joint_cfg.joint_sensitivity
                    or max_delta is not side_joint_cfg.max_relative_delta_rad
                    or max_vels is not side_joint_cfg.max_target_velocities_rad_s
                    or one_euro != side_joint_cfg.one_euro
                    or mode != side_joint_cfg.mode
                ):
                    side_joint_cfg = replace(
                        side_joint_cfg,
                        one_euro=one_euro,
                        mode=mode,
                        joint_sensitivity=sens,
                        max_relative_delta_rad=max_delta,
                        max_target_velocities_rad_s=max_vels,
                    )
            mappers[side] = JointArmMapper(
                side_joint_cfg,
                dof=dof,
                joint_limits=arm_prof.joint_limits,
            )
        else:
            mappers[side] = IncrementalArmMapper(
                config.arm_mapping,
                arm_prof.base_frame,
            )
    grip_released = {side: not config.start_clutched for side in profile.arms}
    clutch_override = {side: False for side in profile.arms}
    hand_retarget_drops = {side: 0 for side in profile.hands}
    hand_active = {side: False for side in profile.hands}
    return (
        mappers,
        grip_released,
        clutch_override,
        hand_retarget_drops,
        hand_active,
    )


class HandRetargeterManager:
    """Caches, resets, and closes per-side hand retargeters without leaking session state."""

    def __init__(
        self,
        *,
        explicit_retargeter: HandRetargeter | None = None,
        explicit_retargeters: Mapping[ArmSide, HandRetargeter] | None = None,
    ) -> None:
        self._explicit: HandRetargeter | None = explicit_retargeter
        self._explicit_by_side: dict[ArmSide, HandRetargeter] = {}
        if explicit_retargeters is not None:
            for side, retargeter in explicit_retargeters.items():
                if side not in ("left", "right"):
                    raise ValueError(f"Invalid hand_retargeters side: {side!r}")
                self._explicit_by_side[side] = retargeter
        self._cached: dict[tuple[ArmSide, type], HandRetargeter] = {}
        self._shared_v4: dict[tuple[Any, ...], AsyncSharpaV4HandRetargeter] = {}
        self._auto_v4_fallback_reasons: dict[tuple[Any, ...], str] = {}
        self._v4_fallback_warned: bool = False
        self._prewarmed_wuji_sdk: dict[ArmSide, WujiSdkHandRetargeter] = {}
        self._auto_wuji_sdk_fallback_reason: str | None = None
        self._wuji_sdk_fallback_warned: bool = False
        self._prepared: bool = False
        self._meta_lock = threading.Lock()
        self._resolved_names: dict[ArmSide, str] = {}

    def clear_cache(self) -> None:
        self._cached.clear()
        for v4 in self._shared_v4.values():
            v4.reset()
        for wuji_sdk in self._prewarmed_wuji_sdk.values():
            wuji_sdk.reset()
        with self._meta_lock:
            self._resolved_names = {}

    def close(self) -> None:
        """Close all managed hand retargeters (including async V4 workers) idempotently."""
        all_objs: list[Any] = []
        for obj in (*self._cached.values(), *self._shared_v4.values()):
            cur: Any = obj
            while cur is not None:
                all_objs.append(cur)
                cur = getattr(cur, "inner", None)
        seen_ids: set[int] = set()
        for obj in all_objs:
            obj_id = id(obj)
            if obj_id in seen_ids:
                continue
            seen_ids.add(obj_id)
            close_fn = getattr(obj, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception as exc:
                    logger.warning("Ignoring hand retargeter close error: %s", exc)
        self._cached.clear()
        self._shared_v4.clear()
        self._auto_v4_fallback_reasons.clear()
        self._v4_fallback_warned = False
        self._prewarmed_wuji_sdk.clear()
        self._auto_wuji_sdk_fallback_reason = None
        self._wuji_sdk_fallback_warned = False
        self._prepared = False
        with self._meta_lock:
            self._resolved_names = {}

    def prepare(
        self,
        profile: EmbodimentProfile,
        config: SessionConfig,
        *,
        has_hand_input: bool = True,
    ) -> None:
        """Eagerly construct explicit or auto ``sharpa-v4`` / ``wuji-sdk`` retargeters before the 60 Hz loop starts."""
        if self._explicit is not None:
            return
        requested_v4_sides: list[ArmSide] = []
        auto_sharpa_sides: list[ArmSide] = []
        requested_wuji_sides: list[ArmSide] = []
        auto_wuji_sides: list[ArmSide] = []
        for side, hand_prof in profile.hands.items():
            if side in self._explicit_by_side:
                continue
            name = config.hand_retargeter_overrides.get(side, config.hand_retargeter)
            if name == SHARPA_V4_RETARGETER_NAME:
                requested_v4_sides.append(side)
            elif has_hand_input and name == "auto" and hand_prof.hand_model == "sharpa":
                auto_sharpa_sides.append(side)
            elif name == WUJI_SDK_RETARGETER_NAME:
                requested_wuji_sides.append(side)
            elif has_hand_input and name == "auto" and hand_prof.hand_model == "wuji":
                auto_wuji_sides.append(side)
        for side, name in config.hand_retargeter_overrides.items():
            if side in self._explicit_by_side:
                continue
            if name == SHARPA_V4_RETARGETER_NAME and side not in requested_v4_sides:
                requested_v4_sides.append(side)
            elif name == WUJI_SDK_RETARGETER_NAME and side not in requested_wuji_sides:
                requested_wuji_sides.append(side)
        try:
            if requested_v4_sides:
                for side in requested_v4_sides:
                    self._get_or_create_v4(self.config_for_side(side, config), config)
            elif config.hand_retargeter == SHARPA_V4_RETARGETER_NAME:
                self._get_or_create_v4(dict(config.hand_retargeter_config), config)
            if requested_wuji_sides:
                for side in requested_wuji_sides:
                    self._get_or_create_wuji_sdk(side)
            elif config.hand_retargeter == WUJI_SDK_RETARGETER_NAME:
                for side in ("left", "right"):
                    if side not in self._explicit_by_side:
                        self._get_or_create_wuji_sdk(side)
        except Exception:
            self.close()
            raise
        for side in auto_sharpa_sides:
            self._prepare_auto_v4(self.config_for_side(side, config), config)
        for side in auto_wuji_sides:
            self._prepare_auto_wuji_sdk(side)
        if has_hand_input:
            self._prepared = True

    def reset(
        self,
        sides: Sequence[ArmSide] | None,
        profile_hands: Mapping[ArmSide, HandGroupProfile],
    ) -> None:
        seen_ids: set[int] = set()
        if sides is None:
            targets: list[HandRetargeter] = []
            if self._explicit is not None:
                targets.append(self._explicit)
            targets.extend(self._explicit_by_side.values())
            targets.extend(self._cached.values())
            targets.extend(self._shared_v4.values())
            targets.extend(self._prewarmed_wuji_sdk.values())
            for retargeter in targets:
                obj_id = id(retargeter)
                if obj_id in seen_ids:
                    continue
                seen_ids.add(obj_id)
                cur_inner = getattr(retargeter, "inner", None)
                while cur_inner is not None:
                    seen_ids.add(id(cur_inner))
                    cur_inner = getattr(cur_inner, "inner", None)
                reset_fn = getattr(retargeter, "reset", None)
                if callable(reset_fn):
                    reset_fn()
            return

        side_set = set(sides)
        for side in sorted(side_set):
            explicit = self._explicit_by_side.get(side)
            if isinstance(explicit, _SIDE_RESETTABLE_TYPES):
                explicit.reset(side)
                seen_ids.add(id(explicit))
            elif explicit is not None:
                obj_id = id(explicit)
                if obj_id not in seen_ids:
                    seen_ids.add(obj_id)
                    reset_fn = getattr(explicit, "reset", None)
                    if callable(reset_fn):
                        reset_fn()
            for (cached_side, _), retargeter in self._cached.items():
                if cached_side != side:
                    continue
                if isinstance(retargeter, _SIDE_RESETTABLE_TYPES):
                    retargeter.reset(side)
                    seen_ids.add(id(retargeter))
                else:
                    obj_id = id(retargeter)
                    if obj_id not in seen_ids:
                        seen_ids.add(obj_id)
                        cur_inner = getattr(retargeter, "inner", None)
                        while cur_inner is not None:
                            seen_ids.add(id(cur_inner))
                            cur_inner = getattr(cur_inner, "inner", None)
                        reset_fn = getattr(retargeter, "reset", None)
                        if callable(reset_fn):
                            reset_fn()
            prewarmed_wuji = self._prewarmed_wuji_sdk.get(side)
            if prewarmed_wuji is not None and id(prewarmed_wuji) not in seen_ids:
                seen_ids.add(id(prewarmed_wuji))
                prewarmed_wuji.reset(side)

        if isinstance(self._explicit, _SIDE_RESETTABLE_TYPES):
            for side in sorted(side_set):
                self._explicit.reset(side)
        elif self._explicit is not None and (
            not profile_hands or set(profile_hands).issubset(side_set)
        ):
            obj_id = id(self._explicit)
            if obj_id not in seen_ids:
                seen_ids.add(obj_id)
                reset_fn = getattr(self._explicit, "reset", None)
                if callable(reset_fn):
                    reset_fn()

    @staticmethod
    def config_for_side(side: ArmSide, config: SessionConfig) -> dict[str, Any]:
        merged = dict(config.hand_retargeter_config)
        side_cfg = config.hand_retargeter_side_configs.get(side)
        if side_cfg:
            merged.update(side_cfg)
        return merged

    @staticmethod
    def _v4_options(
        retargeter_cfg: Mapping[str, Any],
        config: SessionConfig,
    ) -> tuple[str | None, str | None, float, float, float]:
        raw_assets = retargeter_cfg.get("assets_dir")
        assets_dir = (
            str(raw_assets) if raw_assets is not None else config.sharpa_v4_assets_dir
        )
        raw_python = retargeter_cfg.get("worker_python")
        worker_python = (
            str(raw_python) if raw_python is not None else config.sharpa_v4_python
        )
        filter_alpha = float(
            retargeter_cfg.get("filter_alpha", config.sharpa_v4_filter_alpha)
        )
        startup_timeout_s = float(retargeter_cfg.get("startup_timeout_s", 30.0))
        response_timeout_s = float(retargeter_cfg.get("response_timeout_s", 2.0))
        return (
            assets_dir,
            worker_python,
            filter_alpha,
            startup_timeout_s,
            response_timeout_s,
        )

    @staticmethod
    def _wrap_v4_for_side(
        v4: AsyncSharpaV4HandRetargeter,
        side: ArmSide,
        retargeter_cfg: Mapping[str, Any],
    ) -> HandRetargeter:
        raw_lp_alpha = retargeter_cfg.get("lp_alpha")
        if raw_lp_alpha is not None:
            lp_alpha = validate_lp_alpha(raw_lp_alpha, label="lp_alpha")
            if lp_alpha < 1.0:
                return LowPassHandRetargeter(
                    SideScopedHandRetargeter(v4, side),
                    alpha=lp_alpha,
                )
        return v4

    def _get_or_create_v4(
        self,
        retargeter_cfg: Mapping[str, Any],
        config: SessionConfig,
    ) -> AsyncSharpaV4HandRetargeter:
        key = self._v4_options(retargeter_cfg, config)
        existing = self._shared_v4.get(key)
        if existing is not None and not existing.closed:
            return existing
        (
            assets_dir,
            worker_python,
            filter_alpha,
            startup_timeout_s,
            response_timeout_s,
        ) = key
        v4 = AsyncSharpaV4HandRetargeter(
            assets_dir=assets_dir,
            worker_python=worker_python,
            filter_alpha=filter_alpha,
            startup_timeout_s=startup_timeout_s,
            response_timeout_s=response_timeout_s,
        )
        self._shared_v4[key] = v4
        return v4

    @staticmethod
    def _resolve_sharpa_skeleton_fallback(
        sample: HandInputFrame,
        hand_prof: HandGroupProfile,
        retargeter_cfg: Mapping[str, Any],
    ) -> HandRetargeter:
        fallback_cfg = {
            k: v for k, v in retargeter_cfg.items() if k not in _V4_CONFIG_KEYS
        }
        return resolve_hand_retargeter(
            "sharpa-skeleton",
            sample,
            hand_prof,
            config=fallback_cfg or None,
        )

    def _prepare_auto_v4(
        self,
        retargeter_cfg: Mapping[str, Any],
        config: SessionConfig,
    ) -> AsyncSharpaV4HandRetargeter | None:
        v4_key = self._v4_options(retargeter_cfg, config)
        existing = self._shared_v4.get(v4_key)
        if existing is not None and not existing.closed:
            return existing
        cached_reason = self._auto_v4_fallback_reasons.get(v4_key)
        if cached_reason is not None:
            self._warn_v4_fallback(cached_reason)
            return None
        assets_dir, worker_python, _, _, _ = v4_key
        available, reason = probe_sharpa_v4_available(
            assets_dir=assets_dir,
            worker_python=worker_python,
        )
        if not available:
            self._auto_v4_fallback_reasons[v4_key] = reason
            self._warn_v4_fallback(reason)
            return None
        try:
            return self._get_or_create_v4(retargeter_cfg, config)
        except Exception as exc:
            fail_reason = f"Sharpa V4 startup failed: {exc}"
            self._auto_v4_fallback_reasons[v4_key] = fail_reason
            self._warn_v4_fallback(fail_reason)
            return None

    def _warn_v4_fallback(self, reason: str) -> None:
        if self._v4_fallback_warned:
            return
        self._v4_fallback_warned = True
        logger.warning(
            "Sharpa V4 retargeter unavailable (%s); falling back to geometric "
            "'sharpa-skeleton'. Install litchi-hardware-sharpa, stage V4 assets "
            "(LITCHI_RETARGET_V4_ASSETS_DIR / --sharpa-v4-assets-dir), and ensure "
            "the CPython 3.10 retarget-v4 interpreter "
            "(LITCHI_RETARGET_V4_PYTHON / --sharpa-v4-python) is configured.",
            reason,
        )

    @staticmethod
    def _wrap_wuji_sdk_for_side(
        retargeter: WujiSdkHandRetargeter,
        retargeter_cfg: Mapping[str, Any],
    ) -> HandRetargeter:
        raw_lp_alpha = retargeter_cfg.get("lp_alpha")
        if raw_lp_alpha is not None:
            lp_alpha = validate_lp_alpha(raw_lp_alpha, label="lp_alpha")
            if lp_alpha < 1.0:
                return LowPassHandRetargeter(retargeter, alpha=lp_alpha)
        return retargeter

    def _get_or_create_wuji_sdk(self, side: ArmSide) -> WujiSdkHandRetargeter:
        existing = self._prewarmed_wuji_sdk.get(side)
        if existing is not None:
            return existing
        retargeter = WujiSdkHandRetargeter(sides=(side,))
        self._prewarmed_wuji_sdk[side] = retargeter
        return retargeter

    def _prepare_auto_wuji_sdk(self, side: ArmSide) -> WujiSdkHandRetargeter | None:
        existing = self._prewarmed_wuji_sdk.get(side)
        if existing is not None:
            return existing
        if self._auto_wuji_sdk_fallback_reason is not None:
            self._warn_wuji_sdk_fallback(self._auto_wuji_sdk_fallback_reason)
            return None
        if not self._prewarmed_wuji_sdk:
            available, reason = probe_wuji_sdk_available()
            if not available:
                self._auto_wuji_sdk_fallback_reason = reason
                self._warn_wuji_sdk_fallback(reason)
                return None
        try:
            return self._get_or_create_wuji_sdk(side)
        except Exception as exc:
            fail_reason = f"Wuji SDK startup failed: {exc}"
            self._prewarmed_wuji_sdk.clear()
            self._auto_wuji_sdk_fallback_reason = fail_reason
            self._warn_wuji_sdk_fallback(fail_reason)
            return None

    def _warn_wuji_sdk_fallback(self, reason: str) -> None:
        if self._wuji_sdk_fallback_warned:
            return
        self._wuji_sdk_fallback_warned = True
        logger.warning(
            "Wuji SDK retargeter unavailable (%s); falling back to geometric "
            "'wuji-skeleton'. Install the optional extra with: uv sync --extra wuji",
            reason,
        )

    def resolved_name(self, side: ArmSide, config: SessionConfig) -> str:
        explicit_side = self._explicit_by_side.get(side)
        if explicit_side is not None:
            return explicit_side.name
        if self._explicit is not None:
            return self._explicit.name
        with self._meta_lock:
            cached_name = self._resolved_names.get(side)
        if cached_name is not None:
            return cached_name
        return config.hand_retargeter_overrides.get(side, config.hand_retargeter)

    def metadata(
        self, profile: EmbodimentProfile, config: SessionConfig
    ) -> dict[str, Any]:
        sides_meta: dict[str, str] = {
            side: self.resolved_name(side, config) for side in profile.hands
        }
        meta: dict[str, Any] = {
            "default": config.hand_retargeter,
            "sides": sides_meta,
        }
        if config.hand_retargeter_config:
            meta["config"] = dict(config.hand_retargeter_config)
        if config.hand_retargeter_side_configs:
            meta["side_configs"] = {
                side: dict(cfg)
                for side, cfg in config.hand_retargeter_side_configs.items()
                if cfg
            }
        return meta

    def get(
        self,
        side: ArmSide,
        sample: HandInputFrame,
        hand_prof: HandGroupProfile,
        config: SessionConfig,
    ) -> HandRetargeter:
        explicit_side = self._explicit_by_side.get(side)
        if explicit_side is not None:
            return explicit_side
        if self._explicit is not None:
            return self._explicit
        key = (side, type(sample))
        retargeter = self._cached.get(key)
        if retargeter is None:
            retargeter_name = config.hand_retargeter_overrides.get(
                side, config.hand_retargeter
            )
            retargeter_cfg = self.config_for_side(side, config)
            if retargeter_name == SHARPA_V4_RETARGETER_NAME:
                v4 = self._get_or_create_v4(retargeter_cfg, config)
                retargeter = self._wrap_v4_for_side(v4, side, retargeter_cfg)
            elif retargeter_name == WUJI_SDK_RETARGETER_NAME:
                wuji_sdk = self._get_or_create_wuji_sdk(side)
                retargeter = self._wrap_wuji_sdk_for_side(wuji_sdk, retargeter_cfg)
            elif (
                retargeter_name == "auto"
                and hand_prof.hand_model == "sharpa"
                and isinstance(sample, HumanHandFrame)
            ):
                v4_key = self._v4_options(retargeter_cfg, config)
                existing = self._shared_v4.get(v4_key)
                if existing is not None and not existing.closed:
                    retargeter = self._wrap_v4_for_side(existing, side, retargeter_cfg)
                elif v4_key in self._auto_v4_fallback_reasons:
                    retargeter = self._resolve_sharpa_skeleton_fallback(
                        sample, hand_prof, retargeter_cfg
                    )
                elif self._prepared:
                    reason = (
                        "Sharpa V4 was not pre-warmed before the control loop started; "
                        "avoiding synchronous worker startup on the 60 Hz tick"
                    )
                    self._auto_v4_fallback_reasons[v4_key] = reason
                    self._warn_v4_fallback(reason)
                    retargeter = self._resolve_sharpa_skeleton_fallback(
                        sample, hand_prof, retargeter_cfg
                    )
                else:
                    v4 = self._prepare_auto_v4(retargeter_cfg, config)
                    if v4 is not None:
                        retargeter = self._wrap_v4_for_side(v4, side, retargeter_cfg)
                    else:
                        retargeter = self._resolve_sharpa_skeleton_fallback(
                            sample, hand_prof, retargeter_cfg
                        )
            elif (
                retargeter_name == "auto"
                and hand_prof.hand_model == "wuji"
                and isinstance(sample, HumanHandFrame)
            ):
                existing_wuji = self._prewarmed_wuji_sdk.get(side)
                if existing_wuji is not None:
                    retargeter = self._wrap_wuji_sdk_for_side(
                        existing_wuji, retargeter_cfg
                    )
                elif self._auto_wuji_sdk_fallback_reason is not None:
                    retargeter = resolve_hand_retargeter(
                        "wuji-skeleton",
                        sample,
                        hand_prof,
                        config=retargeter_cfg or None,
                    )
                elif self._prepared:
                    reason = (
                        "Wuji SDK was not pre-warmed before the control loop started; "
                        "avoiding synchronous session startup on the 60 Hz tick"
                    )
                    self._auto_wuji_sdk_fallback_reason = reason
                    self._warn_wuji_sdk_fallback(reason)
                    retargeter = resolve_hand_retargeter(
                        "wuji-skeleton",
                        sample,
                        hand_prof,
                        config=retargeter_cfg or None,
                    )
                else:
                    wuji_sdk = self._prepare_auto_wuji_sdk(side)
                    if wuji_sdk is not None:
                        retargeter = self._wrap_wuji_sdk_for_side(
                            wuji_sdk, retargeter_cfg
                        )
                    else:
                        retargeter = resolve_hand_retargeter(
                            "wuji-skeleton",
                            sample,
                            hand_prof,
                            config=retargeter_cfg or None,
                        )
            else:
                retargeter = resolve_hand_retargeter(
                    retargeter_name,
                    sample,
                    hand_prof,
                    config=retargeter_cfg or None,
                )
            self._cached[key] = retargeter
            with self._meta_lock:
                self._resolved_names = {**self._resolved_names, side: retargeter.name}
        return retargeter


def execute_control_tick(
    session: Any, now_s: float | None = None
) -> TeleopCommand | None:
    """Execute one strictly non-blocking control-loop tick for *session*."""
    if session.phase not in ("connecting", "running"):
        return None

    step_t0 = time.perf_counter()
    try:
        tick_s = time.monotonic() if now_s is None else float(now_s)
        session._tick_thread_id = threading.get_ident()
        session.stats.ticks += 1

        session._drain_connect_result(tick_s)
        session._drain_tool_result(tick_s)
        session._drain_recording_errors(tick_s)
        session._drain_hand_retargeter_reset()

        if session._connection_state == "connected":
            lease_err = session._sink_lease_error()
            if lease_err is not None:
                session._handle_transport_drop(lease_err, tick_s, context="lease")

        for trigger in session._triggers:
            for event in trigger.poll(tick_s):
                if not session._handle_trigger(event, tick_s=tick_s):
                    return None

        if session._connection_state != "connected":
            if session._arm_input is not None:
                session._arm_input.poll(tick_s)
            if session._hand_input is not None:
                session._hand_input.poll(tick_s)
            session._drain_input_events()
            if (
                not session._connection.in_flight
                and session._next_retry_at is not None
                and tick_s >= session._next_retry_at
            ):
                session._launch_connect_worker()
            return TeleopCommand()

        if session._hold.is_inhibited:
            if session._hold.needs_apply:
                session._apply_hold_in_step(tick_s)
            if session._arm_input is not None:
                session._arm_input.poll(tick_s)
            if session._hand_input is not None:
                session._hand_input.poll(tick_s)
            session._drain_input_events()
            session._observe_input_faults(tick_s)
            return TeleopCommand()

        if session._homing.state in ("arming", "moving"):
            home_cmd = session._step_homing(tick_s)
            if session._homing.is_moving or home_cmd is not None:
                if session._arm_input is not None:
                    session._arm_input.poll(tick_s)
                if session._hand_input is not None:
                    session._hand_input.poll(tick_s)
                session._drain_input_events()
                session._observe_input_faults(tick_s)
                return home_cmd

        arm_targets: dict[str, Pose] = {}
        arm_joint_targets: dict[str, tuple[float, ...]] = {}
        hand_targets: dict[str, tuple[float, ...]] = {}
        teach_locked = (
            session._free_drive_active or session._pending_action == "TEACH ON"
        )

        if session._arm_input is not None:
            arm_samples = session._arm_input.poll(tick_s)
            session._write_sidecar_arm_samples(arm_samples)

            disengaged_sides: list[ArmSide] = []
            for side in session.profile.arms:
                mapper = session._arm_mappers[side]
                sample = arm_samples.get(side)
                if sample is None:
                    continue

                if teach_locked:
                    continue
                if session._clutch_override[side]:
                    if mapper.state == "clutched":
                        mapper.begin_align()
                elif session.config.require_grip:
                    if sample.gripped:
                        if mapper.state == "clutched" and session.grip_released[side]:
                            mapper.begin_align()
                    else:
                        session.grip_released[side] = True
                        if mapper.state in ("aligning", "engaged", "paused"):
                            was_active = mapper.state in ("aligning", "engaged")
                            mapper.set_clutched()
                            if was_active:
                                disengaged_sides.append(side)
                else:
                    if mapper.state == "clutched" and session.grip_released[side]:
                        mapper.begin_align()

            include_coupled_hands = (
                bool(session.config.hands_follow_arms)
                and not session._hands_independent
            )
            groups_to_stop = session._groups_for_sides(
                disengaged_sides,
                include_hands=include_coupled_hands,
            )
            if groups_to_stop:
                try:
                    stop_res = session.sink.stop(
                        "controlled_stop", groups=groups_to_stop
                    )
                    verify_stop_confirmed(
                        stop_res,
                        level="controlled_stop",
                        requested_groups=groups_to_stop,
                        allow_none=True,
                    )
                except Exception as exc:
                    session._hold.mark_motion_unknown(groups_to_stop)
                    if session._handle_sink_error(
                        exc,
                        tick_s=tick_s,
                        context="stop",
                        sides=disengaged_sides,
                    ):
                        return TeleopCommand()
                else:
                    session._hold.mark_motion_stopped(groups_to_stop)
            if disengaged_sides and not session._hands_independent:
                session._reset_hand_retargeters(disengaged_sides)
            for side in disengaged_sides:
                session._emit_recording_marker(
                    "clutch_paused",
                    {"side": side, "target": "arm", "source": "grip"},
                )

            any_aligning = any(
                session._arm_mappers[side].state == "aligning"
                for side in session.profile.arms
            )
            snapshot = None
            if any_aligning:
                try:
                    snapshot = session.sink.observe(session.profile.arm_groups(), ())
                except Exception as exc:
                    if session._handle_sink_error(
                        exc, tick_s=tick_s, context="observe"
                    ):
                        return TeleopCommand()
                    snapshot = None

            paused_sides: list[ArmSide] = []
            engaged_paused_sides: list[ArmSide] = []
            for side, arm_prof in session.profile.arms.items():
                mapper = session._arm_mappers[side]
                prev_state = mapper.state
                sample = arm_samples.get(side)
                if isinstance(mapper, JointArmMapper):
                    joint_sample = (
                        sample if isinstance(sample, ArmJointSample) else None
                    )
                    robot_joints = (
                        snapshot.arm_joints.get(arm_prof.group)
                        if snapshot is not None
                        else None
                    )
                    target_q = mapper.step(joint_sample, robot_joints, tick_s)
                    if target_q is not None:
                        arm_joint_targets[arm_prof.group] = target_q
                else:
                    pose_sample = sample if isinstance(sample, ArmInputSample) else None
                    robot_pose = (
                        snapshot.arm_poses.get(arm_prof.group)
                        if snapshot is not None
                        else None
                    )
                    target_pose = mapper.step(pose_sample, robot_pose, tick_s)
                    if target_pose is not None:
                        arm_targets[arm_prof.group] = target_pose

                if prev_state != "engaged" and mapper.state == "engaged":
                    session._record_event(
                        "INFO",
                        f"arm.{side}",
                        f"Arm {side} ({arm_prof.group}) engaged",
                    )
                    logger.info("Arm %s (%s) engaged", side, arm_prof.group)
                    if prev_state == "paused":
                        session._emit_recording_marker(
                            "clutch_engaged",
                            {
                                "side": side,
                                "target": "arm",
                                "source": (
                                    "input_recovery"
                                    if session._clutch_override[side]
                                    else "grip"
                                ),
                            },
                        )
                    elif not session._clutch_override[side]:
                        session._emit_recording_marker(
                            "clutch_engaged",
                            {"side": side, "target": "arm", "source": "grip"},
                        )
                if prev_state in ("aligning", "engaged") and mapper.state == "paused":
                    session._record_event(
                        "WARN",
                        f"arm.{side}",
                        f"Arm {side} ({arm_prof.group}) paused (sample_present={sample is not None})",
                    )
                    logger.warning(
                        "Arm %s (%s) paused (sample_present=%s)",
                        side,
                        arm_prof.group,
                        sample is not None,
                    )
                    paused_sides.append(side)
                    if prev_state == "engaged":
                        engaged_paused_sides.append(side)

            paused_groups = session._groups_for_sides(
                paused_sides,
                include_hands=include_coupled_hands,
            )
            if paused_groups:
                try:
                    stop_res = session.sink.stop(
                        "controlled_stop", groups=paused_groups
                    )
                    verify_stop_confirmed(
                        stop_res,
                        level="controlled_stop",
                        requested_groups=paused_groups,
                        allow_none=True,
                    )
                except Exception as exc:
                    session._hold.mark_motion_unknown(paused_groups)
                    if session._handle_sink_error(
                        exc, tick_s=tick_s, context="stop", sides=paused_sides
                    ):
                        return TeleopCommand()
                else:
                    session._hold.mark_motion_stopped(paused_groups)
            if paused_sides and not session._hands_independent:
                session._reset_hand_retargeters(paused_sides)
            for side in engaged_paused_sides:
                session._emit_recording_marker(
                    "clutch_paused",
                    {"side": side, "target": "arm", "source": "input_timeout"},
                )

        if session._hand_input is not None:
            hand_samples = session._hand_input.poll(tick_s)
            session._write_sidecar_hand_samples(hand_samples)

            active_hands: dict[ArmSide, bool] = {
                side: False for side in session.profile.hands
            }
            if not session._hands_clutched:
                any_arm_engaged = any(
                    m.state == "engaged" for m in session._arm_mappers.values()
                )
                for side, sample in hand_samples.items():
                    hand_prof = session.profile.hands.get(side)
                    if hand_prof is None:
                        continue
                    if session._hands_independent:
                        side_active = True
                    elif session._arm_input is None:
                        side_active = not session._hand_only_disengaged
                    elif side in session._arm_mappers:
                        side_active = session._arm_mappers[side].state == "engaged"
                    else:
                        side_active = any_arm_engaged
                    if not side_active:
                        continue
                    active_hands[side] = True
                    retargeter = session._hand_retargeter_mgr.get(
                        side, sample, hand_prof, session.config
                    )
                    positions = retargeter.retarget(sample, hand_prof)
                    if positions is not None:
                        hand_targets[hand_prof.group] = positions
                        session._telemetry.record_hand_positions(side, positions)
                    else:
                        with session._telemetry_lock:
                            session._hand_retarget_drops[side] = (
                                session._hand_retarget_drops.get(side, 0) + 1
                            )
            with session._telemetry_lock:
                session._hand_active = active_hands

        session._drain_input_events()
        session._observe_input_faults(tick_s)

        cmd = TeleopCommand(
            arm_poses=arm_targets,
            arm_joints=arm_joint_targets,
            hand_joints=hand_targets,
            ttl_s=session.config.servo_ttl_s,
            max_linear_step_m=session.config.max_linear_step_m,
            max_angular_step_rad=session.config.max_angular_step_rad,
            max_joint_step_rad=session.config.max_joint_step_rad,
        )
        if not cmd.is_empty():
            commanded_groups = (
                *cmd.arm_poses.keys(),
                *cmd.arm_joints.keys(),
                *cmd.hand_joints.keys(),
            )
            try:
                session.sink.send_servo(cmd)
            except Exception as exc:
                session._hold.mark_motion_unknown(commanded_groups)
                affected_sides = [
                    side
                    for side, arm_prof in session.profile.arms.items()
                    if arm_prof.group in cmd.arm_poses
                    or arm_prof.group in cmd.arm_joints
                ]
                if session._handle_sink_error(
                    exc,
                    tick_s=tick_s,
                    context="send_servo",
                    sides=affected_sides or None,
                ):
                    return TeleopCommand()
                return None
            session.stats.commands_sent += 1
            session._hold.mark_motion_active(commanded_groups)
            session._record_sidecar_command(tick_s, cmd)
            return cmd

        return None
    finally:
        step_ms = (time.perf_counter() - step_t0) * 1000.0
        session._telemetry.record_step_timing(step_ms, time.monotonic())
