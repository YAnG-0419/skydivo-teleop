"""Read-only connection to a standalone Stator ImageService."""

from collections.abc import Sequence

from stator.client import RobotClient
from stator.core.state import ImageBatch
from stator_teleop.core import TlsSettings

from .transport import _resolve_tls_config


class StatorImages:
    """No Describe, lease, state subscription or station control connection."""

    def __init__(self, target: str, tls: TlsSettings | None = None):
        # RobotClient.__enter__ would call the separate control gateway's Describe.
        self._client = RobotClient(
            target,
            client_id="wuji_console_images",
            acquire_lease=False,
            rpc_timeout_s=2.0,
            tls=_resolve_tls_config(tls),
            shm=False,
        )

    def list_sources(self):
        return self._client.list_image_sources()

    def rgb_images(self, sensors: Sequence[str]) -> ImageBatch:
        return self._client.get_images(
            sensors=sensors, rgb_format="jpeg", use_cache=False
        )

    def close(self) -> None:
        self._client.close()
