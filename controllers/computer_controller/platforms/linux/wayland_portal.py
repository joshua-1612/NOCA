"""Linux Wayland observation & portal session bridge via XDG Desktop Portals.

Implements the native visual observation contract alongside ``x11.py`` using:
- ``org.freedesktop.portal.RemoteDesktop`` (v2) + ``org.freedesktop.portal.ScreenCast``
  for compositor-agnostic session authorization (KDE Plasma, GNOME, etc.);
- PipeWire + GStreamer (``pipewiresrc``) for low-latency RGBA frame capture.

All native pointer/keyboard input emissions remain strictly confined to
``computer_controller.services.input_controller`` (``_LinuxWaylandPortalBackend``),
which borrows the authorized portal session handle and stream map from this module.
"""

from __future__ import annotations

import logging
import os
import platform
import secrets
import threading
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

from PIL import Image

from computer_controller.contracts.scalars import RootKind
from computer_controller.platforms.linux.x11 import (
    NativeCapture,
    NativeDisplay,
    NativePointHit,
    NativeRect,
    NativeRoot,
    NativeScreenGeometry,
    NativeWindowPreflight,
    X11CapabilitySnapshot,
    X11CoordinateTransform,
    X11Unavailable,
    _session_type,
    _timestamp,
)


logger = logging.getLogger(__name__)

WAYLAND_PORTAL_PROVIDER = "linux-wayland-portal"
WAYLAND_PORTAL_INPUT_BACKEND = "wayland_portal"
WAYLAND_PORTAL_CAPTURE_BACKEND = "xdg_portal_pipewire"

_PORTAL_BUS_NAME = "org.freedesktop.portal.Desktop"
_PORTAL_OBJECT_PATH = "/org/freedesktop/portal/desktop"
_PORTAL_REQUEST_IFACE = "org.freedesktop.portal.Request"
_PORTAL_SESSION_IFACE = "org.freedesktop.portal.Session"
_REMOTE_DESKTOP_IFACE = "org.freedesktop.portal.RemoteDesktop"
_SCREENCAST_IFACE = "org.freedesktop.portal.ScreenCast"
_DBUS_PROPS_IFACE = "org.freedesktop.DBus.Properties"

# RemoteDesktop device bitmasks (freedesktop portal spec)
_DEVICE_KEYBOARD = 1
_DEVICE_POINTER = 2
# ScreenCast source & cursor bitmasks
_SOURCE_MONITOR = 1
_CURSOR_EMBEDDED = 2
_PERSIST_UNTIL_REVOKED = 2


def _default_restore_token_path() -> Path:
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg_data) if xdg_data else (Path.home() / ".local" / "share")
    return base / "noca-wayland" / "restore_token"


@dataclass(frozen=True)
class PortalStreamInfo:
    """Metadata for one authorized ScreenCast PipeWire monitor stream."""

    node_id: int
    display_id: str
    raw_x: int
    raw_y: int
    width: int
    height: int
    primary: bool = False
    scale: float = 1.0


@dataclass(frozen=True)
class PortalProbeResult:
    """Result of probing local Wayland portal + PipeWire prerequisites."""

    ready: bool
    reason: str | None
    remote_desktop_version: int | None = None
    screencast_version: int | None = None
    available_device_types: int = 0
    available_source_types: int = 0
    pipewiresrc_available: bool = False


class PortalBridgeProtocol(Protocol):
    """Minimal contract shared between WaylandPortalVisualNative and input_controller."""

    @property
    def is_open(self) -> bool: ...

    @property
    def session_handle(self) -> str | None: ...

    @property
    def dbus_connection(self) -> Any: ...

    def open_session(self, *, timeout_seconds: float = 60.0) -> tuple[PortalStreamInfo, ...]: ...

    def streams(self) -> tuple[PortalStreamInfo, ...]: ...

    def grab_frame(
        self,
        node_id: int,
        *,
        timeout_seconds: float = 2.0,
    ) -> Image.Image: ...

    def pointer_position(self) -> tuple[int, int]: ...

    def record_pointer_position(self, x: int, y: int) -> None: ...

    def map_root_to_stream(
        self,
        root_x: int,
        root_y: int,
    ) -> tuple[int, float, float] | None: ...

    def close(self) -> None: ...


_ACTIVE_BRIDGE_GUARD = threading.RLock()
_ACTIVE_BRIDGE: PortalBridgeProtocol | None = None


def get_active_portal_bridge() -> PortalBridgeProtocol | None:
    """Return the currently authorized Wayland portal session bridge, if any."""

    with _ACTIVE_BRIDGE_GUARD:
        if _ACTIVE_BRIDGE is not None and _ACTIVE_BRIDGE.is_open:
            return _ACTIVE_BRIDGE
        return None


def register_active_portal_bridge(bridge: PortalBridgeProtocol) -> None:
    with _ACTIVE_BRIDGE_GUARD:
        global _ACTIVE_BRIDGE
        _ACTIVE_BRIDGE = bridge


def unregister_active_portal_bridge(bridge: PortalBridgeProtocol) -> None:
    with _ACTIVE_BRIDGE_GUARD:
        global _ACTIVE_BRIDGE
        if _ACTIVE_BRIDGE is bridge:
            _ACTIVE_BRIDGE = None


def probe_wayland_portal_environment(
    env: Mapping[str, str],
) -> PortalProbeResult:
    """Probe Wayland session, D-Bus portals, and GStreamer pipewiresrc without UI prompts."""

    session = _session_type(env)
    if session != "wayland":
        return PortalProbeResult(ready=False, reason="not_wayland_session")

    dbus_addr = env.get("DBUS_SESSION_BUS_ADDRESS", "").strip()
    if not dbus_addr:
        # Standard systemd user bus socket path fallback check (read-only)
        uid = os.getuid()
        fallback = Path(f"/run/user/{uid}/bus")
        if not fallback.exists():
            return PortalProbeResult(ready=False, reason="dbus_session_unavailable")

    try:
        import gi

        gi.require_version("Gio", "2.0")
        gi.require_version("GLib", "2.0")
        gi.require_version("Gst", "1.0")
        from gi.repository import Gio, Gst
    except Exception:
        return PortalProbeResult(ready=False, reason="gi_unavailable")

    try:
        Gst.init(None)
        pipewiresrc_ok = Gst.ElementFactory.find("pipewiresrc") is not None
    except Exception:
        pipewiresrc_ok = False
    if not pipewiresrc_ok:
        return PortalProbeResult(
            ready=False,
            reason="pipewiresrc_unavailable",
            pipewiresrc_available=False,
        )

    try:
        conn = Gio.bus_get_sync(Gio.BusType.SESSION, None)
    except Exception:
        return PortalProbeResult(
            ready=False,
            reason="dbus_session_unavailable",
            pipewiresrc_available=True,
        )

    def _get_props(iface: str) -> dict[str, Any] | None:
        try:
            variant = conn.call_sync(
                _PORTAL_BUS_NAME,
                _PORTAL_OBJECT_PATH,
                _DBUS_PROPS_IFACE,
                "GetAll",
                GLib.Variant("(s)", (iface,)),
                GLib.VariantType("(a{sv})"),
                Gio.DBusCallFlags.NONE,
                2000,
                None,
            )
            return dict(variant.unpack()[0])
        except Exception:
            return None

    from gi.repository import GLib

    rd_props = _get_props(_REMOTE_DESKTOP_IFACE)
    sc_props = _get_props(_SCREENCAST_IFACE)
    if rd_props is None and sc_props is None:
        return PortalProbeResult(
            ready=False,
            reason="portal_unavailable",
            pipewiresrc_available=True,
        )
    if rd_props is None:
        return PortalProbeResult(
            ready=False,
            reason="remote_desktop_portal_unavailable",
            screencast_version=int(sc_props.get("version", 0)),
            pipewiresrc_available=True,
        )
    if sc_props is None:
        return PortalProbeResult(
            ready=False,
            reason="screencast_portal_unavailable",
            remote_desktop_version=int(rd_props.get("version", 0)),
            pipewiresrc_available=True,
        )

    device_types = int(rd_props.get("AvailableDeviceTypes", 0))
    source_types = int(sc_props.get("AvailableSourceTypes", 0))
    if (device_types & (_DEVICE_KEYBOARD | _DEVICE_POINTER)) != (
        _DEVICE_KEYBOARD | _DEVICE_POINTER
    ):
        return PortalProbeResult(
            ready=False,
            reason="remote_desktop_devices_unavailable",
            remote_desktop_version=int(rd_props.get("version", 0)),
            screencast_version=int(sc_props.get("version", 0)),
            available_device_types=device_types,
            available_source_types=source_types,
            pipewiresrc_available=True,
        )
    if not (source_types & _SOURCE_MONITOR):
        return PortalProbeResult(
            ready=False,
            reason="screencast_monitor_source_unavailable",
            remote_desktop_version=int(rd_props.get("version", 0)),
            screencast_version=int(sc_props.get("version", 0)),
            available_device_types=device_types,
            available_source_types=source_types,
            pipewiresrc_available=True,
        )

    return PortalProbeResult(
        ready=True,
        reason=None,
        remote_desktop_version=int(rd_props.get("version", 0)),
        screencast_version=int(sc_props.get("version", 0)),
        available_device_types=device_types,
        available_source_types=source_types,
        pipewiresrc_available=True,
    )


class _PipeWireStreamCapturer:
    """Maintains one warm GStreamer pipewiresrc pipeline for fast frame pulls."""

    def __init__(self, pw_fd: int, node_id: int) -> None:
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        Gst.init(None)
        self._gst = Gst
        self._node_id = node_id
        self._lock = threading.Lock()
        self._last_image: Image.Image | None = None
        self._closed = False

        # Duplicate the PipeWire FD so GStreamer owns its own descriptor.
        self._fd = os.dup(pw_fd)
        desc = (
            f"pipewiresrc fd={self._fd} path={node_id} do-timestamp=true keepalive-time=1000 ! "
            "videoconvert ! video/x-raw,format=RGBA ! "
            "appsink name=sink drop=true max-buffers=1 sync=false"
        )
        pipeline = Gst.parse_launch(desc)
        self._pipeline = pipeline
        self._sink = pipeline.get_by_name("sink")
        if self._sink is None:
            self.close()
            raise X11Unavailable("pipewire_appsink_unavailable")
        ret = self._pipeline.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            self.close()
            raise X11Unavailable("pipewire_pipeline_start_failed")

    def grab(self, *, timeout_seconds: float = 2.0) -> Image.Image:
        with self._lock:
            if self._closed:
                raise X11Unavailable("pipewire_stream_closed")
            timeout_ns = max(50_000_000, int(timeout_seconds * 1e9))
            # Pull freshest available sample; fall back to cached frame on idle static screen.
            pull_ns = 150_000_000 if self._last_image is not None else timeout_ns
            sample = self._sink.emit("try-pull-sample", pull_ns)
            if sample is not None:
                image = self._sample_to_image(sample)
                self._last_image = image
                return image.copy()
            if self._last_image is not None:
                return self._last_image.copy()
            raise X11Unavailable("pipewire_frame_timeout")

    def _sample_to_image(self, sample: Any) -> Image.Image:
        buf = sample.get_buffer()
        caps = sample.get_caps()
        structure = caps.get_structure(0)
        width = int(structure.get_value("width"))
        height = int(structure.get_value("height"))
        ok, map_info = buf.map(self._gst.MapFlags.READ)
        if not ok:
            raise X11Unavailable("pipewire_buffer_map_failed")
        try:
            raw = bytes(map_info.data)
        finally:
            buf.unmap(map_info)
        expected_stride = width * 4
        if len(raw) == expected_stride * height:
            return Image.frombytes("RGBA", (width, height), raw)
        # Handle row padding if PipeWire buffer stride > width * 4.
        if height > 0 and len(raw) % height == 0:
            stride = len(raw) // height
            return Image.frombytes("RGBA", (width, height), raw, "raw", "RGBA", stride, 1)
        raise X11Unavailable("pipewire_frame_size_mismatch")

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pipeline = getattr(self, "_pipeline", None)
            if pipeline is not None:
                try:
                    pipeline.set_state(self._gst.State.NULL)
                except Exception:
                    pass
            fd = getattr(self, "_fd", -1)
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
                self._fd = -1


class PortalSessionBridge:
    """Authorized XDG RemoteDesktop + ScreenCast session and PipeWire capturers."""

    def __init__(
        self,
        *,
        restore_token_path: Path | None = None,
        persist_permission: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self._restore_token_path = restore_token_path or _default_restore_token_path()
        self._persist_permission = persist_permission
        self._conn: Any = None
        self._session_handle: str | None = None
        self._pw_fd: int = -1
        self._streams: tuple[PortalStreamInfo, ...] = ()
        self._capturers: dict[int, _PipeWireStreamCapturer] = {}
        self._pointer_pos: tuple[int, int] = (0, 0)
        self._open = False

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._open and self._session_handle is not None

    @property
    def session_handle(self) -> str | None:
        with self._lock:
            return self._session_handle

    @property
    def dbus_connection(self) -> Any:
        with self._lock:
            return self._conn

    def _load_restore_token(self) -> str | None:
        if not self._persist_permission:
            return None
        try:
            token = self._restore_token_path.read_text(encoding="utf-8").strip()
            return token or None
        except OSError:
            return None

    def _save_restore_token(self, token: str) -> None:
        if not self._persist_permission or not token:
            return
        try:
            self._restore_token_path.parent.mkdir(parents=True, exist_ok=True)
            self._restore_token_path.write_text(token + "\n", encoding="utf-8")
            os.chmod(self._restore_token_path, 0o600)
        except OSError as exc:
            logger.debug("Could not persist Wayland portal restore_token: %s", exc)

    def _sender_token(self, conn: Any) -> str:
        unique = str(conn.get_unique_name())
        return unique.lstrip(":").replace(".", "_")

    def _portal_request(
        self,
        conn: Any,
        iface: str,
        method: str,
        signature: str,
        args: tuple[Any, ...],
        options: dict[str, Any],
        *,
        timeout_seconds: float = 30.0,
    ) -> tuple[int, dict[str, Any]]:
        """Invoke an XDG portal request method and await its Response signal."""

        from gi.repository import Gio, GLib

        handle_token = f"noca_{secrets.token_hex(8)}"
        opts = dict(options)
        opts["handle_token"] = GLib.Variant("s", handle_token)
        expected_path = (
            f"/org/freedesktop/portal/desktop/request/"
            f"{self._sender_token(conn)}/{handle_token}"
        )

        result_holder: dict[str, Any] = {}
        done = threading.Event()

        def _on_response(
            _connection,
            _sender,
            _obj_path,
            _iface_name,
            _signal_name,
            parameters,
        ) -> None:
            response_code, results = parameters.unpack()
            result_holder["code"] = int(response_code)
            result_holder["results"] = dict(results)
            done.set()

        sub_id = conn.signal_subscribe(
            _PORTAL_BUS_NAME,
            _PORTAL_REQUEST_IFACE,
            "Response",
            expected_path,
            None,
            Gio.DBusSignalFlags.NONE,
            _on_response,
        )
        try:
            call_args = args + (opts,)
            conn.call_sync(
                _PORTAL_BUS_NAME,
                _PORTAL_OBJECT_PATH,
                iface,
                method,
                GLib.Variant(signature, call_args),
                GLib.VariantType("(o)"),
                Gio.DBusCallFlags.NONE,
                10000,
                None,
            )
            context = GLib.MainContext.default()
            deadline = time.monotonic() + timeout_seconds
            while not done.is_set():
                if time.monotonic() >= deadline:
                    raise X11Unavailable(f"portal_{method.lower()}_timeout")
                while context.pending():
                    context.iteration(False)
                if not done.is_set():
                    done.wait(0.01)
            return int(result_holder["code"]), dict(result_holder["results"])
        finally:
            conn.signal_unsubscribe(sub_id)

    def open_session(
        self,
        *,
        timeout_seconds: float = 60.0,
    ) -> tuple[PortalStreamInfo, ...]:
        with self._lock:
            if self._open and self._streams:
                return self._streams

            import gi

            gi.require_version("Gio", "2.0")
            gi.require_version("GLib", "2.0")
            from gi.repository import Gio, GLib

            conn = Gio.bus_get_sync(Gio.BusType.SESSION, None)
            self._conn = conn
            session_token = f"noca_sess_{secrets.token_hex(8)}"

            code, res = self._portal_request(
                conn,
                _REMOTE_DESKTOP_IFACE,
                "CreateSession",
                "(a{sv})",
                (),
                {"session_handle_token": GLib.Variant("s", session_token)},
                timeout_seconds=min(timeout_seconds, 15.0),
            )
            if code != 0 or not res.get("session_handle"):
                raise X11Unavailable("portal_create_session_failed")
            session_handle = str(res["session_handle"])
            self._session_handle = session_handle

            restore_token = self._load_restore_token()
            select_dev_opts: dict[str, Any] = {
                "types": GLib.Variant("u", _DEVICE_KEYBOARD | _DEVICE_POINTER),
                "persist_mode": GLib.Variant("u", _PERSIST_UNTIL_REVOKED),
            }
            if restore_token:
                select_dev_opts["restore_token"] = GLib.Variant("s", restore_token)

            code, _ = self._portal_request(
                conn,
                _REMOTE_DESKTOP_IFACE,
                "SelectDevices",
                "(oa{sv})",
                (session_handle,),
                select_dev_opts,
                timeout_seconds=min(timeout_seconds, 15.0),
            )
            if code != 0:
                self.close()
                raise X11Unavailable("portal_select_devices_failed")

            select_src_opts: dict[str, Any] = {
                "types": GLib.Variant("u", _SOURCE_MONITOR),
                "multiple": GLib.Variant("b", True),
                "cursor_mode": GLib.Variant("u", _CURSOR_EMBEDDED),
            }
            code, _ = self._portal_request(
                conn,
                _SCREENCAST_IFACE,
                "SelectSources",
                "(oa{sv})",
                (session_handle,),
                select_src_opts,
                timeout_seconds=min(timeout_seconds, 15.0),
            )
            if code != 0:
                self.close()
                raise X11Unavailable("portal_select_sources_failed")

            code, start_res = self._portal_request(
                conn,
                _REMOTE_DESKTOP_IFACE,
                "Start",
                "(osa{sv})",
                (session_handle, ""),
                {},
                timeout_seconds=timeout_seconds,
            )
            if code != 0:
                self.close()
                raise X11Unavailable("portal_session_denied")

            new_token = start_res.get("restore_token")
            if isinstance(new_token, str) and new_token:
                self._save_restore_token(new_token)

            raw_streams = start_res.get("streams") or ()
            if not raw_streams:
                self.close()
                raise X11Unavailable("portal_streams_unavailable")

            parsed_streams: list[PortalStreamInfo] = []
            for idx, entry in enumerate(raw_streams):
                node_id = int(entry[0])
                props = dict(entry[1]) if len(entry) > 1 else {}
                pos = props.get("position") or (0, 0)
                size = props.get("size") or (0, 0)
                raw_x, raw_y = int(pos[0]), int(pos[1])
                width, height = int(size[0]), int(size[1])
                mapping_id = str(props.get("mapping_id") or "").strip()
                display_id = mapping_id or f"wayland-{node_id}"
                # Open an independent PipeWire remote socket FD per stream so
                # multiple pipewiresrc pipelines never contend on one socket.
                reply_variant, fd_list = conn.call_with_unix_fd_list_sync(
                    _PORTAL_BUS_NAME,
                    _PORTAL_OBJECT_PATH,
                    _SCREENCAST_IFACE,
                    "OpenPipeWireRemote",
                    GLib.Variant("(oa{sv})", (session_handle, {})),
                    GLib.VariantType("(h)"),
                    Gio.DBusCallFlags.NONE,
                    10000,
                    None,
                    None,
                )
                fd_index = int(reply_variant.unpack()[0])
                stream_fd = int(fd_list.steal_fds()[fd_index])
                try:
                    capturer = _PipeWireStreamCapturer(stream_fd, node_id)
                finally:
                    try:
                        os.close(stream_fd)
                    except OSError:
                        pass
                self._capturers[node_id] = capturer
                if width <= 0 or height <= 0:
                    probe_img = capturer.grab(timeout_seconds=3.0)
                    width, height = probe_img.size
                parsed_streams.append(
                    PortalStreamInfo(
                        node_id=node_id,
                        display_id=display_id,
                        raw_x=raw_x,
                        raw_y=raw_y,
                        width=width,
                        height=height,
                        primary=(idx == 0),
                        scale=1.0,
                    )
                )

            self._streams = tuple(parsed_streams)
            min_x = min(s.raw_x for s in self._streams)
            min_y = min(s.raw_y for s in self._streams)
            primary = self._streams[0]
            self._pointer_pos = (
                (primary.raw_x - min_x) + primary.width // 2,
                (primary.raw_y - min_y) + primary.height // 2,
            )
            self._open = True
            register_active_portal_bridge(self)
            return self._streams

    def streams(self) -> tuple[PortalStreamInfo, ...]:
        with self._lock:
            return self._streams

    def grab_frame(
        self,
        node_id: int,
        *,
        timeout_seconds: float = 2.0,
    ) -> Image.Image:
        with self._lock:
            capturer = self._capturers.get(node_id)
        if capturer is None:
            raise X11Unavailable("portal_stream_not_found")
        return capturer.grab(timeout_seconds=timeout_seconds)

    def pointer_position(self) -> tuple[int, int]:
        with self._lock:
            return self._pointer_pos

    def record_pointer_position(self, x: int, y: int) -> None:
        with self._lock:
            self._pointer_pos = (int(x), int(y))

    def map_root_to_stream(
        self,
        root_x: int,
        root_y: int,
    ) -> tuple[int, float, float] | None:
        with self._lock:
            if not self._streams:
                return None
            min_x = min(s.raw_x for s in self._streams)
            min_y = min(s.raw_y for s in self._streams)
            raw_x = root_x + min_x
            raw_y = root_y + min_y
            for stream in self._streams:
                if (
                    stream.raw_x <= raw_x < stream.raw_x + stream.width
                    and stream.raw_y <= raw_y < stream.raw_y + stream.height
                ):
                    return (
                        stream.node_id,
                        float(raw_x - stream.raw_x),
                        float(raw_y - stream.raw_y),
                    )
            return None

    def close(self) -> None:
        with self._lock:
            unregister_active_portal_bridge(self)
            self._open = False
            for capturer in self._capturers.values():
                capturer.close()
            self._capturers.clear()
            if self._pw_fd >= 0:
                try:
                    os.close(self._pw_fd)
                except OSError:
                    pass
                self._pw_fd = -1
            if self._conn is not None and self._session_handle is not None:
                try:
                    from gi.repository import Gio

                    self._conn.call_sync(
                        _PORTAL_BUS_NAME,
                        self._session_handle,
                        _PORTAL_SESSION_IFACE,
                        "Close",
                        None,
                        None,
                        Gio.DBusCallFlags.NONE,
                        2000,
                        None,
                    )
                except Exception:
                    pass
            self._session_handle = None
            self._streams = ()


class WaylandPortalVisualNative:
    """XDG Desktop Portal + PipeWire visual backend matching X11VisualNative's contract."""

    provider = WAYLAND_PORTAL_PROVIDER
    input_backend = WAYLAND_PORTAL_INPUT_BACKEND
    capture_backend = WAYLAND_PORTAL_CAPTURE_BACKEND
    supports_window_focus_tracking = False

    def __init__(
        self,
        *,
        env: Mapping[str, str] | None = None,
        clock: Callable[[], int] = time.monotonic_ns,
        portal_probe: Callable[[Mapping[str, str]], PortalProbeResult] | None = None,
        bridge: PortalBridgeProtocol | None = None,
        bridge_factory: Callable[[], PortalBridgeProtocol] | None = None,
        autostart: bool | None = None,
    ) -> None:
        self._env = dict(os.environ if env is None else env)
        self._clock = clock
        self._portal_probe = portal_probe or probe_wayland_portal_environment
        self._bridge_factory = bridge_factory or PortalSessionBridge
        self._bridge: PortalBridgeProtocol | None = bridge
        if autostart is None:
            autostart_env = self._env.get("NOCA_WAYLAND_PORTAL_AUTOSTART", "").strip().lower()
            self._autostart = autostart_env in {"1", "true", "yes"}
        else:
            self._autostart = autostart
        self._lock = threading.RLock()
        self._generation = 0
        self._snapshot: X11CapabilitySnapshot | None = None
        if self._bridge is not None and self._bridge.is_open:
            self._generation = 1
        elif self._autostart:
            try:
                self.start_session()
            except Exception as exc:
                reason = getattr(exc, "reason", None) or str(exc)
                logger.warning("Wayland portal autostart deferred: %s", reason)

    def start_session(self, *, timeout_seconds: float = 60.0) -> X11CapabilitySnapshot:
        """Explicitly authorize and open the RemoteDesktop + ScreenCast portal session."""

        with self._lock:
            probe = self._portal_probe(self._env)
            if not probe.ready:
                self._snapshot = self._unavailable_snapshot(
                    probe.reason or "portal_unavailable",
                    probe=probe,
                )
                return self._snapshot
            if self._bridge is None:
                self._bridge = self._bridge_factory()
            if not self._bridge.is_open:
                self._bridge.open_session(timeout_seconds=timeout_seconds)
                self._generation += 1
            self._snapshot = self._ready_snapshot(probe)
            return self._snapshot

    def _unavailable_snapshot(
        self,
        reason: str,
        *,
        probe: PortalProbeResult | None = None,
    ) -> X11CapabilitySnapshot:
        session = _session_type(self._env)
        details: dict[str, object] = {
            "session_type": session,
            "wayland_display_present": bool(
                self._env.get("WAYLAND_DISPLAY", "").strip()
            ),
            "portal_backend": "xdg_desktop_portal",
            "unavailable_reason": reason,
        }
        if probe is not None:
            details["pipewiresrc_available"] = probe.pipewiresrc_available
            if probe.remote_desktop_version is not None:
                details["remote_desktop_portal_version"] = probe.remote_desktop_version
            if probe.screencast_version is not None:
                details["screencast_portal_version"] = probe.screencast_version
        return X11CapabilitySnapshot(
            session_type=session,
            capture_ready=False,
            geometry_ready=False,
            roots_ready=False,
            preflight_ready=False,
            xtest_ready=False,
            reason=reason,
            platform_details=details,
        )

    def _ready_snapshot(self, probe: PortalProbeResult) -> X11CapabilitySnapshot:
        session = _session_type(self._env)
        streams = self._bridge.streams() if self._bridge is not None else ()
        details: dict[str, object] = {
            "session_type": session,
            "wayland_display_present": bool(
                self._env.get("WAYLAND_DISPLAY", "").strip()
            ),
            "portal_backend": "xdg_desktop_portal",
            "pipewiresrc_available": probe.pipewiresrc_available,
            "stream_count": len(streams),
        }
        if probe.remote_desktop_version is not None:
            details["remote_desktop_portal_version"] = probe.remote_desktop_version
        if probe.screencast_version is not None:
            details["screencast_portal_version"] = probe.screencast_version
        return X11CapabilitySnapshot(
            session_type=session,
            capture_ready=True,
            geometry_ready=True,
            roots_ready=True,
            preflight_ready=True,
            xtest_ready=True,
            reason=None,
            platform_details=details,
        )

    def capabilities(self) -> X11CapabilitySnapshot:
        with self._lock:
            if platform.system() != "Linux":
                return self._unavailable_snapshot("not_linux")
            probe = self._portal_probe(self._env)
            if not probe.ready:
                return self._unavailable_snapshot(
                    probe.reason or "portal_unavailable",
                    probe=probe,
                )
            if self._bridge is None or not self._bridge.is_open:
                return self._unavailable_snapshot(
                    "portal_session_not_started",
                    probe=probe,
                )
            if not self._bridge.streams():
                return self._unavailable_snapshot(
                    "portal_streams_unavailable",
                    probe=probe,
                )
            self._snapshot = self._ready_snapshot(probe)
            return self._snapshot

    def provider_generation(self) -> int:
        with self._lock:
            return self._generation

    @staticmethod
    def window_surface_id(surface_identity: str) -> int | None:
        prefix = "wayland:window:"
        if not surface_identity.startswith(prefix):
            return None
        value = surface_identity[len(prefix) :]
        if not value.isdigit():
            return None
        parsed = int(value)
        return parsed if parsed > 0 else None

    @staticmethod
    def display_id_from_surface(surface_identity: str) -> str | None:
        prefix = "wayland:display:"
        if not surface_identity.startswith(prefix):
            return None
        value = surface_identity[len(prefix) :]
        return value or None

    def close(self) -> None:
        with self._lock:
            if self._bridge is not None:
                self._bridge.close()
                self._bridge = None
            self._snapshot = None

    def _checkpoint(self, absolute_deadline_monotonic_ns: int) -> None:
        if self._clock() >= absolute_deadline_monotonic_ns:
            raise TimeoutError("Wayland portal visual deadline exceeded")

    def _require_ready_locked(
        self,
        *,
        expected_provider_generation: int | None = None,
    ) -> tuple[PortalBridgeProtocol, tuple[PortalStreamInfo, ...]]:
        if self._bridge is None or not self._bridge.is_open:
            raise X11Unavailable("portal_session_not_started")
        if (
            expected_provider_generation is not None
            and self._generation != expected_provider_generation
        ):
            raise X11Unavailable("provider_generation_changed")
        streams = self._bridge.streams()
        if not streams:
            raise X11Unavailable("portal_streams_unavailable")
        return self._bridge, streams

    @staticmethod
    def _build_geometry(streams: tuple[PortalStreamInfo, ...]) -> NativeScreenGeometry:
        primary = next((s for s in streams if s.primary), streams[0])
        min_x = min(s.raw_x for s in streams)
        min_y = min(s.raw_y for s in streams)
        max_x = max(s.raw_x + s.width for s in streams)
        max_y = max(s.raw_y + s.height for s in streams)
        transform = X11CoordinateTransform(
            root_origin_desktop_x=min_x - primary.raw_x,
            root_origin_desktop_y=min_y - primary.raw_y,
            root_width=max(1, max_x - min_x),
            root_height=max(1, max_y - min_y),
        )
        displays = tuple(
            NativeDisplay(
                display_id=s.display_id,
                bounds=NativeRect(
                    x=s.raw_x - primary.raw_x,
                    y=s.raw_y - primary.raw_y,
                    width=s.width,
                    height=s.height,
                ),
                scale=s.scale,
                primary=(s is primary),
            )
            for s in streams
        )
        virtual_bounds = NativeRect(
            x=min_x - primary.raw_x,
            y=min_y - primary.raw_y,
            width=max(1, max_x - min_x),
            height=max(1, max_y - min_y),
        )
        return NativeScreenGeometry(
            virtual_bounds=virtual_bounds,
            displays=displays,
            transform=transform,
        )

    def screen_geometry(
        self,
        absolute_deadline_monotonic_ns: int,
        *,
        expected_provider_generation: int | None = None,
    ) -> NativeScreenGeometry:
        with self._lock:
            self._checkpoint(absolute_deadline_monotonic_ns)
            _, streams = self._require_ready_locked(
                expected_provider_generation=expected_provider_generation
            )
            return self._build_geometry(streams)

    def coordinate_transform(
        self,
        absolute_deadline_monotonic_ns: int,
    ) -> X11CoordinateTransform:
        return self.screen_geometry(absolute_deadline_monotonic_ns).transform

    def cursor_position(
        self,
        absolute_deadline_monotonic_ns: int,
    ) -> tuple[int, int]:
        with self._lock:
            self._checkpoint(absolute_deadline_monotonic_ns)
            bridge, streams = self._require_ready_locked()
            geometry = self._build_geometry(streams)
            root_x, root_y = bridge.pointer_position()
            return geometry.transform.root_to_desktop(root_x, root_y)

    def capture(
        self,
        *,
        absolute_deadline_monotonic_ns: int,
        media_type: str,
        display_id: str | None = None,
        surface_id: int | None = None,
        expected_provider_generation: int | None = None,
        expected_pid: int | None = None,
        expected_process_generation: int | None = None,
    ) -> NativeCapture:
        del expected_pid, expected_process_generation
        with self._lock:
            self._checkpoint(absolute_deadline_monotonic_ns)
            if surface_id is not None:
                raise X11Unavailable("wayland_window_capture_not_supported")
            bridge, streams = self._require_ready_locked(
                expected_provider_generation=expected_provider_generation
            )
            geometry = self._build_geometry(streams)
            primary = next((s for s in streams if s.primary), streams[0])

            remaining_s = max(
                0.2,
                (absolute_deadline_monotonic_ns - self._clock()) / 1e9,
            )

            if display_id is not None:
                target_stream = next(
                    (s for s in streams if s.display_id == display_id),
                    None,
                )
                if target_stream is None:
                    raise X11Unavailable("display_not_found")
                img = bridge.grab_frame(
                    target_stream.node_id,
                    timeout_seconds=min(2.5, remaining_s),
                )
                bounds = NativeRect(
                    x=target_stream.raw_x - primary.raw_x,
                    y=target_stream.raw_y - primary.raw_y,
                    width=img.width,
                    height=img.height,
                )
                scale = target_stream.scale
                selected_display_id: str | None = target_stream.display_id
            elif len(streams) == 1:
                only = streams[0]
                img = bridge.grab_frame(
                    only.node_id,
                    timeout_seconds=min(2.5, remaining_s),
                )
                bounds = NativeRect(
                    x=0,
                    y=0,
                    width=img.width,
                    height=img.height,
                )
                scale = only.scale
                selected_display_id = only.display_id
            else:
                # Composite all authorized monitors onto one virtual desktop canvas.
                vb = geometry.virtual_bounds
                canvas = Image.new("RGBA", (vb.width, vb.height), (0, 0, 0, 255))
                for stream in streams:
                    self._checkpoint(absolute_deadline_monotonic_ns)
                    frame = bridge.grab_frame(
                        stream.node_id,
                        timeout_seconds=min(2.5, remaining_s),
                    )
                    offset_x = (stream.raw_x - primary.raw_x) - vb.x
                    offset_y = (stream.raw_y - primary.raw_y) - vb.y
                    canvas.paste(frame, (offset_x, offset_y))
                img = canvas
                bounds = vb
                scale = 1.0
                selected_display_id = None

            self._checkpoint(absolute_deadline_monotonic_ns)
            output = BytesIO()
            if media_type == "image/jpeg":
                img.convert("RGB").save(output, format="JPEG", quality=90)
            else:
                img.save(output, format="PNG")

            root_cx, root_cy = bridge.pointer_position()
            return NativeCapture(
                image_bytes=output.getvalue(),
                media_type=media_type,
                bounds=bounds,
                scale=scale,
                display_id=selected_display_id,
                cursor_position=geometry.transform.root_to_desktop(root_cx, root_cy),
                captured_at=_timestamp(),
                focused_window=None,
            )

    def enumerate_roots(
        self,
        *,
        absolute_deadline_monotonic_ns: int,
        include_transient: bool = True,
        pid: int | None = None,
    ) -> list[NativeRoot]:
        _, roots = self.enumerate_roots_with_generation(
            absolute_deadline_monotonic_ns=absolute_deadline_monotonic_ns,
            include_transient=include_transient,
            pid=pid,
        )
        return roots

    def enumerate_roots_with_generation(
        self,
        *,
        absolute_deadline_monotonic_ns: int,
        include_transient: bool = True,
        pid: int | None = None,
    ) -> tuple[int, list[NativeRoot]]:
        del include_transient
        with self._lock:
            self._checkpoint(absolute_deadline_monotonic_ns)
            _, streams = self._require_ready_locked()
            geometry = self._build_geometry(streams)
            roots: list[NativeRoot] = []
            if pid is None:
                roots.append(
                    NativeRoot(
                        provider_identity="wayland:desktop",
                        surface_identity="wayland:desktop",
                        surface_id=None,
                        kind=RootKind.DESKTOP,
                        title="Wayland Desktop",
                        app_name=None,
                        pid=None,
                        process_generation=None,
                        bounds=geometry.virtual_bounds,
                        active=False,
                        focused=False,
                        visible=True,
                        minimized=False,
                        transient=False,
                    )
                )
                for disp in geometry.displays:
                    roots.append(
                        NativeRoot(
                            provider_identity=f"wayland:display:{disp.display_id}",
                            surface_identity=f"wayland:display:{disp.display_id}",
                            surface_id=None,
                            kind=RootKind.DISPLAY,
                            title=disp.display_id,
                            app_name=None,
                            pid=None,
                            process_generation=None,
                            bounds=disp.bounds,
                            active=disp.primary,
                            focused=False,
                            visible=True,
                            minimized=False,
                            transient=False,
                        )
                    )
            return self._generation, roots

    def preflight_window(
        self,
        *,
        absolute_deadline_monotonic_ns: int,
        surface_id: int,
        points: tuple[tuple[int, int], ...],
        expected_provider_generation: int | None = None,
        expected_pid: int | None = None,
        expected_process_generation: int | None = None,
    ) -> NativeWindowPreflight:
        del surface_id, expected_pid, expected_process_generation
        with self._lock:
            self._checkpoint(absolute_deadline_monotonic_ns)
            self._require_ready_locked(
                expected_provider_generation=expected_provider_generation
            )
            # Wayland isolates global window stacking; window-scoped visual
            # preflight fails closed (use AT-SPI2 semantic lane or desktop/display roots).
            return NativeWindowPreflight(
                root=None,
                active_surface_id=None,
                focus_surface_id=None,
                points=tuple(
                    NativePointHit(
                        x=x,
                        y=y,
                        hit_surface_id=None,
                        occluded=False,
                        occluder_class=None,
                    )
                    for x, y in points
                ),
            )


def create_linux_visual_native(
    *,
    env: Mapping[str, str] | None = None,
    clock: Callable[[], int] = time.monotonic_ns,
):
    """Select the appropriate Linux visual native backend for the current session.

    - On Wayland sessions when ``NOCA_LINUX_VISUAL_BACKEND`` is ``auto`` (default)
      or ``wayland-portal`` and XDG Desktop Portals + PipeWire probe cleanly,
      returns ``WaylandPortalVisualNative``.
    - Otherwise returns ``X11VisualNative`` unchanged (preserving X11 fail-closed
      behavior when Wayland portals are unavailable or ``x11`` is forced).
    """

    from computer_controller.platforms.linux.x11 import X11VisualNative

    effective_env = os.environ if env is None else env
    preference = (
        effective_env.get("NOCA_LINUX_VISUAL_BACKEND", "auto").strip().lower()
    )
    session = _session_type(effective_env)

    if preference == "x11":
        return X11VisualNative(env=effective_env, clock=clock)

    if preference == "wayland-portal":
        return WaylandPortalVisualNative(env=effective_env, clock=clock)

    if session == "wayland":
        probe = probe_wayland_portal_environment(effective_env)
        if probe.ready:
            return WaylandPortalVisualNative(env=effective_env, clock=clock)

    return X11VisualNative(env=effective_env, clock=clock)


__all__ = [
    "PortalBridgeProtocol",
    "PortalProbeResult",
    "PortalSessionBridge",
    "PortalStreamInfo",
    "WAYLAND_PORTAL_CAPTURE_BACKEND",
    "WAYLAND_PORTAL_INPUT_BACKEND",
    "WAYLAND_PORTAL_PROVIDER",
    "WaylandPortalVisualNative",
    "create_linux_visual_native",
    "get_active_portal_bridge",
    "probe_wayland_portal_environment",
    "register_active_portal_bridge",
    "unregister_active_portal_bridge",
]
