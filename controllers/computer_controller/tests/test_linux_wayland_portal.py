# SPDX-FileCopyrightText: Copyright (c) 2026 Joshua Atwater
# SPDX-License-Identifier: Apache-2.0

"""Deterministic unit tests for the Linux Wayland XDG Desktop Portal backend."""

from __future__ import annotations

import threading
import time
import unittest
from io import BytesIO
from unittest import mock

from PIL import Image

from computer_controller.contracts.adapters import (
    AdapterCaptureRequest,
    AdapterCursorRequest,
    AdapterEnumerateRootsRequest,
    AdapterFocusPreflightTarget,
    AdapterGeometryRequest,
    AdapterKeyboardRequest,
    AdapterMethod,
    AdapterPlatform,
    AdapterPointerRequest,
    AdapterVisualPreflightRequest,
    KeyboardOperation,
    PointerOperation,
    VisualPreflightCheck,
)
from computer_controller.contracts.execution import (
    PreconditionCheck,
    PreconditionKind,
    PreconditionPhase,
    PreconditionStatus,
)
from computer_controller.contracts.scalars import (
    IntPoint,
    Lane,
    MouseButton,
    RootKind,
)
from computer_controller.contracts.scheduler import PhysicalInputAcquire
from computer_controller.contracts.testing.builders import (
    build_adapter_context,
    build_root_record,
)
from computer_controller.core.physical_input import (
    PhysicalInputAuthority,
    resolve_desktop_resource_key,
)
from computer_controller.platforms.linux.visual import LinuxVisualAdapter
from computer_controller.platforms.linux.wayland_portal import (
    WAYLAND_PORTAL_INPUT_BACKEND,
    WAYLAND_PORTAL_PROVIDER,
    PortalProbeResult,
    PortalStreamInfo,
    WaylandPortalVisualNative,
    create_linux_visual_native,
    register_active_portal_bridge,
    unregister_active_portal_bridge,
)
from computer_controller.platforms.linux.x11 import X11Unavailable, X11VisualNative
from computer_controller.services import input_controller


class _FakePortalConn:
    """Captures emitted RemoteDesktop portal calls deterministically."""

    def __init__(self) -> None:
        self.events: list[tuple[str, str, tuple]] = []

    def portal_emit(self, method: str, session_handle: str, *args) -> None:
        self.events.append((method, session_handle, args))


class _FakePortalBridge:
    """In-memory PortalBridgeProtocol for offline deterministic testing."""

    def __init__(
        self,
        streams: tuple[PortalStreamInfo, ...] | None = None,
        *,
        opened: bool = True,
    ) -> None:
        self._streams = streams or (
            PortalStreamInfo(
                node_id=42,
                display_id="wayland-42",
                raw_x=0,
                raw_y=0,
                width=1920,
                height=1080,
                primary=True,
            ),
        )
        self._open = opened
        self._session_handle = "/org/freedesktop/portal/desktop/session/1/noca_test"
        self._conn = _FakePortalConn()
        self._pointer = (960, 540)
        self._frames: dict[int, Image.Image] = {
            s.node_id: Image.new("RGBA", (s.width, s.height), color=(12, 34, 56, 255))
            for s in self._streams
        }

    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def session_handle(self) -> str | None:
        return self._session_handle if self._open else None

    @property
    def dbus_connection(self):
        return self._conn if self._open else None

    def open_session(self, *, timeout_seconds: float = 60.0) -> tuple[PortalStreamInfo, ...]:
        del timeout_seconds
        self._open = True
        return self._streams

    def streams(self) -> tuple[PortalStreamInfo, ...]:
        return self._streams if self._open else ()

    def grab_frame(self, node_id: int, *, timeout_seconds: float = 2.0) -> Image.Image:
        del timeout_seconds
        if node_id not in self._frames:
            raise X11Unavailable("portal_stream_not_found")
        return self._frames[node_id].copy()

    def pointer_position(self) -> tuple[int, int]:
        return self._pointer

    def record_pointer_position(self, x: int, y: int) -> None:
        self._pointer = (int(x), int(y))

    def map_root_to_stream(self, root_x: int, root_y: int) -> tuple[int, float, float] | None:
        if not self._streams:
            return None
        min_x = min(s.raw_x for s in self._streams)
        min_y = min(s.raw_y for s in self._streams)
        raw_x = root_x + min_x
        raw_y = root_y + min_y
        for s in self._streams:
            if s.raw_x <= raw_x < s.raw_x + s.width and s.raw_y <= raw_y < s.raw_y + s.height:
                return (s.node_id, float(raw_x - s.raw_x), float(raw_y - s.raw_y))
        return None

    def close(self) -> None:
        self._open = False


def _ready_probe(_env) -> PortalProbeResult:
    return PortalProbeResult(
        ready=True,
        reason=None,
        remote_desktop_version=2,
        screencast_version=6,
        available_device_types=7,
        available_source_types=7,
        pipewiresrc_available=True,
    )


class DesktopKeyWaylandTests(unittest.TestCase):
    def test_wayland_desktop_resource_key_prefers_wayland_session(self) -> None:
        self.assertEqual(
            resolve_desktop_resource_key(
                platform_name="Linux",
                env={
                    "XDG_SESSION_TYPE": "wayland",
                    "WAYLAND_DISPLAY": "wayland-1",
                    "DISPLAY": ":0",
                },
            ),
            "desktop:wayland%3Awayland-1",
        )
        self.assertEqual(
            resolve_desktop_resource_key(
                platform_name="Linux",
                env={"WAYLAND_DISPLAY": "wayland-0"},
            ),
            "desktop:wayland%3Awayland-0",
        )
        self.assertIsNone(
            resolve_desktop_resource_key(
                platform_name="Linux",
                env={"XDG_SESSION_TYPE": "wayland", "DISPLAY": ":0"},
            )
        )


class WaylandPortalVisualNativeTests(unittest.TestCase):
    def test_fails_closed_when_session_not_started(self) -> None:
        bridge = _FakePortalBridge(opened=False)
        native = WaylandPortalVisualNative(
            env={"XDG_SESSION_TYPE": "wayland", "WAYLAND_DISPLAY": "wayland-1"},
            portal_probe=_ready_probe,
            bridge=bridge,
            autostart=False,
        )
        caps = native.capabilities()
        self.assertFalse(caps.capture_ready)
        self.assertFalse(caps.xtest_ready)
        self.assertEqual(caps.reason, "portal_session_not_started")
        self.assertEqual(
            caps.platform_details["unavailable_reason"],
            "portal_session_not_started",
        )

    def test_fails_closed_when_portal_probe_fails(self) -> None:
        native = WaylandPortalVisualNative(
            env={"XDG_SESSION_TYPE": "wayland", "WAYLAND_DISPLAY": "wayland-1"},
            portal_probe=lambda _env: PortalProbeResult(
                ready=False,
                reason="pipewiresrc_unavailable",
                pipewiresrc_available=False,
            ),
            autostart=False,
        )
        caps = native.capabilities()
        self.assertFalse(caps.capture_ready)
        self.assertEqual(caps.reason, "pipewiresrc_unavailable")

    def test_start_session_advances_generation_and_captures_png_and_jpeg(self) -> None:
        bridge = _FakePortalBridge(opened=False)
        native = WaylandPortalVisualNative(
            env={"XDG_SESSION_TYPE": "wayland", "WAYLAND_DISPLAY": "wayland-1"},
            portal_probe=_ready_probe,
            bridge=bridge,
            autostart=False,
        )
        self.assertEqual(native.provider_generation(), 0)
        snap = native.start_session()
        self.assertTrue(snap.capture_ready)
        self.assertTrue(snap.xtest_ready)
        self.assertEqual(native.provider_generation(), 1)

        deadline = time.monotonic_ns() + 5_000_000_000
        cap_png = native.capture(
            absolute_deadline_monotonic_ns=deadline,
            media_type="image/png",
        )
        img = Image.open(BytesIO(cap_png.image_bytes))
        self.assertEqual(img.size, (1920, 1080))
        self.assertEqual(cap_png.display_id, "wayland-42")

        cap_jpg = native.capture(
            absolute_deadline_monotonic_ns=deadline,
            media_type="image/jpeg",
        )
        self.assertEqual(cap_jpg.media_type, "image/jpeg")
        self.assertEqual(Image.open(BytesIO(cap_jpg.image_bytes)).size, (1920, 1080))

    def test_multimonitor_negative_origin_normalization_and_composition(self) -> None:
        streams = (
            PortalStreamInfo(
                node_id=10,
                display_id="wayland-10",
                raw_x=0,
                raw_y=0,
                width=1920,
                height=1080,
                primary=True,
            ),
            PortalStreamInfo(
                node_id=11,
                display_id="wayland-11",
                raw_x=-1280,
                raw_y=0,
                width=1280,
                height=720,
                primary=False,
            ),
        )
        bridge = _FakePortalBridge(streams=streams, opened=True)
        native = WaylandPortalVisualNative(
            env={"XDG_SESSION_TYPE": "wayland", "WAYLAND_DISPLAY": "wayland-1"},
            portal_probe=_ready_probe,
            bridge=bridge,
            autostart=False,
        )
        deadline = time.monotonic_ns() + 5_000_000_000
        geom = native.screen_geometry(deadline)
        self.assertEqual(geom.virtual_bounds.x, -1280)
        self.assertEqual(geom.virtual_bounds.width, 3200)
        self.assertEqual(geom.virtual_bounds.height, 1080)
        self.assertEqual(geom.transform.desktop_to_root(-1280, 0), (0, 0))
        self.assertEqual(geom.transform.desktop_to_root(0, 0), (1280, 0))

        # Full desktop capture composites both monitors into a 3200x1080 image.
        cap = native.capture(
            absolute_deadline_monotonic_ns=deadline,
            media_type="image/png",
        )
        self.assertEqual(Image.open(BytesIO(cap.image_bytes)).size, (3200, 1080))
        self.assertEqual(cap.bounds.x, -1280)

        # Left monitor display-only capture
        cap_left = native.capture(
            absolute_deadline_monotonic_ns=deadline,
            media_type="image/png",
            display_id="wayland-11",
        )
        self.assertEqual(Image.open(BytesIO(cap_left.image_bytes)).size, (1280, 720))
        self.assertEqual(cap_left.bounds.x, -1280)

    def test_stale_provider_generation_rejected(self) -> None:
        bridge = _FakePortalBridge(opened=True)
        native = WaylandPortalVisualNative(
            env={"XDG_SESSION_TYPE": "wayland", "WAYLAND_DISPLAY": "wayland-1"},
            portal_probe=_ready_probe,
            bridge=bridge,
            autostart=False,
        )
        deadline = time.monotonic_ns() + 5_000_000_000
        with self.assertRaises(X11Unavailable) as ctx:
            native.capture(
                absolute_deadline_monotonic_ns=deadline,
                media_type="image/png",
                expected_provider_generation=999,
            )
        self.assertEqual(ctx.exception.reason, "provider_generation_changed")

    def test_adapter_integration_and_root_enumeration(self) -> None:
        bridge = _FakePortalBridge(opened=True)
        native = WaylandPortalVisualNative(
            env={"XDG_SESSION_TYPE": "wayland", "WAYLAND_DISPLAY": "wayland-1"},
            portal_probe=_ready_probe,
            bridge=bridge,
            autostart=False,
        )
        adapter = LinuxVisualAdapter(native=native, scheduler=object())
        caps = adapter.capabilities()
        self.assertEqual(caps.pointer_backend, WAYLAND_PORTAL_INPUT_BACKEND)
        self.assertEqual(caps.keyboard_backend, WAYLAND_PORTAL_INPUT_BACKEND)
        self.assertIn(AdapterMethod.CAPTURE_VISUAL, caps.methods)
        self.assertIn(AdapterMethod.DISPATCH_VISUAL_POINTER, caps.methods)

        ctx = build_adapter_context().model_copy(
            update={
                "platform": AdapterPlatform.LINUX,
                "provider": WAYLAND_PORTAL_PROVIDER,
                "absolute_deadline_monotonic_ns": time.monotonic_ns() + 5_000_000_000,
            }
        )
        roots_res = adapter.enumerate_roots(
            AdapterEnumerateRootsRequest(context=ctx, include_transient=True)
        )
        kinds = [r.kind for r in roots_res.roots]
        self.assertEqual(kinds, [RootKind.DESKTOP, RootKind.DISPLAY])
        self.assertEqual(roots_res.roots[0].provider, WAYLAND_PORTAL_PROVIDER)

        geom_res = adapter.get_screen_geometry(AdapterGeometryRequest(context=ctx))
        self.assertEqual(geom_res.screen.virtual_screen_bounds_desktop_px.width, 1920)

        cur_res = adapter.get_system_cursor_position(AdapterCursorRequest(context=ctx))
        self.assertEqual((cur_res.position_desktop_px.x, cur_res.position_desktop_px.y), (960, 540))

        desktop_root = build_root_record().model_copy(
            update={
                "provider_generation": roots_res.provider_generation,
                "native_surface_identity": roots_res.roots[0].native_surface_identity,
                "descriptor": build_root_record().descriptor.model_copy(
                    update={
                        "kind": RootKind.DESKTOP,
                        "provider": WAYLAND_PORTAL_PROVIDER,
                    }
                ),
            }
        )
        preflight_ctx = ctx.model_copy(
            update={
                "physical_input_token_id": "tok_test_wayland",
                "lease_id": "lease_test_wayland",
            }
        )
        focus_res = adapter.preflight_visual(
            AdapterVisualPreflightRequest(
                context=preflight_ctx,
                target=AdapterFocusPreflightTarget(
                    kind="focus",
                    root=desktop_root,
                    checks=[VisualPreflightCheck.FOCUS_OWNER],
                ),
            )
        )
        self.assertTrue(focus_res.facts.root_exists)
        self.assertEqual(focus_res.facts.focus_root_id, desktop_root.descriptor.root_id)
        self.assertEqual(focus_res.facts.active_root_id, desktop_root.descriptor.root_id)

    def test_factory_selection_logic(self) -> None:
        with mock.patch(
            "computer_controller.platforms.linux.wayland_portal.probe_wayland_portal_environment",
            return_value=_ready_probe({}),
        ):
            chosen = create_linux_visual_native(
                env={"XDG_SESSION_TYPE": "wayland", "WAYLAND_DISPLAY": "wayland-1"}
            )
            self.assertIsInstance(chosen, WaylandPortalVisualNative)

            forced_x11 = create_linux_visual_native(
                env={
                    "XDG_SESSION_TYPE": "wayland",
                    "WAYLAND_DISPLAY": "wayland-1",
                    "NOCA_LINUX_VISUAL_BACKEND": "x11",
                }
            )
            self.assertIsInstance(forced_x11, X11VisualNative)

        with mock.patch(
            "computer_controller.platforms.linux.wayland_portal.probe_wayland_portal_environment",
            return_value=PortalProbeResult(ready=False, reason="portal_unavailable"),
        ):
            fallback = create_linux_visual_native(
                env={"XDG_SESSION_TYPE": "wayland", "WAYLAND_DISPLAY": "wayland-1"}
            )
            self.assertIsInstance(fallback, X11VisualNative)


class WaylandPortalInputBackendTests(unittest.TestCase):
    def setUp(self) -> None:
        streams = (
            PortalStreamInfo(
                node_id=10,
                display_id="wayland-10",
                raw_x=0,
                raw_y=0,
                width=1920,
                height=1080,
                primary=True,
            ),
            PortalStreamInfo(
                node_id=11,
                display_id="wayland-11",
                raw_x=-1280,
                raw_y=0,
                width=1280,
                height=720,
                primary=False,
            ),
        )
        self.bridge = _FakePortalBridge(streams=streams, opened=True)
        register_active_portal_bridge(self.bridge)
        input_controller._BACKEND_CACHE.pop("wayland_portal", None)
        self.authority = PhysicalInputAuthority()

    def tearDown(self) -> None:
        input_controller._BACKEND_CACHE.pop("wayland_portal", None)
        unregister_active_portal_bridge(self.bridge)

    def _acquire(self):
        return self.authority.acquire(
            PhysicalInputAcquire(
                contract_version=1,
                owner_id="test_wayland_owner",
                lease_id="lease_test_wayland",
                desktop_resource_key="desktop:wayland%3Awayland-1",
                absolute_deadline_monotonic_ns=time.monotonic_ns() + 5_000_000_000,
            )
        )

    def test_pointer_move_click_and_scroll_across_monitors(self) -> None:
        session = self._acquire()
        try:
            # Root (100, 200) -> raw (-1180, 200) -> stream 11 local (100.0, 200.0)
            trace = input_controller.InputExecutionTrace()
            input_controller.execute_click(
                session,
                x=100,
                y=200,
                button=MouseButton.LEFT,
                count=1,
                trace=trace,
                required_backend="wayland_portal",
            )
            self.assertEqual(trace.backend_name, "wayland_portal")
            self.assertEqual(trace.final_cursor_position, (100, 200))
            events = self.bridge.dbus_connection.events
            self.assertEqual(events[0][0], "NotifyPointerMotionAbsolute")
            self.assertEqual(events[0][2], (11, 100.0, 200.0))
            self.assertEqual(events[1][0], "NotifyPointerButton")
            self.assertEqual(events[1][2], (0x110, 1))
            self.assertEqual(events[2][0], "NotifyPointerButton")
            self.assertEqual(events[2][2], (0x110, 0))

            # Vertical positive (+3) = scroll up -> portal negative steps (-3)
            self.bridge.dbus_connection.events.clear()
            input_controller.execute_scroll(
                session,
                x=1400,
                y=300,
                delta_x=2,
                delta_y=3,
                required_backend="wayland_portal",
            )
            scroll_events = [
                (m, a)
                for m, _, a in self.bridge.dbus_connection.events
                if m == "NotifyPointerAxisDiscrete"
            ]
            self.assertIn((0, -3), [a for _, a in scroll_events])
            self.assertIn((1, 2), [a for _, a in scroll_events])
        finally:
            session.release(time.monotonic_ns() + 2_000_000_000)

    def test_hotkey_and_unicode_text_typing(self) -> None:
        session = self._acquire()
        try:
            input_controller.execute_hotkey(
                session,
                keys=["ctrl", "c"],
                required_backend="wayland_portal",
            )
            events = [(m, a) for m, _, a in self.bridge.dbus_connection.events]
            self.assertEqual(
                events,
                [
                    ("NotifyKeyboardKeycode", (29, 1)),
                    ("NotifyKeyboardKeycode", (46, 1)),
                    ("NotifyKeyboardKeycode", (46, 0)),
                    ("NotifyKeyboardKeycode", (29, 0)),
                ],
            )

            self.bridge.dbus_connection.events.clear()
            input_controller.execute_type_text(
                session,
                text="Hi! café\n",
                required_backend="wayland_portal",
            )
            methods = [m for m, _, _ in self.bridge.dbus_connection.events]
            self.assertIn("NotifyKeyboardKeycode", methods)
            self.assertIn("NotifyKeyboardKeysym", methods)
            # Check 'é' (0x00E9) was sent as keysym 0xE9 press + release.
            keysyms = [
                a for m, _, a in self.bridge.dbus_connection.events if m == "NotifyKeyboardKeysym"
            ]
            self.assertIn((ord("!"), 1), keysyms)
            self.assertIn((0x00E9, 1), keysyms)
            self.assertIn((0x00E9, 0), keysyms)
        finally:
            session.release(time.monotonic_ns() + 2_000_000_000)

    def test_rejects_surrogate_emoji_before_emitting(self) -> None:
        session = self._acquire()
        try:
            with self.assertRaises(RuntimeError):
                input_controller.execute_type_text(
                    session,
                    text="ok 🚀",
                    required_backend="wayland_portal",
                )
            self.assertEqual(self.bridge.dbus_connection.events, [])
        finally:
            session.release(time.monotonic_ns() + 2_000_000_000)


if __name__ == "__main__":
    unittest.main()
