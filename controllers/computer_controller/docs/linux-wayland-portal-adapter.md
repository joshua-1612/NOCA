# Linux Wayland XDG Desktop Portal adapter

## Overview

The `linux-wayland-portal` provider enables NOCA's `computer_controller` on
native Wayland desktops (KDE Plasma, GNOME, and other compositors implementing
the Freedesktop XDG Desktop Portal specification) without requiring X11 or
root-privileged input daemons.

- **Visual capture:** `org.freedesktop.portal.ScreenCast` + PipeWire via
  GStreamer (`pipewiresrc ! videoconvert ! video/x-raw,format=RGBA ! appsink`).
- **Physical input:** `org.freedesktop.portal.RemoteDesktop` (v2) confined
  strictly to `computer_controller.services.input_controller`
  (`_LinuxWaylandPortalBackend`, backend name `wayland_portal`).
- **Semantic tree:** Reuses NOCA's existing session-agnostic `linux_atspi`
  AT-SPI2 provider over D-Bus (`WAYLAND_DISPLAY` + `DBUS_SESSION_BUS_ADDRESS`).

## Session selection and fail-closed readiness

`create_linux_visual_native()` selects the backend using
`NOCA_LINUX_VISUAL_BACKEND`:

- `auto` (default): selects `WaylandPortalVisualNative` on Wayland sessions
  when `org.freedesktop.portal.RemoteDesktop`, `org.freedesktop.portal.ScreenCast`,
  and GStreamer `pipewiresrc` probe cleanly; otherwise falls back to
  `X11VisualNative` unchanged.
- `wayland-portal`: forces `WaylandPortalVisualNative` (fails closed with a
  bounded `unavailable_reason` if prerequisites are missing).
- `x11`: forces `X11VisualNative` unchanged.

Set `NOCA_WAYLAND_PORTAL_AUTOSTART=1` to request the portal session on service
startup. Permission restore tokens are persisted with `0600` permissions at
`${XDG_DATA_HOME:-~/.local/share}/noca-wayland/restore_token` so subsequent
starts reuse the approved session without re-prompting where supported by the
compositor.

## Known limitations

- **HiDPI fractional scaling:** Portal stream geometry currently reports
  `scale=1.0` in logical display coordinates; fractional-scaled outputs may
  need compositor-level scale normalization in a follow-up pass.

## Verification

```bash
cd controllers
.venv/bin/python -m unittest \
  computer_controller.tests.test_linux_wayland_portal \
  computer_controller.tests.test_linux_visual_adapter \
  computer_controller.tests.test_linux_atspi_semantic_provider \
  computer_controller.tests.test_physical_input_authority \
  computer_controller.tests.test_service_isolation -v
```
