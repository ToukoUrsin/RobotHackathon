"""Monkey-patch for bleak on BlueZ 5.85+.

BlueZ 5.85 returns 'InProgress' when bleak tries to start BLE discovery.
This patch replaces bleak's broken scanner with a working dbus-fast one
that feeds discovered devices into bleak's detection callback.

Import this module and call apply() before using bleak or touch_sdk.
"""

import asyncio
import logging

logger = logging.getLogger(__name__)

_patched = False


def apply():
    global _patched
    if _patched:
        return
    _patched = True

    try:
        from bleak.backends.bluezdbus import scanner as _scanner_mod
        from dbus_fast import Message, BusType, Variant, MessageType
        from dbus_fast.aio import MessageBus
    except ImportError:
        return

    _original_start = _scanner_mod.BleakScannerBlueZDBus.start

    async def _patched_start(self):
        try:
            await _original_start(self)
            return
        except Exception as e:
            if "InProgress" not in str(e):
                raise
            logger.info("[bleak_fix] InProgress error, starting own discovery")

        # Start discovery on a fresh D-Bus connection
        bus = await MessageBus(bus_type=BusType.SYSTEM).connect()

        try:
            msg = Message(
                destination="org.bluez",
                path="/org/bluez/hci0",
                interface="org.bluez.Adapter1",
                member="SetDiscoveryFilter",
                signature="a{sv}",
                body=[{"Transport": Variant("s", "le")}],
            )
            await bus.call(msg)
        except Exception:
            pass

        msg = Message(
            destination="org.bluez",
            path="/org/bluez/hci0",
            interface="org.bluez.Adapter1",
            member="StartDiscovery",
        )
        reply = await bus.call(msg)
        if reply.message_type == MessageType.ERROR:
            if "InProgress" in str(reply.body) or "already in progress" in str(reply.body).lower():
                logger.info("[bleak_fix] Discovery already running, will poll")
            else:
                bus.disconnect()
                raise Exception(f"StartDiscovery failed: {reply.body}")
        else:
            logger.info("[bleak_fix] Discovery started on fresh D-Bus connection")

        self._fix_bus = bus
        self._fix_running = True

        # Poll for new devices and feed them into bleak's callback
        async def _poll_devices():
            seen = set()
            while self._fix_running:
                try:
                    msg = Message(
                        destination="org.bluez",
                        path="/",
                        interface="org.freedesktop.DBus.ObjectManager",
                        member="GetManagedObjects",
                    )
                    reply = await bus.call(msg)

                    for path, ifaces in reply.body[0].items():
                        if "org.bluez.Device1" not in ifaces:
                            continue
                        props = ifaces["org.bluez.Device1"]
                        addr = props.get("Address", Variant("s", "")).value
                        if not addr or addr in seen:
                            continue
                        seen.add(addr)

                        name = props.get("Name", Variant("s", "")).value
                        rssi = props.get("RSSI", Variant("n", -127)).value
                        uuids = props.get("UUIDs", Variant("as", [])).value

                        # Build a fake advertisement_data and device for bleak
                        from bleak.backends.bluezdbus.advertisement_monitor import (
                            OrPattern,
                        )
                        from bleak.backends.device import BLEDevice
                        from bleak.backends.scanner import AdvertisementData

                        device = BLEDevice(
                            address=addr,
                            name=name or None,
                            details={"path": path},
                            rssi=rssi,
                        )
                        adv = AdvertisementData(
                            local_name=name or None,
                            manufacturer_data={},
                            service_data={},
                            service_uuids=uuids,
                            rssi=rssi,
                            tx_power=None,
                            platform_data=(props, {}),
                        )

                        # Feed into bleak's callback system
                        cbs = getattr(self, '_ad_callbacks', None) \
                            or getattr(self, '_callback', None)
                        if cbs and callable(cbs):
                            cbs(device, adv)
                        elif cbs and hasattr(cbs, 'values'):
                            for cb in cbs.values():
                                cb(device, adv)

                except Exception as exc:
                    if self._fix_running:
                        logger.debug(f"[bleak_fix] poll error: {exc}")
                await asyncio.sleep(1.0)

        self._fix_poll_task = asyncio.ensure_future(_poll_devices())

        async def _stop():
            self._fix_running = False
            if hasattr(self, "_fix_poll_task"):
                self._fix_poll_task.cancel()
                try:
                    await self._fix_poll_task
                except (asyncio.CancelledError, Exception):
                    pass
            try:
                msg = Message(
                    destination="org.bluez",
                    path="/org/bluez/hci0",
                    interface="org.bluez.Adapter1",
                    member="StopDiscovery",
                )
                await bus.call(msg)
            except Exception:
                pass
            bus.disconnect()

        self._stop = _stop

    _scanner_mod.BleakScannerBlueZDBus.start = _patched_start

    _original_stop = _scanner_mod.BleakScannerBlueZDBus.stop

    async def _patched_stop(self):
        if hasattr(self, "_fix_bus"):
            stop_fn = getattr(self, "_stop", None)
            if stop_fn and asyncio.iscoroutinefunction(stop_fn):
                await stop_fn()
            return
        await _original_stop(self)

    _scanner_mod.BleakScannerBlueZDBus.stop = _patched_stop

    logger.info("[bleak_fix] Patched BleakScannerBlueZDBus")
