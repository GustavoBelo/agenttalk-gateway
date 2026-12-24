#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "aiortc>=1.9.0",
#   "av>=12.0.0",
#   "numpy>=1.26.0",
# ]
# ///
"""Isolated WebRTC media + oai-events datachannel bridge for agenttalk-gateway.

Terminates the OpenAI WebRTC leg negotiated by `codex app-server` on the gateway host
so voice clients continue speaking pure PCM16LE over WebSocket.

Wire protocol (JSONL over stdin/stdout):
  stdout -> gateway:
    {"type": "offer", "sdp": "..."}
    {"type": "ready"}
    {"type": "audio_out", "data": "<base64 PCM16LE 24kHz mono>"}
    {"type": "oai_event", "event": {...}}
    {"type": "error", "message": "..."}
    {"type": "closed", "reason": "..."}
  stdin <- gateway:
    {"type": "answer", "sdp": "..."}
    {"type": "audio_in", "data": "<base64 PCM16LE 16kHz mono>"}
    {"type": "oai_send", "event": {...}}
    {"type": "close"}
"""

from __future__ import annotations

import asyncio
import base64
import collections
import fractions
import itertools
import json
import sys
import time
from typing import Deque

import av
import numpy as np
from aiortc import (
    MediaStreamTrack,
    RTCConfiguration,
    RTCPeerConnection,
    RTCSessionDescription,
)

WEBRTC_RATE = 48000
WEBRTC_FRAME_SAMPLES = 960  # 20ms at 48 kHz
INPUT_PCM_RATE = 16000
OUTPUT_PCM_RATE = 24000


def emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


class MicBacklog:
    """Microphone audio waiting to be sent, as 20 ms frames.

    Codex takes several seconds to connect and the user may already be talking, so all of that
    speech is kept. The track plays in real time, though: left alone, the wait would delay every
    later reply by the same amount. The backlog is worked off by shortening pauses instead.
    """

    MAX_FRAMES = 1500  # 30 s
    TARGET_FRAMES = 10  # 200 ms: normal jitter, nothing to catch up on
    PAUSE_FRAMES = 10  # keep 200 ms of each pause so words and turns stay apart
    ONSET_FRAMES = 5  # and the 100 ms before speech, where soft consonants are
    # A pause is told by the background noise, not by the loudest sound: measured against a bump
    # on the microphone or a louder person, soft speech would pass for silence and be dropped.
    NOISE_PERCENTILE = 10
    NOISE_MARGIN = 2.0
    MIN_CONTRAST = 4.0  # below this the sound is steady: all noise or all speech, so keep it
    QUIET_FLOOR = 30.0  # for microphones that send digital silence
    # With changing noise there may be no pauses to shorten. Being seconds late for the whole
    # call is worse than losing the oldest audio, so after 10 s only the last 2 s are kept.
    LATE_FRAMES = 100
    LATE_LIMIT = 500

    def __init__(self) -> None:
        self._frames: Deque[tuple[np.ndarray, float]] = collections.deque(maxlen=self.MAX_FRAMES)
        self._levels: Deque[float] = collections.deque(maxlen=self.MAX_FRAMES)
        self._partial = np.zeros(0, dtype=np.int16)
        self._pause = 0
        self._late = 0

    def push(self, samples: np.ndarray) -> None:
        data = np.concatenate((self._partial, samples))
        whole = data.size - data.size % WEBRTC_FRAME_SAMPLES
        self._partial = data[whole:]
        for frame in data[:whole].reshape(-1, WEBRTC_FRAME_SAMPLES):
            level = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))
            self._levels.append(level)
            self._frames.append((frame, level))

    def _quiet_level(self) -> float:
        noise = float(np.percentile(self._levels, self.NOISE_PERCENTILE))
        if max(self._levels) < noise * self.MIN_CONTRAST:
            return self.QUIET_FLOOR
        return max(self.QUIET_FLOOR, noise * self.NOISE_MARGIN)

    def pop(self) -> np.ndarray | None:
        self._late = self._late + 1 if len(self._frames) > self.LATE_FRAMES else 0
        if self._late > self.LATE_LIMIT:
            while len(self._frames) > self.LATE_FRAMES:
                self._frames.popleft()
        if not self._frames:
            return None
        if len(self._frames) <= self.TARGET_FRAMES:
            self._pause = 0
            return self._frames.popleft()[0]
        quiet = self._quiet_level()
        while True:
            frame, level = self._frames.popleft()
            self._pause = self._pause + 1 if level <= quiet else 0
            if self._pause <= self.PAUSE_FRAMES or len(self._frames) < self.TARGET_FRAMES:
                return frame
            if any(ahead > quiet for _, ahead in itertools.islice(self._frames, self.ONSET_FRAMES)):
                return frame


class PcmInputAudioTrack(MediaStreamTrack):
    """Upsamples incoming 16 kHz mono PCM16LE chunks to 48 kHz 20ms frames for Opus/WebRTC."""

    kind = "audio"

    def __init__(self) -> None:
        super().__init__()
        self._backlog = MicBacklog()
        self._pts = 0
        self._start: float | None = None

    def push_pcm16_16k(self, raw: bytes) -> None:
        if len(raw) < 2:
            return
        trimmed = raw[: len(raw) - (len(raw) % 2)]
        samples_16k = np.frombuffer(trimmed, dtype=np.int16)
        if samples_16k.size == 0:
            return
        # Exact 3x linear upsampling 16 kHz -> 48 kHz
        n = samples_16k.size
        x_old = np.arange(n, dtype=np.float32)
        x_new = np.linspace(0.0, max(0, n - 1), n * 3, dtype=np.float32)
        up = np.interp(x_new, x_old, samples_16k.astype(np.float32))
        up_i16 = np.clip(np.rint(up), -32768, 32767).astype(np.int16)
        self._backlog.push(up_i16)

    async def recv(self) -> av.AudioFrame:
        if self._start is None:
            self._start = time.monotonic()
        else:
            target = self._start + (self._pts / WEBRTC_RATE)
            delay = target - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)

        buf = self._backlog.pop()
        if buf is None:
            buf = np.zeros(WEBRTC_FRAME_SAMPLES, dtype=np.int16)

        frame = av.AudioFrame.from_ndarray(buf.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = WEBRTC_RATE
        frame.pts = self._pts
        frame.time_base = fractions.Fraction(1, WEBRTC_RATE)
        self._pts += WEBRTC_FRAME_SAMPLES
        return frame


async def run_bridge() -> None:
    # No STUN: aiortc's default asks for the public address on every interface and waits 5 s for
    # the ones without internet, such as a VPN. OpenAI is reachable directly and this side opens
    # the connection, so the address is not needed.
    pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    mic_track = PcmInputAudioTrack()
    pc.addTrack(mic_track)
    dc = pc.createDataChannel("oai-events")

    resampler = av.AudioResampler(format="s16", layout="mono", rate=OUTPUT_PCM_RATE)
    stop_event = asyncio.Event()
    dc_ready = asyncio.Event()

    @pc.on("connectionstatechange")
    async def on_state_change() -> None:
        if pc.connectionState in ("failed", "closed", "disconnected"):
            emit({"type": "closed", "reason": f"webrtc_{pc.connectionState}"})
            stop_event.set()

    @pc.on("track")
    def on_track(track) -> None:
        if track.kind != "audio":
            return

        async def pump_remote_audio() -> None:
            try:
                while not stop_event.is_set():
                    frame = await track.recv()
                    for out_frame in resampler.resample(frame):
                        arr = out_frame.to_ndarray()
                        pcm_bytes = arr.astype(np.int16, copy=False).tobytes()
                        if pcm_bytes:
                            emit(
                                {
                                    "type": "audio_out",
                                    "data": base64.b64encode(pcm_bytes).decode("ascii"),
                                }
                            )
            except Exception as exc:  # noqa: BLE001
                if not stop_event.is_set():
                    emit({"type": "error", "message": f"audio_out_error: {exc}"})

        asyncio.create_task(pump_remote_audio())

    @dc.on("open")
    def on_dc_open() -> None:
        dc_ready.set()
        emit({"type": "ready"})

    @dc.on("close")
    def on_dc_close() -> None:
        emit({"type": "closed", "reason": "datachannel_closed"})
        stop_event.set()

    @dc.on("message")
    def on_dc_message(message) -> None:
        if not isinstance(message, str):
            return
        try:
            payload = json.loads(message)
        except Exception:  # noqa: BLE001
            return
        emit({"type": "oai_event", "event": payload})

    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)
    deadline = time.monotonic() + 3.0
    while pc.iceGatheringState != "complete" and time.monotonic() < deadline:
        await asyncio.sleep(0.05)

    emit({"type": "offer", "sdp": pc.localDescription.sdp})

    loop = asyncio.get_running_loop()
    stdin_queue: asyncio.Queue[str | None] = asyncio.Queue()

    def stdin_reader() -> None:
        try:
            for line in sys.stdin:
                loop.call_soon_threadsafe(stdin_queue.put_nowait, line)
        finally:
            loop.call_soon_threadsafe(stdin_queue.put_nowait, None)

    import threading

    threading.Thread(target=stdin_reader, daemon=True).start()

    try:
        while not stop_event.is_set():
            get_task = asyncio.create_task(stdin_queue.get())
            stop_task = asyncio.create_task(stop_event.wait())
            done, pending = await asyncio.wait(
                {get_task, stop_task}, return_when=asyncio.FIRST_COMPLETED
            )
            for p in pending:
                p.cancel()
            if stop_task in done:
                break
            raw_line = get_task.result()
            if raw_line is None:
                break
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                cmd = json.loads(raw_line)
            except Exception:  # noqa: BLE001
                continue

            ctype = cmd.get("type")
            if ctype == "answer":
                sdp = str(cmd.get("sdp") or "")
                if sdp:
                    await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type="answer"))
            elif ctype == "audio_in":
                b64 = cmd.get("data")
                if isinstance(b64, str) and b64:
                    mic_track.push_pcm16_16k(base64.b64decode(b64))
            elif ctype == "oai_send":
                ev = cmd.get("event")
                if dc_ready.is_set() and isinstance(ev, dict):
                    try:
                        dc.send(json.dumps(ev, ensure_ascii=False))
                    except Exception as exc:  # noqa: BLE001
                        emit({"type": "error", "message": f"oai_send_failed: {exc}"})
            elif ctype == "close":
                break
    finally:
        await pc.close()


if __name__ == "__main__":
    try:
        asyncio.run(run_bridge())
    except Exception as exc:  # noqa: BLE001
        emit({"type": "error", "message": str(exc)})
        sys.exit(1)
