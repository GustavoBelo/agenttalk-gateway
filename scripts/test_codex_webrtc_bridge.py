"""Unit tests for the microphone backlog in scripts/codex-webrtc-bridge.py (needs numpy).

Run: python3 -m unittest discover -s scripts -p 'test_*.py'
"""

import importlib.util
import pathlib
import sys
import unittest
from unittest import mock

try:
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("numpy is not installed") from exc

_PATH = pathlib.Path(__file__).with_name("codex-webrtc-bridge.py")
_SPEC = importlib.util.spec_from_file_location("codex_webrtc_bridge", _PATH)
bridge = importlib.util.module_from_spec(_SPEC)
# The media stack is only needed for a real call.
_AIORTC = mock.MagicMock(MediaStreamTrack=object)
with mock.patch.dict(sys.modules, {"av": mock.MagicMock(), "aiortc": _AIORTC}):
    _SPEC.loader.exec_module(bridge)

FRAME = bridge.WEBRTC_FRAME_SAMPLES
SPEECH, NOISE = 6000, 200


def audio(level, frames):
    return np.full(FRAME * frames, level, dtype=np.int16)


def drain(backlog, live=NOISE, limit=3000):
    """Plays in real time, one live frame arriving per frame sent, until caught up."""
    sent = []
    while len(backlog._frames) > backlog.TARGET_FRAMES and len(sent) < limit:
        sent.append(int(backlog.pop()[0]))
        backlog.push(audio(live, 1))
    return sent


class MicBacklogTests(unittest.TestCase):
    def test_speech_before_the_connection_is_kept_and_the_wait_is_not(self):
        backlog = bridge.MicBacklog()
        backlog.push(audio(NOISE, 100))
        backlog.push(audio(SPEECH, 200))  # 4 s, twice what used to fit
        backlog.push(audio(NOISE, 150))
        sent = drain(backlog)
        self.assertEqual(sent.count(SPEECH), 200)
        self.assertLessEqual(sent.count(NOISE), 2 * backlog.PAUSE_FRAMES + 1)

    def test_pauses_between_words_survive_the_catch_up(self):
        backlog = bridge.MicBacklog()
        for _ in range(5):
            backlog.push(audio(SPEECH, 20))
            backlog.push(audio(NOISE, 8))
        self.assertEqual(drain(backlog)[:56], ([SPEECH] * 20 + [NOISE] * 8) * 2)

    def test_steady_audio_is_untouched(self):
        backlog = bridge.MicBacklog()
        for level in [NOISE] * 40 + [SPEECH] * 10 + [NOISE] * 40:
            backlog.push(audio(level, 1))
            self.assertEqual(int(backlog.pop()[0]), level)
        self.assertIsNone(backlog.pop())

    def test_constant_noise_cannot_delay_the_whole_call(self):
        backlog = bridge.MicBacklog()
        backlog.push(audio(SPEECH, 450))
        drain(backlog, live=SPEECH, limit=backlog.LATE_LIMIT + 5)
        self.assertLessEqual(len(backlog._frames), backlog.LATE_FRAMES + 1)

    def test_odd_chunk_sizes_are_reassembled(self):
        backlog = bridge.MicBacklog()
        backlog.push(audio(SPEECH, 1)[:500])
        self.assertIsNone(backlog.pop())
        backlog.push(audio(SPEECH, 1)[:500])
        self.assertEqual(backlog.pop().size, FRAME)


if __name__ == "__main__":
    unittest.main()
