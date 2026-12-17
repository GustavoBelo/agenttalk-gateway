"""Unit tests for scripts/agenttalk-notify.py card builders (stdlib only).

Run: python3 -m unittest discover -s scripts -p 'test_*.py'
"""

import importlib.util
import pathlib
import unittest

_PATH = pathlib.Path(__file__).with_name("agenttalk-notify.py")
_SPEC = importlib.util.spec_from_file_location("agenttalk_notify", _PATH)
notify = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(notify)


class WazeCardTests(unittest.TestCase):
    def test_latlon_uses_app_scheme(self):
        c = notify.waze_card("Go", "-23.5505,-46.6333")
        self.assertEqual(c["kind"], "waze")
        self.assertEqual(c["url"], "waze://?ll=-23.5505,-46.6333&navigate=yes")

    def test_free_text_uses_universal_link(self):
        c = notify.waze_card("Go", "Aeroporto Guarulhos", "GRU")
        self.assertEqual(c["kind"], "waze")
        self.assertEqual(c["url"], "https://waze.com/ul?q=Aeroporto+Guarulhos")
        self.assertEqual(c["subtitle"], "GRU")

    def test_free_text_is_encoded(self):
        c = notify.waze_card("Go", "Rua A & B, 10?x=1")
        self.assertEqual(c["url"], "https://waze.com/ul?q=Rua+A+%26+B%2C+10%3Fx%3D1")

    def test_cli_builds_free_text_waze_card(self):
        title, value, sub = notify._parts("Waze::Aeroporto Guarulhos")
        self.assertEqual(notify.waze_card(title, value, sub)["url"],
                         "https://waze.com/ul?q=Aeroporto+Guarulhos")


if __name__ == "__main__":
    unittest.main()
