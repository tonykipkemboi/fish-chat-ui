"""Offline checks for Tavily setup using synthetic keys and account identities."""

import sys
import unittest
from hashlib import sha256
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server
import tavily_mcp

KEY = "tvly-" + "Test1234" * 4
LINK = "https://mcp.tavily.com/mcp/?tavilyApiKey=" + KEY


class TavilySettings(unittest.TestCase):
    def test_key_or_remote_link(self):
        for value in (KEY, LINK):
            with self.subTest(value=value):
                self.assertEqual(tavily_mcp.parse_key(f"  {value}\n"), KEY)

    def test_rejects_placeholders_and_invalid_links_without_echoing_key(self):
        for value in (
            "",
            "invalid",
            "tvly-YOUR_API_KEY",
            LINK.replace(KEY, "tvly-YOUR_API_KEY"),
            LINK.replace(KEY, ""),
            LINK.replace("https:", "http:"),
            LINK.replace("tavily.com", "tavily.com.example.org"),
            LINK.replace("tavily.com", "tavily.com@example.org"),
            LINK.replace("/mcp/", "/other/"),
            LINK.replace("tavilyApiKey", "wrongParameter"),
            LINK + "&tavilyApiKey=" + KEY,
        ):
            with self.subTest(value=value):
                with self.assertRaises(ValueError) as err:
                    tavily_mcp.parse_key(value)
                self.assertNotIn(KEY, str(err.exception))

    def test_replace_and_disconnect_are_scoped_to_one_profile(self):
        a, b = (sha256(name).hexdigest() for name in (b"alice", b"bob"))
        other = "tvly-" + "B" * 32
        replacement = "tvly-" + "R" * 32
        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / "keys"
            with patch.object(tavily_mcp, "KEY_DIR", directory):
                self.assertIsNone(tavily_mcp.read_key(a))
                tavily_mcp.save_key(a, KEY)
                self.assertEqual(tavily_mcp.read_key(a), KEY)
                self.assertIsNone(tavily_mcp.read_key(b))
                tavily_mcp.save_key(b, other)
                tavily_mcp.save_key(a, replacement)
                self.assertEqual(tavily_mcp.read_key(a), replacement)
                files = [p for p in directory.iterdir() if p.is_file()]
                self.assertEqual(len(files), 2)
                for path in files:
                    self.assertEqual(S_IMODE(path.stat().st_mode), 0o600)
                tavily_mcp.remove_key(a)
                self.assertIsNone(tavily_mcp.read_key(a))
                self.assertEqual(tavily_mcp.read_key(b), other)

    def test_only_authenticated_relay_gets_a_search_profile(self):
        login = "caller@example.org"
        owner = sha256(login.encode()).hexdigest()
        relay = "private.example.org:8908"
        with patch.multiple(
            server, PROXY=relay, OWNER=owner, PHONE="192.0.2.12", SPARK="192.0.2.2"
        ):
            for ip, host, identity, expected in (
                ("127.0.0.1", relay, login, owner),
                ("127.0.0.1", relay, "", None),
                ("127.0.0.1", relay, "someone@example.org", None),
                ("127.0.0.1", "localhost:18908", login, None),
                ("192.0.2.12", "192.0.2.2:8908", login, None),
                ("192.0.2.12", relay, login, None),
            ):
                with self.subTest(ip=ip, host=host, identity=identity):
                    conn = SimpleNamespace(
                        client=SimpleNamespace(host=ip),
                        headers={"host": host, "tailscale-user-login": identity},
                    )
                    self.assertEqual(server.search_profile(conn), expected)


if __name__ == "__main__":
    unittest.main()
