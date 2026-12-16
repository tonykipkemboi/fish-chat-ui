"""Synthetic remote MCP frames, isolated from all real credentials and endpoints."""

import json
import sys
import threading
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tavily_mcp as tm
import web_search

import research


def frame(payload=None, status=200):
    resp = Mock(status=status)
    resp.getheader.side_effect = lambda name, default=None: (
        "text/event-stream" if name == "Content-Type" else default
    )
    resp.read.return_value = (
        ("event: message\ndata: " + json.dumps(payload) + "\n\n").encode()
        if payload
        else b""
    )
    return resp


class RemoteSearch(unittest.TestCase):
    def setUp(self):
        self.cancel = threading.Event()
        self.key = "tvly-" + "fake" * 8
        self.enterContext(patch.object(tm, "read_key", return_value=self.key))
        self.enterContext(patch.object(tm, "configured", return_value=True))
        self.http = self.enterContext(patch.object(tm, "HTTPSConnection"))
        self.local = self.enterContext(patch.object(web_search, "lookup"))
        self.today = date.today()

    def row(self, title, published=None):
        return dict(
            url="https://example.org/" + title,
            title=title,
            content="Test excerpt",
            published_date=published or str(self.today),
        )

    def responses(self, *batches):
        frames = []
        for rows in batches:
            frames.extend(
                [
                    frame(dict(id=1, result=dict(protocolVersion=tm.PROTOCOL))),
                    frame(status=202),
                    frame(
                        dict(id=2, result=dict(structuredContent=dict(results=rows)))
                    ),
                ]
            )
        self.http.return_value.getresponse.side_effect = frames

    def tools(self):
        calls = []
        for call in self.http.return_value.request.call_args_list:
            method, path, body, headers = call.args
            self.assertEqual(path, "/mcp/")
            self.assertEqual(method, "POST")
            self.assertNotIn(self.key, body + path)
            self.assertEqual(headers["Authorization"], "Bearer " + self.key)
            payload = json.loads(body)
            if payload["method"] == "tools/call":
                calls.append(payload["params"])
        self.local.assert_not_called()
        return calls

    def investigate(self, question, decisions):
        with patch.object(research, "decide", side_effect=decisions):
            return research.investigate(
                None,
                question,
                None,
                None,
                self.cancel,
                Mock(),
                lambda: True,
                "verified",
            )

    def test_agent_selects_followup_search_and_sources(self):
        prior = str(self.today - timedelta(days=1))
        self.responses(
            [self.row("New"), self.row("Stale", prior)],
            [self.row("Update")],
        )
        result = self.investigate(
            "Which models came out today?",
            [
                "TODAY AI model launches",
                "SEARCH publisher official launch news",
                "DONE 1 2",
                "1 2",
            ],
        )
        self.assertEqual(result.provider, "tavily")
        self.assertEqual({r["title"] for r in result.results}, {"New", "Update"})
        calls = self.tools()
        self.assertEqual([c["name"] for c in calls], ["tavily_search", "tavily_search"])
        searches = [c["arguments"] for c in calls]
        for search in searches:
            self.assertEqual(search["topic"], "general")
            self.assertEqual(search["search_depth"], "advanced")
            self.assertNotIn("include_domains", search)
        self.assertTrue(searches[0]["filter_by_published_date"])
        self.assertEqual(searches[0]["start_date"], prior)
        self.assertEqual(searches[0]["end_date"], str(self.today + timedelta(days=1)))
        self.assertIn(self.today.strftime("%B %d, %Y"), searches[0]["query"])
        self.assertIn("publisher official launch news", searches[1]["query"])
        self.assertFalse(searches[1].get("filter_by_published_date"))
        self.assertNotIn("start_date", searches[1])
        self.assertNotIn("end_date", searches[1])
        self.assertIn("published_or_updated", web_search.evidence(result.results))

    def test_independent_body_check_excludes_misleading_headline(self):
        self.responses([self.row("Wrong"), self.row("Update")])
        result = self.investigate(
            "What's new today?",
            [
                "TODAY new releases",
                "DONE 1 2",
                "2",
            ],
        )
        self.assertEqual([r["title"] for r in result.results], ["Update"])

    def test_insufficient_evidence_prompts_another_search_then_abstention(self):
        self.responses([self.row("Old")], [], [])
        result = self.investigate(
            "What happened today?",
            [
                "TODAY new releases",
                "DONE 1",
                "NONE",
                "release log",
                "UNKNOWN",
                "release news",
                "DONE 1",
                "NONE",
            ],
        )
        self.assertTrue(result.unverified)
        self.assertEqual(len(self.tools()), 3)

    def test_read_selected_search_result_adds_page_evidence(self):
        museum = self.row("Museum")
        detail = "The museum opens at 10 am on Sundays."
        self.responses(
            [museum, self.row("Other")],
            [dict(url=museum["url"], raw_content=detail)],
        )
        result = self.investigate(
            "When does the museum open?",
            ["SEARCH museum hours", "READ 1", "DONE 1"],
        )
        calls = self.tools()
        self.assertEqual(
            [c["name"] for c in calls], ["tavily_search", "tavily_extract"]
        )
        self.assertEqual(calls[1]["arguments"]["urls"], [museum["url"]])
        self.assertEqual([r["url"] for r in result.results], [museum["url"]])
        self.assertIn(detail, web_search.evidence(result.results))

    def test_weak_evidence_retries_with_different_angle(self):
        self.responses([], [self.row("Official")])
        result = self.investigate(
            "When can I visit?",
            ["SEARCH opening times", "UNKNOWN", "public visitor schedule", "DONE 1"],
        )
        self.assertEqual(result.queries, ("opening times", "public visitor schedule"))
        self.assertEqual(result.results[0]["title"], "Official")

    def test_upcoming_question_filters_past_only_sources(self):
        yesterday = self.today - timedelta(days=1)
        tomorrow = self.today + timedelta(days=1)
        self.responses(
            [
                dict(
                    self.row("Previous"),
                    content=f"Festival starts {yesterday:%B %d, %Y}",
                ),
                dict(self.row("Current"), content=f"Festival starts {tomorrow}."),
            ]
        )
        result = self.investigate(
            "When is the next festival?", ["UPCOMING festival schedule", "DONE 1"]
        )
        self.assertEqual(result.after, self.today)
        self.assertEqual(result.results[0]["title"], "Current")
        self.assertIn(self.today.strftime("after %B %d %Y"), result.queries[0])

    def test_current_question_starts_recent_then_allows_undated_primary_sources(self):
        self.responses([self.row("Report")], [self.row("Primary")])
        result = self.investigate(
            "What's the latest?",
            ["CURRENT service status", "SEARCH official status", "DONE 2"],
        )
        first, second = [call["arguments"] for call in self.tools()]
        self.assertTrue(result.current)
        self.assertTrue(first["filter_by_published_date"])
        self.assertNotIn("start_date", second)
        self.assertEqual(result.results[0]["title"], "Primary")

    def test_followup_avoids_repeating_previous_queries(self):
        self.responses([self.row("Primary")])
        previous = research.Research("train times", ("train times",), provider="tavily")
        with patch.object(
            research,
            "decide",
            side_effect=["DEEP", "official timetable", "DONE 1"],
        ):
            result = research.investigate(
                None,
                "Please double check",
                None,
                previous,
                self.cancel,
                Mock(),
                lambda: True,
                "verified",
            )
        self.assertEqual(result.queries, ("official timetable",))
        self.assertEqual(len(self.tools()), 1)

    def test_general_news_lookup_can_follow_a_lead(self):
        self.responses([self.row("Local")], [self.row("Report")])
        result = self.investigate(
            "What happened at the summit?",
            ["SEARCH summit outcome", "NEWS summit final statement", "DONE 2"],
        )
        self.assertEqual(self.tools()[1]["arguments"]["topic"], "news")
        self.assertEqual(result.results[0]["title"], "Report")

    def test_read_cannot_fetch_an_arbitrary_url(self):
        self.responses([self.row("Museum")])
        self.investigate(
            "When does the museum open?",
            [
                "SEARCH museum hours",
                "READ https://not-a-result.example.org/page",
                "DONE 1",
            ],
        )
        self.assertEqual([c["name"] for c in self.tools()], ["tavily_search"])

    def test_mcp_failure_never_sends_query_to_fallback(self):
        self.http.return_value.getresponse.return_value = frame(status=401)
        with patch.object(research, "decide", return_value="SEARCH public hours"):
            with self.assertRaises(web_search.SearchError):
                research.investigate(
                    None, "", None, None, self.cancel, Mock(), lambda: True, "verified"
                )
        self.local.assert_not_called()

    def test_privacy_filter_allows_dates_and_rejects_keys(self):
        self.assertTrue(research.public_terms("model releases 2026-12-14"))
        self.assertFalse(research.public_terms("use " + self.key))
        self.assertFalse(research.public_terms("call 555-867-5309"))
