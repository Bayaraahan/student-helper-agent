import json
import unittest
from copy import deepcopy
from datetime import date, datetime, timezone
from unittest.mock import Mock, patch

from agent import CLARIFY, NO_DEADLINE, NO_NOTICE, run_agent
from tools import days_until


TODAY = date(2026, 12, 3)
DEADLINE = "2026-12-10"
QUESTION = "외국인 유학생 장학금 신청 마감까지 며칠 남았어?"
VAGUE_QUESTION = "신청까지 며칠 남았어?"
QUERY = "외국인 유학생 장학금 신청 마감"
NOTICE = f"외국인 유학생 장학금 안내\n게시일: 2026-11-20\n신청 마감일: {DEADLINE}"


def call(name, **arguments):
    return {"function": {"name": name, "arguments": arguments}}


class ScriptedOllama:
    def __init__(self, *turns):
        self.turns = iter(turns)
        self.requests = []

    def __call__(self, messages, tools):
        self.requests.append((deepcopy(messages), deepcopy(tools)))
        return {"message": {"role": "assistant", "content": "", "tool_calls": next(self.turns)}}


class AgentTests(unittest.TestCase):
    def setUp(self):
        calculation = patch("agent.days_until", wraps=days_until)
        self.days_until = calculation.start()
        self.addCleanup(calculation.stop)

    def run_with_search(self, notice, *turns):
        search = Mock(return_value=notice)
        chat = ScriptedOllama([call("search_notice", query=QUERY)], *turns, [])
        result = run_agent(QUESTION, search=search, chat=chat, today=TODAY)
        search.assert_called_once_with(QUERY)
        return result, chat

    def test_search_and_calculate_confirmed_deadline(self):
        result, chat = self.run_with_search(NOTICE, [call("days_until", deadline=DEADLINE)])
        self.assertIn("7일 남았습니다", result.answer)
        self.assertEqual(result.evidence, NOTICE)
        self.assertEqual([entry["tool"] for entry in result.calls], ["search_notice", "days_until"])
        self.days_until.assert_called_once_with(DEADLINE, today=TODAY)
        messages, schemas = chat.requests[-1]
        self.assertEqual([schema["function"]["name"] for schema in schemas], ["search_notice", "days_until"])
        returned = {message["tool_name"]: json.loads(message["content"]) for message in messages if message["role"] == "tool"}
        self.assertEqual(returned["search_notice"]["application_deadline"], DEADLINE)
        self.assertEqual(returned["days_until"]["days"], 7)

    def test_vague_first_question_and_follow_up(self):
        search = Mock(return_value=NOTICE)
        chat = ScriptedOllama([call("search_notice", query="신청"), call("days_until", deadline=DEADLINE)], [])
        first = run_agent(VAGUE_QUESTION, search=search, chat=chat, today=TODAY)
        self.assertEqual(first.answer, CLARIFY)
        self.assertTrue(first.needs_clarification)
        self.assertEqual(first.calls, [])
        search.assert_not_called()
        self.days_until.assert_not_called()

        chat = ScriptedOllama([call("search_notice", query=QUERY)], [call("days_until", deadline=DEADLINE)], [])
        second = run_agent("외국인 유학생 장학금", previous_question=VAGUE_QUESTION, search=search, chat=chat, today=TODAY)
        messages, _ = chat.requests[0]
        self.assertEqual([message["content"] for message in messages[1:]], [VAGUE_QUESTION, CLARIFY, "외국인 유학생 장학금"])
        self.assertIn("7일 남았습니다", second.answer)
        self.assertEqual([entry["tool"] for entry in second.calls], ["search_notice", "days_until"])

    def test_notice_without_deadline_rejects_publication_date(self):
        result, _ = self.run_with_search("장학금 공지\n게시일: 2026-11-20", [call("days_until", deadline="2026-11-20")])
        self.assertEqual(result.answer, NO_DEADLINE)
        self.assertEqual([entry["tool"] for entry in result.calls], ["search_notice"])
        self.days_until.assert_not_called()

    def test_no_matching_notice_rejects_calculation(self):
        result, _ = self.run_with_search(" \n", [call("days_until", deadline=DEADLINE)])
        self.assertEqual(result.answer, NO_NOTICE)
        self.assertEqual(result.evidence, "")
        self.assertEqual([entry["tool"] for entry in result.calls], ["search_notice"])
        self.days_until.assert_not_called()

    def test_rejects_invalid_early_and_repeated_calls(self):
        search = Mock(return_value=NOTICE)
        chat = ScriptedOllama(
            [call("search_notice", query=23)],
            [call("search_notice", query=QUERY), call("days_until", deadline=DEADLINE)],
            [call("days_until", deadline="2026-11-20"), call("days_until", deadline=DEADLINE)],
            [call("search_notice", query=QUERY), call("days_until", deadline=DEADLINE)],
            [],
        )
        result = run_agent(QUESTION, search=search, chat=chat, today=TODAY)
        self.assertIn("7일 남았습니다", result.answer)
        self.assertEqual([entry["tool"] for entry in result.calls], ["search_notice", "days_until"])
        search.assert_called_once_with(QUERY)
        self.days_until.assert_called_once_with(DEADLINE, today=TODAY)

    def test_conflicting_deadlines_are_not_used(self):
        result, _ = self.run_with_search(f"{NOTICE}\n신청 마감일: 2026-12-11", [call("days_until", deadline=DEADLINE)])
        self.assertEqual(result.answer, NO_DEADLINE)
        self.days_until.assert_not_called()

    def test_connection_failure_has_no_executed_calls(self):
        search = Mock()
        chat = Mock(side_effect=ConnectionError)
        result = run_agent(QUESTION, search=search, chat=chat)
        self.assertIn("연결할 수 없습니다", result.answer)
        self.assertEqual(result.calls, [])
        search.assert_not_called()
        self.days_until.assert_not_called()


class DateTests(unittest.TestCase):
    def test_future_today_past_and_invalid(self):
        for deadline, count, status in [(DEADLINE, 7, "future"), ("2026-12-03", 0, "today"), ("2026-12-01", -2, "past")]:
            with self.subTest(deadline=deadline):
                result = days_until(deadline, today=TODAY)
                self.assertEqual((result["days"], result["status"]), (count, status))
        for invalid in ["2026-2-01", "2026-02-30", "20261203", None]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                days_until(invalid, today=TODAY)

    @patch("tools.datetime")
    def test_default_date_uses_seoul_at_midnight(self, mocked_clock):
        instant = datetime(2026, 12, 2, 15, tzinfo=timezone.utc)
        mocked_clock.now.side_effect = instant.astimezone
        self.assertEqual(days_until(DEADLINE)["days"], 7)
        self.assertEqual(mocked_clock.now.call_args.args[0].key, "Asia/Seoul")
