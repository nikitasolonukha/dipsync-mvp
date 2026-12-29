import contextlib
import io
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch
from decimal import Decimal
from main import TELEGRAM_LIMIT, ai_rank, analyze, load_csv, main, render, send_telegram, telegram_length, validate_rank

ROOT = Path(__file__).parent.parent

LLM_ENV = {"LLM_CHAT_ENDPOINT": "https://llm.invalid", "LLM_API_KEY": "test-key", "LLM_MODEL": "test"}
START = date(2026, 1, 1)

def row(orders=10, revenue=1000, ad_spend=50, stock=9999):
    return dict(orders=Decimal(orders), revenue=Decimal(revenue), ad_spend=Decimal(ad_spend), stock=Decimal(stock))

def history(*rows, start=START):
    return {start + timedelta(days=n): r for n, r in enumerate(rows)}

def kinds(groups):
    return {(s["kind"], s["severity"]) for s in analyze(groups)[1]}

class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.groups = load_csv(ROOT/"data/sample.csv")
        self.latest, self.signals = analyze(self.groups)
        self.ids = {r["id"] for r in self.signals}
    def test_seeded_signals(self):
        self.assertEqual(len(self.groups),12)
        self.assertTrue({"LAMP-01:drop","MUG-12:ads","MUG-12:stock","SOAP-05:stock","VASE-06:ads_zero","CUP-10:stockout"}.issubset(self.ids))
        self.assertFalse(any(s.startswith("TOWEL-03:") for s in self.ids))
    def test_no_invented_rank(self):
        ids=[s["id"] for s in self.signals]
        self.assertEqual(validate_rank(self.signals,ids), self.signals)
        with self.assertRaises(ValueError):
            validate_rank(self.signals, ids[:-1]+["MADE-UP"])
        with self.assertRaises(ValueError):
            validate_rank(self.signals, ids[::-1])
    def test_report_contains_action(self):
        messages=render(self.latest, self.signals)
        self.assertEqual(len(messages),1)
        self.assertIn("Действие:",messages[0])
    def test_duplicate_csv_not_silent(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bad.csv"
            p.write_text("date,sku,orders,revenue,ad_spend,stock\n2026-01-01,a,1,1,0,1\n2026-01-01,a,1,1,0,1\n")
            with self.assertRaisesRegex(ValueError,"дубликат"):
                load_csv(p)
    def test_telegram_payload_mock(self):
        with patch.dict("os.environ",{"TG_BOT_TOKEN":"test-token","TG_CHAT_ID":"123"}), patch("main.post_json", return_value={"ok":True,"result":{"message_id":77}}) as send:
            self.assertEqual(send_telegram(["Сводка"]),[77])
            self.assertEqual(send.call_args.args[1],{"chat_id":"123","text":"Сводка"})
    def test_empty_revenue_finite(self):
        self.assertIn("VASE-06:ads_zero",self.ids)
        self.assertNotIn("VASE-06:ads",self.ids)
    def test_custom_threshold(self):
        _, signals=analyze(self.groups,ad_threshold=Decimal(99))
        self.assertFalse(any(r["kind"]=="ads" for r in signals))
    def test_boundary_ad_share_is_not_signal(self):
        row = self.groups["RUG-04"][self.latest]
        self.assertEqual(row["ad_spend"] * 100 / row["revenue"], 15)
        self.assertNotIn("RUG-04:ads", self.ids)
        _, signals = analyze(self.groups, ad_threshold=Decimal("14.9"))
        self.assertIn("RUG-04:ads", {s["id"] for s in signals})
    def test_drop_severity_boundaries(self):
        def drop(orders):
            _, signals = analyze({"A": history(row(100), row(100), row(orders))})
            return [s["severity"] for s in signals if s["kind"] == "drop"]
        self.assertEqual([drop(71), drop(70), drop(51), drop(50)], [[], [2], [2], [3]])
    def test_report_shows_every_flagged_product_once(self):
        report = "\n".join(render(self.latest, self.signals))
        for sku in {s["sku"] for s in self.signals}:
            self.assertEqual(report.count(sku + ":"), 1)
        for s in self.signals:
            self.assertIn(s["fact"], report)
    def test_sample_stock_matches_orders(self):
        for sku, history in self.groups.items():
            days = sorted(history)
            for before, day in zip(days, days[1:]):
                self.assertEqual(history[before]["stock"] - history[day]["orders"], history[day]["stock"], sku)

    def test_expected_sample_result(self):
        severity = {}
        for s in self.signals:
            severity[s["sku"]] = max(s["severity"], severity.get(s["sku"], 0))
        self.assertEqual((len(self.signals), len(severity)), (10, 7))
        self.assertEqual({k for k, v in severity.items() if v == 3}, {"CUP-10", "LAMP-01", "SOAP-05", "VASE-06"})
        facts = " ".join(s["fact"] for s in self.signals if s["sku"] == "MUG-12")
        self.assertIn("ДРР 26.0%", facts)
        self.assertIn("примерно 2.2 дня", facts)

class RuleTests(unittest.TestCase):
    def test_ad_share_boundary(self):
        self.assertEqual(kinds({"A": history(row(), row(ad_spend=150))}), set())
        self.assertEqual(kinds({"A": history(row(), row(ad_spend=151))}), {("ads", 2)})
    def test_stock_boundaries(self):
        def stock(n):
            return kinds({"A": history(row(), row(), row(stock=n))})
        self.assertEqual([stock(70), stock(69), stock(20), stock(19), stock(0)],
                         [set(), {("stock", 2)}, {("stock", 2)}, {("stock", 3)}, {("stockout", 3)}])
    def test_two_consecutive_days_are_enough(self):
        self.assertEqual(kinds({"A": history(row(100), row(50))}), {("drop", 3)})
    def test_wrong_period_is_rejected(self):
        gap = {**history(row(100), row(100)), date(2026, 1, 25): row(40)}
        for days, message in ((history(row()), "Нужно 2–3 дня"), (history(*[row()] * 4), "Нужно 2–3 дня"), (gap, "не подряд")):
            with self.subTest(message=message, days=len(days)), self.assertRaisesRegex(ValueError, message):
                analyze({"A": days})
    def test_period_may_cross_month_and_year(self):
        self.assertEqual(kinds({"A": history(row(), row(), row(), start=date(2026, 12, 30))}), set())
    def test_missing_sku_day_asks_to_check_data_instead_of_guessing(self):
        full = history(row(), row(), row())
        no_middle = {START: row(100), START + timedelta(days=2): row(1, stock=1)}
        self.assertEqual(kinds({"A": full, "B": no_middle}), {("history", 3)})
        self.assertEqual(kinds({"A": full, "B": history(row(), row())}), {("missing", 3)})
    def test_wrong_period_stops_before_sending(self):
        with tempfile.TemporaryDirectory() as d, patch("main.send_telegram") as send, contextlib.redirect_stderr(io.StringIO()) as err:
            path = Path(d)/"gap.csv"
            path.write_text("date,sku,orders,revenue,ad_spend,stock\n2026-01-01,A,100,1,0,9\n2026-01-09,A,1,1,0,9\n")
            with patch("sys.argv", ["main.py", "--csv", str(path), "--out", d, "--send"]):
                self.assertEqual(main(), 1)
            send.assert_not_called()
            self.assertIn("не подряд", err.getvalue())
            self.assertFalse((Path(d)/"report.txt").exists())
    def test_oversized_values_are_rejected(self):
        # Regression: long or tiny amounts used to produce a message over 4096 units.
        def load(last_row):
            with tempfile.TemporaryDirectory() as d:
                path = Path(d)/"data.csv"
                path.write_text(f"date,sku,orders,revenue,ad_spend,stock\n2026-01-01,{last_row.split(',')[0]},9,1,0,9\n2026-01-02,{last_row}\n")
                return load_csv(path)
        zeros = "0" * 5000
        bad = {
            "long sku": "A" * 65 + ",1,1,0,1",
            "huge number": "A,1e13,1,0,1",
            "long revenue": f"A,1,1000.{zeros},400,1",
            "long ad spend": f"A,1,1000,400.{zeros},1",
            "long orders": f"A,1.{zeros},1000,400,1",
            "tiny revenue": "A,1,1e-9999,400,1",
            "three decimals": "A,1,1000.123,400,1",
        }
        for name, last_row in bad.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "Строка [23]"):
                load(last_row)
        # The largest allowed values still fit, kopecks are kept.
        messages = render(*analyze(load("A" * 64 + ",0,0.01,999999999999.99,1")))
        self.assertTrue(all(telegram_length(m) <= TELEGRAM_LIMIT for m in messages))
        self.assertIn("999999999999.99 ₽ / 0.01 ₽", messages[-1])

class MessageTests(unittest.TestCase):
    def flagged(self, critical, normal=0):
        groups = {f"CRIT-{n:03}": history(row(), row(), row(stock=0)) for n in range(critical)}
        groups.update({f"AAA-{n:03}": history(row(), row(), row(ad_spend=400, stock=50)) for n in range(normal)})
        return analyze(groups)
    def test_twelve_critical_products_are_all_shown(self):
        latest, signals = self.flagged(12, normal=3)
        text = "\n".join(render(latest, signals))
        self.assertIn("критичных: 12", text)
        positions = [text.index(f"CRIT-{n:03}:") for n in range(12)]
        self.assertLess(max(positions), text.index("AAA-000:"))
    def test_long_report_is_split_between_products(self):
        latest, signals = self.flagged(60, normal=60)
        messages = render(latest, signals)
        self.assertGreater(len(messages), 1)
        for n, message in enumerate(messages, 1):
            self.assertLessEqual(telegram_length(message), TELEGRAM_LIMIT)
            self.assertIn(f"(часть {n}/{len(messages)})", message.splitlines()[0])
        lines = [line for m in messages for line in m.splitlines() if ". 🔴" in line or ". 🟠" in line]
        self.assertEqual([int(line.split(".")[0]) for line in lines], list(range(1, 121)))
        self.assertTrue(all("ДРР" in line and "остаток" in line for line in lines[60:]))
    def test_every_part_is_sent_in_order(self):
        replies = [{"ok": True, "result": {"message_id": n}} for n in (1, 2)]
        with patch.dict("os.environ", {"TG_BOT_TOKEN": "test-token", "TG_CHAT_ID": "123"}), patch("main.time.sleep"), patch("main.post_json", side_effect=replies) as send:
            self.assertEqual(send_telegram(["один", "два"]), [1, 2])
            self.assertEqual([c.args[1]["text"] for c in send.call_args_list], ["один", "два"])
    def test_partial_failure_is_reported_without_token(self):
        replies = [{"ok": True, "result": {"message_id": 1}}, OSError("https://api.telegram.org/bottest-token/")]
        with patch.dict("os.environ", {"TG_BOT_TOKEN": "test-token", "TG_CHAT_ID": "123"}), patch("main.time.sleep"), patch("main.post_json", side_effect=replies):
            with self.assertRaisesRegex(RuntimeError, "часть 2 из 2; подтверждено частей: 1") as caught:
                send_telegram(["один", "два"])
        self.assertNotIn("test-token", str(caught.exception))

class LlmTests(unittest.TestCase):
    def setUp(self):
        _, self.signals = analyze(load_csv(ROOT/"data/sample.csv"))
        self.ids = [s["id"] for s in self.signals]
    def ask(self, content):
        reply = {"choices": [{"message": {"content": content}}]}
        with patch.dict("os.environ", LLM_ENV), patch("main.post_json", return_value=reply), contextlib.redirect_stderr(io.StringIO()):
            return ai_rank(self.signals)
    def test_valid_order_is_used_and_facts_stay_the_same(self):
        ids = self.ids[:5][::-1] + self.ids[5:][::-1]
        ranked, mode = self.ask(json.dumps(ids))
        self.assertEqual([s["id"] for s in ranked], ids)
        self.assertEqual(sorted(map(str, ranked)), sorted(map(str, self.signals)))
        self.assertIn("LLM", mode)
    def test_bad_answers_fall_back_to_rules(self):
        ids = self.ids
        bad = {
            "repeated": json.dumps(ids[:-1] + [ids[0]]),
            "extra repeat": json.dumps(ids + [ids[0]]),
            "missing": json.dumps(ids[:-1]),
            "invented": json.dumps(ids[:-1] + ["MADE-UP:ads"]),
            "wrong priority": json.dumps(ids[::-1]),
            "not a list": json.dumps({"ids": ids}),
            "not json": "Вот порядок: сначала CUP-10",
        }
        for name, content in bad.items():
            with self.subTest(name):
                self.assertEqual(self.ask(content), (self.signals, "правила (fallback)"))
    def test_unavailable_model_falls_back_to_rules(self):
        with patch.dict("os.environ", LLM_ENV), patch("main.post_json", side_effect=OSError), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(ai_rank(self.signals), (self.signals, "правила (fallback)"))

if __name__ == "__main__":
    unittest.main()
