"""Small CSV statistics pipeline. No dependencies beyond Python."""
import argparse
import csv
import json
import os
import sys
import time
import urllib.request
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).parent
FIELDS = ("date", "sku", "orders", "revenue", "ad_spend", "stock")
D = Decimal
CRITICAL_DROP = D("50")  # падение заказов от 50% поднимаем в критичные
MAX_DAYS = 3  # MVP: 2–3 календарных дня подряд
MAX_SKU = 64
MAX_NUMBER = D(10) ** 12
MAX_DIGITS = 20  # a longer record would be copied into the message as is
TELEGRAM_LIMIT = 4096

def load_csv(path):
    groups = defaultdict(dict)
    with open(path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError(f"CSV требует поля: {', '.join(FIELDS)}")
        for line, row in enumerate(reader, 2):
            try:
                day = date.fromisoformat(row["date"])
                sku = row["sku"].strip()
                if any(len(row[k].strip()) > MAX_DIGITS for k in FIELDS[2:]):
                    raise ValueError(f"число длиннее {MAX_DIGITS} символов")
                vals = {k: D(row[k]) for k in FIELDS[2:]}
                if len(sku) > MAX_SKU or not sku.isprintable():
                    raise ValueError(f"SKU длиннее {MAX_SKU} символов или с непечатными символами")
                if not sku or any(not v.is_finite() or v < 0 or v > MAX_NUMBER for v in vals.values()):
                    raise ValueError("пустой SKU или неверное число")
                if any(vals[k] != vals[k].to_integral_value() for k in ("orders", "stock")):
                    raise ValueError("orders/stock должны быть целыми")
                if any(vals[k] != round(vals[k], 2) for k in ("revenue", "ad_spend")):
                    raise ValueError("в суммах допустимо не больше двух знаков после запятой")
                if day in groups[sku]:
                    raise ValueError("дубликат даты и SKU")
                groups[sku][day] = vals
            except (ValueError, ArithmeticError, TypeError, AttributeError) as error:
                raise ValueError(f"Строка {line}: {error}") from None
    if not groups:
        raise ValueError("CSV пуст")
    return groups

def check_period(days):
    """A gap or a longer history would make "previous days" mean something else."""
    period = f"{days[0]:%d.%m.%Y}–{days[-1]:%d.%m.%Y}"
    if not 2 <= len(days) <= MAX_DAYS:
        raise ValueError(f"Нужно 2–{MAX_DAYS} дня подряд, в CSV дат: {len(days)} ({period})")
    if days[-1] - days[0] != timedelta(days=len(days) - 1):
        raise ValueError(f"Даты идут не подряд ({period}): анализ остановлен, чтобы не дать ложный сигнал")

def analyze(groups, ad_threshold=D("15"), stock_days=D("7"), drop_threshold=D("30")):
    days = sorted({d for history in groups.values() for d in history})
    check_period(days)
    latest = days[-1]
    result = []
    def add(sku, kind, fact, action, severity):
        result.append(dict(id=f"{sku}:{kind}", sku=sku, kind=kind, fact=fact, action=action, severity=severity))
    for sku, history in sorted(groups.items()):
        if latest not in history:
            add(sku, "missing", "нет строки за последний день", "проверить выгрузку", 3)
            continue
        row = history[latest]
        prev = [history[d]["orders"] for d in days[:-1] if d in history]
        if len(prev) != len(days) - 1:
            add(sku, "history", "неполная история", "проверить полноту выгрузки", 3)
        avg = sum(prev, D(0)) / len(prev) if prev else D(0)
        if avg > 0 and len(prev) == len(days)-1:
            decline = (avg - row["orders"]) * 100 / avg
            if decline >= drop_threshold:
                add(sku, "drop", f"заказы: {row['orders']} против среднего {avg:.1f}, снижение {decline:.1f}%", "проверить трафик, цену и наличие; не считать причину доказанной", 3 if decline >= CRITICAL_DROP else 2)
        if row["revenue"] > 0:
            share = row["ad_spend"] * 100 / row["revenue"]
            if share > ad_threshold:
                add(sku, "ads", f"ДРР {share:.1f}% ({row['ad_spend']} ₽ / {row['revenue']} ₽)", "проверить кампании и маржу до изменения бюджета", 2)
        elif row["ad_spend"] > 0:
            add(sku, "ads_zero", f"реклама {row['ad_spend']} ₽ при нулевой выручке", "проверить задержку атрибуции и кампании", 3)
        history_values = [v["orders"] for v in history.values()]
        avg_orders = sum(history_values, D(0)) / len(history_values)
        if row["stock"] == 0:
            add(sku, "stockout", "остаток 0", "проверить наличие и поставку", 3)
        elif avg_orders > 0 and len(history) == len(days):
            cover = row["stock"] / avg_orders
            if cover < stock_days:
                add(sku, "stock", f"остаток {row['stock']}, примерно {cover:.1f} дня при {avg_orders:.1f} заказа/день", "уточнить срок пополнения и запланировать поставку", 3 if cover < 2 else 2)
    return latest, sorted(result, key=lambda x: (-x["severity"], x["sku"], x["kind"]))

def post_json(url, payload, headers=None, timeout=15):
    request = urllib.request.Request(url, data=json.dumps(payload, ensure_ascii=False).encode(), headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)

def ai_rank(signals):
    # The model only orders existing IDs in each priority class. It cannot change
    # numbers or actions. If unavailable, fall back to deterministic ordering.
    endpoint = os.environ.get("LLM_CHAT_ENDPOINT")
    key = os.environ.get("LLM_API_KEY")
    model = os.environ.get("LLM_MODEL")
    if not (endpoint and key and model) or not signals:
        return signals, "правила (без LLM)"
    prompt = (ROOT / "prompt.txt").read_text(encoding="utf-8")
    try:
        reply = post_json(endpoint, {"model": model, "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(signals, ensure_ascii=False)}]}, {"Authorization": f"Bearer {key}"})
        ids = json.loads(reply["choices"][0]["message"]["content"])
        return validate_rank(signals, ids), "LLM (проверенный порядок)"
    except Exception:
        print("LLM недоступна или вернула неверный ответ; используем правила.", file=sys.stderr)
        return signals, "правила (fallback)"

def validate_rank(signals, ids):
    lookup = {s["id"]: s for s in signals}
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids) or len(ids) != len(lookup) or set(ids) != set(lookup):
        raise ValueError("Неверные ID")
    ranked = [lookup[i] for i in ids]
    if [r["severity"] for r in ranked] != sorted((r["severity"] for r in ranked), reverse=True):
        raise ValueError("Нарушена приоритетность")
    return ranked

def telegram_length(text):
    # Telegram counts UTF-16 code units: an emoji takes two.
    return len(text.encode("utf-16-le")) // 2

def render(latest, signals, limit=TELEGRAM_LIMIT):
    """Return one or more messages. Every flagged product is included."""
    products = {}
    for s in signals:
        products.setdefault(s["sku"], []).append(s)
    critical = sum(any(s["severity"] == 3 for s in items) for items in products.values())
    title = f"Утренняя сводка · {latest:%d.%m.%Y}"
    summary = f"Товаров с сигналами: {len(products)}; критичных: {critical}. Всего сигналов: {len(signals)}."
    if not signals:
        summary += "\nПо заданным правилам отклонений не найдено."
    lines = []
    for i, (sku, items) in enumerate(products.items(), 1):
        icon = "🔴" if any(s["severity"] == 3 for s in items) else "🟠"
        facts = "; ".join(s["fact"] for s in items)
        actions = "; ".join(s["action"] for s in items)
        lines.append(f"{i}. {icon} {sku}: {facts}. Действие: {actions}.")
    # Split between products only. Reserve room for " (часть 10/12)" in the title.
    parts = [[summary]]
    for line in lines:
        if telegram_length("\n".join([title, *parts[-1], line])) + 20 > limit:
            parts.append([])
        parts[-1].append(line)
    if len(parts) == 1:
        return ["\n".join([title, *parts[0]])]
    return ["\n".join([f"{title} (часть {n}/{len(parts)})", *part]) for n, part in enumerate(parts, 1)]

def send_telegram(messages):
    token = os.environ.get("TG_BOT_TOKEN")
    chat_id = os.environ.get("TG_CHAT_ID")
    if not token or not chat_id:
        raise ValueError("Установите TG_BOT_TOKEN и TG_CHAT_ID")
    ids = []
    for number, text in enumerate(messages, 1):
        if number > 1:
            time.sleep(1)  # Telegram asks for about one message per second in a chat.
        # Do not log exceptions that might contain the token-bearing URL.
        try:
            r = post_json(f"https://api.telegram.org/bot{token}/sendMessage", {"chat_id": chat_id, "text": text})
            if not r.get("ok"):
                raise ValueError
            ids.append(r["result"]["message_id"])
        except Exception:
            raise RuntimeError(f"Telegram не подтвердил часть {number} из {len(messages)}; подтверждено частей: {len(ids)}. Проверьте настройки и доступ.") from None
    return ids

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=ROOT / "data/sample.csv", type=Path)
    parser.add_argument("--out", default=ROOT / "output", type=Path)
    parser.add_argument("--ad-percent", default=D("15"), type=D)
    parser.add_argument("--stock-days", default=D("7"), type=D)
    parser.add_argument("--drop-percent", default=D("30"), type=D)
    parser.add_argument("--llm", action="store_true", help="опциональная сортировка сигналов LLM")
    parser.add_argument("--send", action="store_true", help="реальная отправка в настроенный Telegram-чат")
    args = parser.parse_args()
    if any(not x.is_finite() or x <= 0 for x in (args.ad_percent, args.stock_days, args.drop_percent)):
        parser.error("Пороги должны быть положительными")
    try:
        latest, signals = analyze(load_csv(args.csv), args.ad_percent, args.stock_days, args.drop_percent)
        mode = "правила (без LLM)"
        if args.llm:
            signals, mode = ai_rank(signals)
        messages = render(latest, signals)
        report = "\n\n".join(messages)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "signals.json").write_text(json.dumps(signals, ensure_ascii=False, indent=2), encoding="utf-8")
        (args.out / "report.txt").write_text(report+"\n", encoding="utf-8")
        print(report, f"\nРежим: {mode}")
        if args.send:
            print("Telegram подтвердил сообщение:", *send_telegram(messages))
    except (ValueError, OSError, RuntimeError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
