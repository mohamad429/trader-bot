import argparse
import json
import os
import time
import requests

DEFAULT_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/decisions"

SAMPLE_INPUT = json.dumps(
    {
        "ta_dossier": {
            "asset": "BTCUSDT",
            "current_price": 60537.0,
            "daily_regime": "STRONG_DOWNTREND",
            "nearest_support": {"price": 59800.0, "dist_pct": -1.22, "tested_previously": True},
            "last_2_candles_4h": [
                "RED with long lower rejection wick and 2.1x volume at support",
                "GREEN strong body closing above previous candle midpoint",
            ],
        },
        "headlines": [
            "[H0] [1.5h ago] Major ETF issuers report $420M net inflows despite weekly price dip",
            "[H1] [3.0h ago] Top 10 best crypto memes of the week ranked by Twitter users",
            "[H2] [5.0h ago] Federal Reserve official hints rate cuts remain on the table if inflation cools",
        ],
    },
    indent=2,
)

QUESTIONS = {
    "should_escalate": {
        "type": "noul",
        "instructions": (
            "Based on the technical dossier and headlines, is there a meaningful trading setup "
            "at support that justifies waking up a senior trader?"
        ),
        "criteria": {
            "true_description": "Clear reaction at key support with supportive catalysts.",
            "false_description": "Random mid-range chop with no actionable edge.",
        },
    },
    "news_sentiment": {
        "type": "choice",
        "instructions": "What is the overall short-term (24-48h) sentiment of the provided headlines?",
        "criteria": {
            "bullish": "Net positive catalysts or inflows.",
            "bearish": "Net negative shocks or sell pressure.",
            "neutral": "Routine noise with no directional bias.",
        },
    },
    "event_risk": {
        "type": "score",
        "instructions": "Rate the short-term headline/macro volatility hazard over the next 24 hours.",
        "criteria": [
            "Calm: routine news only.",
            "Mild: minor market chatter.",
            "Elevated: notable macro/ETF catalyst.",
            "Extreme: black-swan crisis or major hack.",
        ],
    },
    "hl_0": {
        "type": "noul",
        "instructions": "Is headline [H0] materially relevant to short-term price direction or volatility?",
    },
    "hl_1": {
        "type": "noul",
        "instructions": "Is headline [H1] materially relevant to short-term price direction or volatility?",
    },
    "hl_2": {
        "type": "noul",
        "instructions": "Is headline [H2] materially relevant to short-term price direction or volatility?",
    },
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", default=os.environ.get("GEMINI_DECISIONS_ENDPOINT", DEFAULT_ENDPOINT))
    p.add_argument("--api-key", default=os.environ.get("GEMINI_DECISIONS_API_KEY", ""))
    p.add_argument("--model", default="gemini-decision-1")
    p.add_argument("--bearer", action="store_true", help="Send Authorization: Bearer instead of x-goog-api-key")
    args = p.parse_args()

    if not args.api_key:
        raise SystemExit("Set $env:GEMINI_DECISIONS_API_KEY or pass --api-key")

    headers = {"Content-Type": "application/json"}
    if args.bearer:
        headers["Authorization"] = f"Bearer {args.api_key}"
    else:
        headers["x-goog-api-key"] = args.api_key

    payload = {
        "model": args.model,
        "input": SAMPLE_INPUT,
        "questions": QUESTIONS,
    }

    print(f"POST {args.endpoint} (model={args.model})...")
    t0 = time.perf_counter()
    resp = requests.post(args.endpoint, headers=headers, json=payload, timeout=20)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    print(f"Status : {resp.status_code} ({elapsed_ms:.0f} ms)")
    if resp.status_code != 200:
        print("Error body:\n", resp.text)
        raise SystemExit(1)

    data = resp.json()
    print("\n--- RAW RESPONSE ---")
    print(json.dumps(data, indent=2))

    print("\n--- PARSED SUMMARY ---")
    for key, ans in data.get("answers", {}).items():
        qtype = ans.get("type")
        val = ans.get(qtype)
        conf = ans.get("confidence")
        print(f"  {key:<16} | {qtype:<6} | value={val} | conf={conf}")


if __name__ == "__main__":
    main()