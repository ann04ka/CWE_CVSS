"""Measure POST /v1/predict on a running local service."""

import argparse
import http.client
import json
import math
import platform
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

DESCRIPTIONS = (
    "A local user can cause the application to stop when it opens a malformed project file.",
    "The application accepts a session cookie after the user logs out. It can expose account "
    "information if another person obtains the cookie. Administrators can revoke active sessions "
    "in the account settings.",
    "The reporting module exposes a private report to a signed-in user from another workspace. "
    "The report contains internal project names and status updates. Access requires an existing "
    "account and the report identifier. The problem affects the report preview and download views.",
    "The configuration service can return another tenant's display settings. "
    + "The affected component runs inside a workspace and reads saved preferences. " * 12,
)


def requests_for(client, count, clients, port, timeout, start):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    sample = []
    start.wait()
    try:
        for index in range(client, count, clients):
            body = json.dumps({"description": DESCRIPTIONS[index % len(DESCRIPTIONS)]})
            before = perf_counter()
            try:
                connection.request(
                    "POST", "/v1/predict", body, {"Content-Type": "application/json"}
                )
                response = connection.getresponse()
                response.read()
                status = str(response.status)
            except (OSError, http.client.HTTPException):
                connection.close()
                status = "transport_error"
            sample.append((status, (perf_counter() - before) * 1000))
    finally:
        connection.close()
    return sample


def run(count, clients, port, timeout):
    start = Event()
    with ThreadPoolExecutor(max_workers=clients) as pool:
        futures = [
            pool.submit(requests_for, client, count, clients, port, timeout, start)
            for client in range(clients)
        ]
        before = perf_counter()
        start.set()
        samples = [sample for future in futures for sample in future.result()]
        seconds = perf_counter() - before
    return samples, seconds


def percentile(sorted_samples, proportion):
    if not sorted_samples:
        return None
    return round(sorted_samples[math.ceil(proportion * len(sorted_samples)) - 1], 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--requests", type=int, default=120)
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--timeout", type=float, default=10)
    parser.add_argument("--server-pid", type=int, help="sample server RSS using psutil")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (
        args.warmup < 1
        or args.timeout <= 0
        or any(not 1 <= c <= args.requests for c in args.clients)
    ):
        parser.error("require positive warmup and timeout, and 1 <= clients <= requests")

    with_health = http.client.HTTPConnection("127.0.0.1", args.port, timeout=args.timeout)
    try:
        with_health.request("GET", "/healthz")
        response = with_health.getresponse()
        health = json.load(response)
        if response.status != 200 or health.get("status") != "ready":
            parser.error("server is not ready")
    finally:
        with_health.close()

    memory_mib = []
    stop = Event()
    sampler = None
    if args.server_pid is not None:
        import psutil

        process = psutil.Process(args.server_pid)

        def sample_memory():
            while not stop.is_set():
                memory_mib.append(process.memory_info().rss / 1024**2)
                stop.wait(0.1)

        sampler = Thread(target=sample_memory)
        sampler.start()

    try:
        warmed, _ = run(args.warmup, 1, args.port, args.timeout)
        if any(status != "200" for status, _ in warmed):
            raise SystemExit("Warmup requests failed")
        scenarios = []
        for clients in args.clients:
            samples, seconds = run(args.requests, clients, args.port, args.timeout)
            latencies = sorted(ms for status, ms in samples if status == "200")
            scenarios.append(
                {
                    "clients": clients,
                    "requests": len(samples),
                    "statuses": dict(sorted(Counter(status for status, _ in samples).items())),
                    "seconds": round(seconds, 3),
                    "ok_rps": round(len(latencies) / seconds, 2),
                    "p50_ms": percentile(latencies, 0.50),
                    "p95_ms": percentile(latencies, 0.95),
                }
            )
    finally:
        stop.set()
        if sampler is not None:
            sampler.join()

    report = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "service": health,
        "warmup": args.warmup,
        "description_lengths": [len(text) for text in DESCRIPTIONS],
        "max_sampled_rss_mib": round(max(memory_mib), 1) if memory_mib else None,
        "scenarios": scenarios,
    }
    output = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
