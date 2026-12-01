"""Read-only HTTP smoke checks for a running MP268 API.

Run from the repository root:
    python scripts/container_smoke_test.py
    python scripts/container_smoke_test.py --base-url http://127.0.0.1:9000
"""
import argparse
import json
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

EXPECTED_SERVICE = "MP268 Surat Fuel Sales Prediction Service"


def get_json(url, timeout):
    request = Request(url, headers={"Accept": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            status = response.status
            body = response.read().decode("utf-8")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Connection failed: {exc}") from exc
    try:
        return status, json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Endpoint did not return valid JSON") from exc


def check(label, url, timeout, validator):
    try:
        status, body = get_json(url, timeout)
        if validator(status, body):
            print(f"[PASS] {label}")
            return True
        print(f"[FAIL] {label}: unexpected response {status} {body!r}")
    except RuntimeError as exc:
        print(f"[FAIL] {label}: {exc}")
    return False


def main():
    parser = argparse.ArgumentParser(description="Smoke-test a running MP268 API.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=5.0)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be greater than zero")
    if not args.base_url.startswith(("http://", "https://")):
        parser.error("--base-url must start with http:// or https://")

    base_url = args.base_url.rstrip("/")
    print(f"MP268 API smoke test: {base_url}")
    root_ok = check(
        "Root endpoint identity and status",
        f"{base_url}/",
        args.timeout,
        lambda code, data: (
            code == 200 and isinstance(data, dict)
            and data.get("service") == EXPECTED_SERVICE
            and data.get("status") == "running"
            and isinstance(data.get("model_loaded"), bool)
        ),
    )
    health_ok = check(
        "Health endpoint",
        f"{base_url}/health",
        args.timeout,
        lambda code, data: code == 200 and data == {"status": "ok"},
    )
    passed = int(root_ok) + int(health_ok)
    print(f"Result: {passed}/2 checks passed")
    return 0 if passed == 2 else 1


if __name__ == "__main__":
    sys.exit(main())
