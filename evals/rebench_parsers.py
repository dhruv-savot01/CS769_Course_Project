"""Log parsers and test-name normalization copied from SWE-rebench-V2 (github.com/SWE-rebench/SWE-rebench-V2,
commit c71902a, MIT License, Copyright (c) 2026 SWE-rebench), so grading matches theirs exactly.

Only the parsers our validation tasks use are copied, unchanged. Add more from the same commit as tasks need them.
"""
import re
from enum import Enum


class TestStatus(str, Enum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"
    ERROR = "ERROR"


# From scripts/eval.py.
_TIMING_NORMALIZE_RES = [
    re.compile(r"\s*\[\s*\d+(?:\.\d+)?\s*(?:ms|s)\s*\]\s*$", re.IGNORECASE),
    re.compile(r"\s+in\s+\d+(?:\.\d+)?\s+(?:msec|sec)\b", re.IGNORECASE),
    re.compile(r"\s*\(\s*\d+(?:\.\d+)?\s*(?:ms|s)\s*\)\s*$", re.IGNORECASE),
]


def normalize_test_name(name: str) -> str:
    """Strip known timing suffixes/infix patterns from a test name."""
    for pattern in _TIMING_NORMALIZE_RES:
        name = pattern.sub("", name)
    return name.strip()


# From lib/agent/log_parsers.py.
def parse_log_jq(log: str) -> dict[str, str]:
    """
    Args:
        log (str): log content
    Returns:
        dict: test case to test status mapping
    """
    test_status_map = {}

    pattern = r"^\s*(PASS|FAIL):\s(.+)$"

    for line in log.split("\n"):
        match = re.match(pattern, line.strip())
        if match:
            status, test_name = match.groups()
            if status == "PASS":
                test_status_map[test_name] = TestStatus.PASSED.value
            elif status == "FAIL":
                test_status_map[test_name] = TestStatus.FAILED.value
    return test_status_map


def parse_log_phpunit(log: str) -> dict[str, str]:
    """
    Parser for phpunit logs with the --testdox option.
    Args:
        log (str): log content
        test_spec (TestSpec): test spec (unused)
    Returns:
        dict: test case to test status mapping
    """
    test_status_map = {}
    suite = None

    suite_pattern = r"^(\w.+) \(.+\)$"
    test_pattern = r"^\s*([✔✘↩])\s*(.*)$"
    # Strip trailing timing suffixes like "[1.34 ms]" or "[123 ms]" from test names.
    # PHPUnit --testdox appends these brackets when --display-incomplete or timing is enabled.
    _timing_suffix_re = re.compile(r"\s*\[\s*\d+(?:\.\d+)?\s*(?:ms|s)\s*\]\s*$", re.IGNORECASE)

    for line in log.split("\n"):
        suite_match = re.match(suite_pattern, line)
        if suite_match:
            suite = suite_match.groups()[0]
            continue

        test_match = re.match(test_pattern, line)
        if test_match:
            status, test_name = test_match.groups()
            # Remove timing suffix before building the key
            test_name = _timing_suffix_re.sub("", test_name).strip()
            full_test_name = f"{suite} > {test_name}"

            if status == "✔":
                test_status_map[full_test_name] = TestStatus.PASSED.value
            elif status == "✘":
                test_status_map[full_test_name] = TestStatus.FAILED.value
            elif status == "↩":
                test_status_map[full_test_name] = TestStatus.SKIPPED.value

    return test_status_map


def parse_log_cpp_v3(log: str) -> dict[str, str]:
    """Parse C++/googletest-like output and return {test_name: status}.

    This function targets log snippets like the sample in the notebook where lines
    look like:
      "[12/414] File: Save and load black gray-scale jpeg image... OK"
      "[39/414] image_function::GetThreshold (form 1)... OK"
      "[123/414] SomeTest::TestName... FAILED"

    Also handles Botan test runner group-summary lines:
      "AES-128 ran 17370 tests in 34.33 msec all ok"
      "ChaCha ran 2048 tests in 12.1 msec 3 tests failed"

    Rules implemented:
      - Lines ending with "... OK" or "... OK" indicate PASSED.
      - Lines ending with "... FAILED" or containing "FAIL" indicate FAILED.
      - Lines containing "SKIPPED" indicate SKIPPED.
      - The parser extracts the human-friendly test name found after the optional prefix
        like "[12/414]" and before the ellipsis '...'. If there is a parenthesized
        suffix like "(form 1)", it will be included in the test name.
      - Botan summary lines: timing is stripped from the key so that the key matches
        the normalised form used in the evaluation dataset.

    Returns:
      dict mapping extracted test name to one of: 'PASSED','FAILED','SKIPPED','ERROR'.
    """
    results: dict[str, str] = {}

    # Botan group-summary: "NAME ran N tests in X.XX msec all ok"
    # or "NAME ran N tests in X.XX msec N tests failed"
    _botan_re = re.compile(
        r"^(.*?)\s+ran\s+(\d+)\s+tests\s+in\s+[\d.]+\s+(?:msec|sec)\s+(.+)$",
        re.IGNORECASE,
    )
    _botan_fail_re = re.compile(r"\bfailed\b", re.IGNORECASE)

    # Patterns
    # Example: [12/414] File: Save and load ... OK
    line_re = re.compile(r"^(?:\[[0-9]+/[0-9]+\]\s*)?(.*?)\s*\.\.\.\s*(\w+)$")
    # Fallback to detect failures or skips embedded differently
    failed_re = re.compile(r"\bFAILED\b|\bFAIL\b|\bFailure\b", re.IGNORECASE)
    skipped_re = re.compile(r"\bSKIPPED\b", re.IGNORECASE)
    passed_token_re = re.compile(r"\bOK\b|\bPASSED\b", re.IGNORECASE)

    for raw in log.splitlines():
        line = raw.strip()
        if not line:
            continue

        # Botan group-summary line — check before generic patterns.
        bm = _botan_re.match(line)
        if bm:
            name, count, tail = bm.group(1).strip(), bm.group(2), bm.group(3).strip()
            # Key without timing: "NAME ran N tests <tail>" (tail = "all ok" / "N tests failed")
            key = f"{name} ran {count} tests {tail}"
            if _botan_fail_re.search(tail):
                results[key] = TestStatus.FAILED.value
            else:
                results[key] = TestStatus.PASSED.value
            continue

        # Direct structured match: capture name before '... <STATUS>'
        m = line_re.match(line)
        if m:
            name = m.group(1).strip()
            status_token = m.group(2).upper()
            if skipped_re.search(status_token) or skipped_re.search(line):
                results[name] = TestStatus.SKIPPED.value
            elif failed_re.search(status_token) or failed_re.search(line):
                results[name] = TestStatus.FAILED.value
            elif passed_token_re.search(status_token) or passed_token_re.search(line):
                results[name] = TestStatus.PASSED.value
            else:
                results[name] = TestStatus.ERROR.value
            continue

        # If no structured '... STATUS' but contains keywords, try to extract a name
        if skipped_re.search(line):
            # try to take whole line as name
            results[line] = TestStatus.SKIPPED.value
            continue
        if failed_re.search(line):
            results[line] = TestStatus.FAILED.value
            continue
        if passed_token_re.search(line):
            results[line] = TestStatus.PASSED.value
            continue

    return results



# Also from lib/agent/log_parsers.py, for TypeScript tasks.
_JS_DURATION_SUFFIX_RE = re.compile(
    r"\s*(?:\(\s*)?\d+(?:\.\d+)?\s*(?:ms|s)\s*(?:\))?\s*$",
    re.IGNORECASE,
)



def _strip_js_duration_suffix(name: str) -> str:
    """Remove trailing timing information such as ``(53ms)`` from a test name."""

    return _JS_DURATION_SUFFIX_RE.sub("", name).strip()



def parse_log_js_4(log: str) -> dict[str, str]:
    """Parse JS test runner output and return {full_test_name: status}."""
    results: dict[str, str] = {}
    mult_sign = chr(0x00D7)
    pass_symbols = ("✔", "✓")
    fail_symbols = ("✘", "✖", mult_sign)
    skip_symbols = ("○", "◌", "◦", "⚪")
    skip_markers = ("(skipped)", "[skip]", "[skipped]", "[pending]", "[todo]")

    def normalize(name: str) -> str:
        return _strip_js_duration_suffix(name.strip())

    def strip_tag(payload: str) -> str:
        payload = payload.strip()
        if (payload.startswith("[") and "]: " in payload) or (
            payload.startswith("[") and "]:" in payload
        ):
            payload = payload.split("]:", 1)[1].strip()
        if payload.startswith(":"):
            payload = payload[1:].strip()
        return payload

    for raw in log.splitlines():
        line = raw.strip()
        if not line:
            continue

        symbol = line[0]
        payload = line[1:].strip() if len(line) > 1 else ""

        if symbol in pass_symbols:
            name = normalize(strip_tag(payload))
            if name:
                results.setdefault(name, TestStatus.PASSED.value)
            continue

        if symbol in fail_symbols:
            name = normalize(strip_tag(payload))
            if name:
                results[name] = TestStatus.FAILED.value
            continue

        if symbol in skip_symbols:
            name = normalize(strip_tag(payload))
            if name:
                results[name] = TestStatus.SKIPPED.value
            continue

        lower = line.lower()
        if any(marker in lower for marker in skip_markers):
            candidate = line
            for marker in skip_markers:
                candidate = candidate.replace(marker, "")
            name = normalize(candidate)
            if name:
                results[name] = TestStatus.SKIPPED.value

    return results

# Also from lib/agent/log_parsers.py, for Go and Rust training tasks.
def parse_log_gotest(log: str) -> dict[str, str]:
    """
    Parser for test logs generated with 'go test'

    Args:
        log (str): log content
        test_spec (TestSpec): test spec (unused)
    Returns:
        dict: test case to test status mapping
    """
    test_status_map = {}

    # Pattern to match test result lines
    pattern = r"^--- (PASS|FAIL|SKIP): (.+) \((.+)\)$"

    for line in log.split("\n"):
        match = re.match(pattern, line.strip())
        if match:
            status, test_name, _duration = match.groups()
            if status == "PASS":
                test_status_map[test_name] = TestStatus.PASSED.value
            elif status == "FAIL":
                test_status_map[test_name] = TestStatus.FAILED.value
            elif status == "SKIP":
                test_status_map[test_name] = TestStatus.SKIPPED.value

    return test_status_map



def parse_log_cargo(log: str) -> dict[str, str]:
    """
    Args:
        log (str): log content
    Returns:
        dict: test case to test status mapping
    """
    test_status_map = {}

    pattern = r"^test\s+(\S+)\s+\.\.\.\s+(\w+)$"

    for line in log.split("\n"):
        match = re.match(pattern, line.strip())
        if match:
            test_name, outcome = match.groups()
            if outcome == "ok":
                test_status_map[test_name] = TestStatus.PASSED.value
            elif outcome == "FAILED":
                test_status_map[test_name] = TestStatus.FAILED.value

    return test_status_map


NAME_TO_PARSER = {"parse_log_jq": parse_log_jq, "parse_log_phpunit": parse_log_phpunit, "parse_log_cpp_v3": parse_log_cpp_v3,
                  "parse_log_js_4": parse_log_js_4, "parse_log_gotest": parse_log_gotest, "parse_log_cargo": parse_log_cargo}
