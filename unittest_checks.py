"""Compare public unittest cases by identity, including subtests and skips."""
import json
from collections import Counter


MARKER = "_QY_UNITTEST_RESULT_"

# The worker runs in a fresh interpreter. It must not import the agent package.
UNITTEST = r"""
import importlib.util, json, os, sys, unittest

class Report(unittest.TestResult):
    def __init__(self):
        super().__init__()
        self.cases = {}
        self.subtests = {}
        self.current = None
        self.counts = {}

    def key(self, test):
        name = str(test.id())
        n = self.counts[name] = self.counts.get(name, 0) + 1
        return name if n == 1 else name + " #" + str(n)

    def startTest(self, test):
        super().startTest(test)
        self.current = test
        self.parent_id = self.key(test)

    def stopTest(self, test):
        self.cases.setdefault(self.parent_id, ["error", "No test outcome"])
        self.current = None
        super().stopTest(test)

    def record(self, test, status, note=""):
        outcome = [status, str(note)[-220:]]
        if self.current is None:
            # setUpClass, tearDownClass and module fixtures can fail outside a test.
            self.cases[self.key(test)] = outcome
            return
        if test is not self.current:
            self.subtests[self.key(test)] = outcome
        order = ("passed", "xfailed", "skipped", "failed", "error")
        prior = self.cases.get(self.parent_id)
        if prior is None or order.index(status) > order.index(prior[0]):
            self.cases[self.parent_id] = outcome

    def addSuccess(self, test):
        super().addSuccess(test)
        self.record(test, "passed")

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.record(test, "skipped", reason)

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.record(test, "failed", self.failures[-1][1])

    def addError(self, test, err):
        super().addError(test, err)
        self.record(test, "error", self.errors[-1][1])

    def addExpectedFailure(self, test, err):
        super().addExpectedFailure(test, err)
        self.record(test, "xfailed")

    def addUnexpectedSuccess(self, test):
        super().addUnexpectedSuccess(test)
        self.record(test, "failed", "Unexpected success")

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is None:
            self.record(subtest, "passed")
        else:
            status = "failed" if issubclass(err[0], test.failureException) else "error"
            self.record(subtest, status, err[0].__name__ + ": " + str(err[1]))

def public_suite():
    # Keep normal discovery (including load_tests hooks) and supplement modules it missed.
    suite = unittest.defaultTestLoader.discover("tests" if os.path.isdir("tests") else ".")
    paths = globals().get('_qy_public_modules', ())
    if not paths:
        return suite
    root = os.path.realpath(".")
    loaded = {os.path.normcase(os.path.abspath(m.__file__)) for m in tuple(sys.modules.values())
              if isinstance(getattr(m, "__file__", None), str)}
    for rel in paths:
        filename = os.path.abspath(rel)
        if (os.path.normcase(filename) in loaded or os.path.realpath(filename) != filename or
                os.path.commonpath((root, filename)) != root or not os.path.isfile(filename)):
            continue
        folder = os.path.dirname(filename)
        pieces = [os.path.basename(filename)[:-3]]
        while folder != root and os.path.isfile(os.path.join(folder, "__init__.py")):
            pieces.insert(0, os.path.basename(folder))
            folder = os.path.dirname(folder)
        # Name standalone scripts by their full relative path to avoid same-basename collisions.
        name = ".".join(pieces) if len(pieces) > 1 else "_qy_test_" + rel.encode().hex()
        if name in sys.modules:
            raise ImportError("Conflicting public test module " + rel)
        old_path = sys.path[:]
        try:
            sys.path.insert(0, folder)
            spec = importlib.util.spec_from_file_location(name, filename)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            try:
                spec.loader.exec_module(module)
                extra = unittest.TestLoader().loadTestsFromModule(module, pattern="*_test.py")
            except (Exception, SystemExit) as exc:
                # Keep failures visible while preserving results from other imported modules.
                def fault(exc=exc):
                    raise exc
                fault.__name__ = "load_" + name
                extra = unittest.FunctionTestCase(fault)
            suite.addTest(extra)
            loaded.add(os.path.normcase(filename))
        finally:
            sys.path[:] = old_path
    return suite

suite = public_suite()
count = suite.countTestCases()
report = Report()
suite(report)
packet = dict(discovered=count, cases=report.cases, subtests=report.subtests)
print("\n_QY_UNITTEST_RESULT_" + json.dumps(packet, separators=(",", ":")))
raise SystemExit(3 if not count else (0 if report.wasSuccessful() else 1))
"""


def _cases(rows):
    if not isinstance(rows, dict):
        raise ValueError("Expected a case map")
    for name, result in rows.items():
        if (not name or not isinstance(result, list) or len(result) != 2
                or result[0] not in ("passed", "skipped", "xfailed", "failed", "error")
                or not isinstance(result[1], str)):
            raise ValueError("Invalid unittest outcome")
    return rows


def _lost(before, after):
    for name, (old, _) in before.items():
        now, note = after.get(name, ("missing", ""))
        if now == old or now == "passed":
            continue
        if old == "passed" or now in ("missing", "failed", "error"):
            yield f"{name} {old} -> {now} {note}".rstrip()
    for name, (now, note) in after.items():
        if name not in before and now in ("failed", "error"):
            yield f"{name} {now} {note}".rstrip()


class UnittestChecks:
    """Same state and return interface as public_checks.PublicChecks."""
    def __init__(self):
        self.original = None
        self.preserved = False

    def result(self, title, code, stdout, stderr):
        self.preserved = False
        baseline = title == "public-before"
        if baseline:
            self.original = None
        body, sep, raw = stdout.rpartition(MARKER)
        try:
            if not sep or code not in (0, 1, 3):
                raise ValueError()
            data = json.loads(raw)
            total = data["discovered"]
            cases = _cases(data["cases"])
            subs = _cases(data.get("subtests", {}))
            counts = Counter(row[0] for row in cases.values())
            failures = counts["error"] + counts["failed"]
            if (type(total) is not int or total < 0 or bool(total) != bool(cases)
                    or (code == 0 and not counts["skipped"] and len(cases) != total)
                    or (code == 0 and any(row[0] in ("failed", "error") for row in subs.values()))
                    or code != (3 if not total else (1 if failures else 0))):
                raise ValueError()
        except (ValueError, KeyError, TypeError, RecursionError):
            tail = ((body if sep else stdout) + "\n" + stderr).strip()[-1250:]
            return False, f"unittest unavailable or incomplete (exit {code})\n{tail}", dict(available=False, exit=code)

        available = counts["passed"] > 0
        lost = []
        if baseline and available:
            self.original = cases, subs
        elif self.original is not None:
            lost = list(_lost(self.original[0], cases)) + list(_lost(self.original[1], subs))
            self.preserved = available and not lost
        ok = available and code == 0 and not lost
        summary = f"DISCOVERED {total} unittest {dict(counts)}; subtests={len(subs)}; new regressions={len(lost)}"
        notes = lost[:4]
        if not notes and not ok:
            notes = [f"{name} {state} {msg}" for name, (state, msg) in cases.items()
                     if state in ("failed", "error")][:4]
            if not available:
                notes.insert(0, "No passing unittest cases.")
        return ok, "\n".join([summary, *notes])[:1600], dict(
            available=available, exit=code, discovered=total, counts=dict(counts),
            subtests=len(subs), regressions=lost[:8], preserved=None if baseline else self.preserved,
        )
