"""Read-only PR checks and offline diagnostics. No credentials or network access."""
import argparse
import ast
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
VERIFY = ROOT / ".agents/skills/verify-skypointing/scripts/verify.py"
CASES = VERIFY.with_name("cases.json").relative_to(ROOT).as_posix()


def git(*args):
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-C", ROOT, *args],
        stderr=subprocess.DEVNULL, timeout=30
    )


def report(title, lines):
    text = "### " + title + "\n\n" + "".join("- " + x + "\n" for x in lines)
    print(text, flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf8") as dest:
            dest.write(text + "\n")


def safe(value):
    return re.sub(r"[^a-zA-Z0-9_.:/\[\] -]", "_", value)[:160]


def metrics(tree):
    """Track checks per test, including unittest assertions and skip decorators."""
    result = {}
    def visit(nodes, prefix=""):
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                visit(node.body, prefix + node.name + ".")
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or not node.name.startswith("test"):
                continue
            calls = Counter()
            for part in ast.walk(node):
                if isinstance(part, ast.Assert):
                    calls["assertions"] += 1
                    if isinstance(part.test, ast.Constant) and bool(part.test.value):
                        calls["constant"] += 1
                if isinstance(part, (ast.Call, ast.Attribute, ast.Name)):
                    if isinstance(part, ast.Call):
                        target = part.func
                        name = getattr(target, "attr", getattr(target, "id", ""))
                        if name.startswith("assert") or name in {"raises", "fail"}:
                            calls["assertions"] += 1
                    elif getattr(part, "attr", getattr(part, "id", "")) in {
                        "skip", "skipif", "skipIf", "skipUnless", "skipTest", "xfail", "expectedFailure"
                    }:
                        calls["skip"] += 1
            result[prefix + node.name] = calls
    visit(tree.body)
    return result


def review(base):
    if not re.fullmatch("[0-9a-f]{40}", base):
        raise ValueError("missing comparison commit")
    git("rev-parse", "--verify", base + "^{commit}")
    paths = git("diff", "--name-only", "--no-renames", "-z", base, "HEAD", "--").decode().split("\0")[:-1]
    tracked = set(git("ls-tree", "-r", "--name-only", "-z", base).decode().split("\0"))
    current = set(git("ls-tree", "-r", "--name-only", "-z", "HEAD").decode().split("\0"))
    issues = []
    stats = Counter()
    for path in paths:
        if path == CASES and path in tracked:
            def nodes(ref):
                data = json.loads(git("show", ref + ":" + CASES))
                return {n for group in data.values() for n in group}
            if path not in current or nodes(base) - nodes("HEAD"):
                issues.append("Previously approved test IDs removed")
        if not path.endswith(".py"):
            continue
        stats["Python files"] += 1
        raw = git("show", "HEAD:" + path) if path in current else b""
        try:
            compile(raw, path, "exec")
        except (SyntaxError, ValueError) as exc:
            issues.append(f"{safe(path)}:{getattr(exc, 'lineno', 0)} syntax error")
            continue
        if not path.startswith("tests/"):
            continue
        old = metrics(ast.parse(git("show", base + ":" + path))) if path in tracked else {}
        new = metrics(ast.parse(raw))
        for case in old.keys() | new.keys():
            prior = old.get(case, Counter())
            now = new.get(case, Counter())
            label = safe(path + ":" + case)
            if case not in new:
                issues.append(label + " removed or renamed test")
            elif now["assertions"] < prior["assertions"]:
                issues.append(label + " fewer assertions")
            if now["constant"] > prior["constant"]:
                issues.append(label + " unconditional assertion")
            if now["skip"] > prior["skip"]:
                issues.append(label + " new skip or xfail marker")
    report("Change review", [
        f"Compared {base[:12]} to {git('rev-parse','HEAD').decode().strip()[:12]}",
        f"Changed paths {len(paths)}, Python files {stats['Python files']}, findings {len(issues)}",
        "Scope: Python syntax, test removal, assertion counts, constant assertions, skip markers and approved IDs.",
        *sorted(issues)[:15]])
    return int(bool(issues))


def verify(group, strict=True):
    args = [sys.executable, "-B", VERIFY, group]
    if strict:
        args.append("--require-clean")
    work = ROOT / "work"
    prior = set(work.glob("offline-*"))
    run = subprocess.run(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=240)
    created = set(work.glob("offline-*")) - prior
    if len(created) != 1:
        raise ValueError("no unique fresh evidence")
    folder = created.pop()
    if not folder.resolve().is_relative_to(ROOT) or not (folder/"summary.json").is_file():
        raise ValueError("missing fresh summary")
    data = json.loads((folder/"summary.json").read_text(encoding="utf8"))
    sha = git("rev-parse", "HEAD").decode().strip()
    if data.get("head") != sha or data.get("group") != group:
        raise ValueError("evidence revision or scope mismatch")
    xml = folder/"results.xml"
    cases = list(ET.parse(xml).iter("testcase")) if xml.is_file() else []
    bad = []
    for case in cases:
        for category in ("failure", "error", "skipped"):
            if case.find(category) is not None:
                bad.append(category + " " + safe(case.get("classname","") + "." + case.get("name","").split("[")[0]))
    success = (not run.returncode and data.get("passed") and data.get("matched")
               and data.get("pytest_exit") == 0 and not bad and bool(cases)
               and len(cases) == data.get("expected") == data.get("reported")
               and (not strict or data.get("checkpoint_ready")))
    if success:
        state = "PASS"
    elif not data.get("tests_ran"):
        state = "Preflight blocked: inspect manifest, checkout and environment"
    elif not data.get("matched"):
        state = "Collection mismatch: inspect test IDs and dependencies"
    elif bad:
        state = "Regression or skipped test: reproduce locally before editing"
    else:
        state = "Runner or evidence failure: inspect locally"
    report("Offline verification", [
        f"{state} / {group} / {sha[:12]}",
        f"Expected {data.get('expected','unknown')}, reported {len(cases)}, failed or skipped {len(bad)}, exit {run.returncode}",
        "Software tests only. No receiver or antenna verification.", *bad[:12]])
    if not os.environ.get("GITHUB_ACTIONS"):
        print("Evidence:", folder)
    return 0 if success else run.returncode or 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["review", "verify"])
    parser.add_argument("--group", default="all", choices=["all","coverage","line","baseline","sky","hi","radio"])
    parser.add_argument("--local-dirty", action="store_true", help="isolated local reproduction only")
    args = parser.parse_args()
    if args.local_dirty and os.environ.get("GITHUB_ACTIONS"):
        parser.error("CI requires clean checkout")
    try:
        if args.action == "review":
            rc = review(os.environ.get("SKY_REVIEW_BASE") or git("rev-parse", "HEAD^1").decode().strip())
        else:
            rc = verify(args.group, not args.local_dirty)
    except (ValueError, OSError, SyntaxError, KeyError, TypeError, ET.ParseError, subprocess.SubprocessError) as err:
        report("Verification blocked", [type(err).__name__ + " - missing or invalid evidence, environment or revision"])
        rc = 2
    sys.exit(rc)
