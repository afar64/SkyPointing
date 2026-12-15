"""Static discovery plus a pytest plug-in. Never import out-of-scope modules."""
import ast
import collections
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def unique(pairs):
    data = {}
    for k, v in pairs:
        if k in data:
            raise ValueError('duplicate JSON key: ' + k)
        data[k] = v
    return data


def discover(root):
    found = set()
    for file in (root / 'tests').rglob('*.py'):
        if not (file.name.startswith('test') or file.name.endswith('_test.py') or file.name == 'conftest.py'):
            continue
        if not file.resolve().is_relative_to(root) or file.is_symlink():
            raise ValueError('external test link: ' + file.name)
        rel = file.relative_to(root).as_posix()
        found.add(rel)
        for n in ast.parse(file.read_bytes(), filename=rel).body:
            methods = n.body if isinstance(n, ast.ClassDef) else [n]
            for fn in methods:
                if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) and fn.name.startswith('test'):
                    node = rel + '::' + (n.name + '::' if n is not fn else '') + fn.name
                    if node in found:
                        raise ValueError('duplicate test definition: ' + node)
                    found.add(node)
    return found


def check():
    groups = json.loads((HERE/'cases.json').read_text(encoding='utf8'), object_pairs_hook=unique)
    policy = json.loads((HERE/'scope.json').read_text(encoding='utf8'), object_pairs_hook=unique)
    sizes = {'baseline':4, 'coverage':2, 'line':6, 'sky':55}
    if policy['radio']:
        sizes['radio'] = 6
    if set(groups) != set(sizes):
        raise ValueError('unexpected or missing group; review scope.json')
    if any((ROOT/f).is_file() != policy['radio'] for f in ('src/radio_source_panel.py','tests/test_radio_sources.py')):
        raise ValueError('radio module/test/profile mismatch')
    nodes = []
    for key, size in sizes.items():
        if not isinstance(groups[key], list) or len(groups[key]) != size:
            raise ValueError(f'{key}: expected {size} approved cases')
        nodes.extend(groups[key])
    if len(set(nodes)) != len(nodes):
        raise ValueError('duplicate test ID')
    allowed = {n.split('[',1)[0] for n in nodes}
    excluded = set(policy['outside'])
    if allowed & excluded:
        raise ValueError('unreviewed expansion into excluded tests')
    expected = allowed | excluded | set(policy['files'])
    actual = discover(ROOT)
    if expected != actual:
        raise ValueError(f'test inventory drift: new/unclassified={sorted(actual-expected)[:8]}, missing={sorted(expected-actual)[:8]}')
    if (ROOT/'conftest.py').exists():
        raise ValueError('review new root conftest.py')
    return groups, len(excluded)


def pytest_collection_finish(session):
    # Execute only the approved parameter instances, including full class names.
    import pytest
    plan = json.loads(Path(os.environ['SKY_TEST_PLAN']).read_text(encoding='utf8'))
    observed = collections.Counter(item.nodeid for item in session.items)
    outside = set(plan['exclude'])
    for name in list(observed):
        if name.split('[',1)[0] in outside:
            del observed[name]
    expected = collections.Counter(plan['selected'])
    if observed != expected:
        pytest.exit(f'collection mismatch: extra={list((observed-expected).elements())[:5]}, missing={list((expected-observed).elements())[:5]}', returncode=3)
    session.items[:] = [x for x in session.items if x.nodeid in expected]
    session.testscollected = len(session.items)
