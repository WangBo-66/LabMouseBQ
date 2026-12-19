#!/usr/bin/env python3
"""Back up and register the three SCAPE modules, then smoke-test or roll back."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

MARKER = '# SCAPE_POSE_MODULES_V1'


def patch_tasks(source):
    if MARKER in source:
        # Idempotence: don't duplicate an existing patch.
        if 'if m is SPDConv:' not in source or 'from .modules.scape_blocks import' not in source:
            raise ValueError('Incomplete old SCAPE patch; restore tasks.py from backup first')
        return source
    tree = ast.parse(source)
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'parse_model']
    if len(functions) != 1:
        raise ValueError('Cannot uniquely locate parse_model')
    fn = functions[0]
    branches = [n for n in ast.walk(fn) if isinstance(n, ast.If)
                and ast.unparse(n.test) == 'm in base_modules']
    if len(branches) != 1:
        raise ValueError('Unsupported parse_model layout; no files changed')
    imports = [n for n in tree.body if isinstance(n, ast.ImportFrom)
               and n.module == 'ultralytics.nn.modules']
    if len(imports) != 1:
        raise ValueError('Cannot locate the standard modules import')
    lines = source.splitlines(keepends=True)
    node = branches[0]
    indent = ' ' * node.col_offset
    # A dedicated branch scales SPD's output channels; CARAFE/EMA preserve channels.
    block = '''if m is SPDConv:
    if not isinstance(f, int) or n != 1:
        raise ValueError('SPDConv expects a single source and repeats=1')
    c1, c2 = ch[f], args[0]
    c2 = make_divisible(min(c2, max_channels) * width, 8)
    args = [c1, c2, *args[1:]]
elif m in (CARAFE, EMA):
    if not isinstance(f, int) or n != 1:
        raise ValueError('CARAFE/EMA expect a single source and repeats=1')
    c2 = ch[f]
    args = [c2, *args]
elif m in base_modules:
'''
    replacement = ''.join(indent + line + '\n' for line in block.splitlines())
    original_line = lines[node.lineno - 1]
    if original_line.strip() != 'if m in base_modules:':
        raise ValueError('Unexpected base_modules branch; no files changed')
    lines[node.lineno - 1] = replacement
    # This import precedes parse_model, so earlier source offsets are still valid.
    lines.insert(imports[0].end_lineno, '\n' + MARKER + '\nfrom .modules.scape_blocks import SPDConv, CARAFE, EMA\n')
    result = ''.join(lines)
    ast.parse(result)
    return result


def main(args):
    root = args.root.resolve()
    package = root / 'YOLO/ultralytics'
    tasks = package / 'nn/tasks.py'
    init = package / 'nn/modules/__init__.py'
    blocks = package / 'nn/modules/scape_blocks.py'
    here = Path(__file__).resolve().parent
    if not (root / 'SCAPE-Pose.yaml').is_file():
        raise FileNotFoundError(root / 'SCAPE-Pose.yaml')
    if not tasks.is_file() or not init.is_file():
        raise FileNotFoundError('Expected ROOT/YOLO/ultralytics source checkout')
    # Prevent patching while this queue is running.
    import fcntl
    lockfile = root / 'pose_benchmark_selected_s_200ep/queue.lock'
    handle = None
    if lockfile.parent.exists():
        handle = lockfile.open('a')
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('The benchmark queue is running. Wait for it to finish before installing.')
    new_tasks = patch_tasks(tasks.read_text())
    init_source = init.read_text()
    new_init = init_source
    if MARKER not in init_source:
        new_init += '\n\n' + MARKER + '\nfrom .scape_blocks import SPDConv, CARAFE, EMA\n'
    source_blocks = (here / 'scape_blocks.py').read_text()
    candidates = {tasks: new_tasks, init: new_init, blocks: source_blocks}
    for p, content in candidates.items():
        compile(content, str(p), 'exec')
    backup = root / 'scape_module_backups' / time.strftime('%Y%m%d_%H%M%S')
    backup.mkdir(parents=True, exist_ok=False)
    manifest = []
    for p in candidates:
        exists = p.is_file()
        entry = dict(path=str(p), existed=exists)
        if exists:
            target = backup / p.relative_to(package)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)
            entry['backup'] = str(target)
        manifest.append(entry)
    (backup / 'restore_manifest.json').write_text(json.dumps(manifest, indent=2))
    print('Backup:', backup, flush=True)
    try:
        for p, content in candidates.items():
            p.write_text(content)
        print('Installed SPDConv/CARAFE/EMA and parser channel handling.', flush=True)
        with (backup / 'smoke.log').open('w') as log:
            child = subprocess.Popen([sys.executable, '-u', str(here / 'check_scape.py'),
                                      '--root', str(root)], stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True)
            try:
                for line in child.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                code = child.wait()
            except BaseException:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
                raise
        if code:
            raise RuntimeError(f'Smoke checks failed (exit={code}); see {backup / "smoke.log"}')
        (backup / 'installed_sha256.json').write_text(json.dumps(
            {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in candidates}, indent=2))
    except BaseException:
        for entry in manifest:
            p = Path(entry['path'])
            if entry['existed']:
                shutil.copy2(entry['backup'], p)
            else:
                p.unlink(missing_ok=True)
        print('RESTORED original source files. Checks failed; do not restart training yet.', flush=True)
        raise
    print('SCAPE_INSTALL_OK: now rerun the unchanged queue with --retry-failed', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('/home/bwang/SCAPE-Pose'))
    main(p.parse_args())
