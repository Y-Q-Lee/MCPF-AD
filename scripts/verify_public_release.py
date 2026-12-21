"""Standard-library-only inventory, AST and JSON checks; never import research code."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    entries = (ROOT/'CHECKSUMS.sha256').read_text(encoding='utf-8').splitlines()
    seen=set()
    for entry in entries:
        expected, name = entry.split('  ',1)
        p = (ROOT/name).resolve()
        if not p.is_relative_to(ROOT) or name in seen:
            raise ValueError('Invalid or duplicate inventory path: '+name)
        seen.add(name)
        if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError('Changed release file: '+name)
        if p.suffix == '.py':
            ast.parse(p.read_text(encoding='utf-8-sig'),filename=name)
        elif p.suffix == '.json':
            json.loads(p.read_text(encoding='utf-8-sig'))
    actual={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file() and
            p.name!='CHECKSUMS.sha256' and '__pycache__' not in p.parts and p.suffix!='.pyc'}
    # Nested checksum files have their own integrity entry in the outer inventory.
    actual.update(p.relative_to(ROOT).as_posix() for p in ROOT.rglob('CHECKSUMS.sha256') if p.parent != ROOT)
    if seen != actual:
        raise ValueError(f'Unlisted or missing files: {sorted(seen ^ actual)}')
    print(f'STATIC VERIFIED: {len(entries)} files; SHA256, Python AST, JSON. No model or experiment was executed.')


if __name__ == '__main__':
    main()
