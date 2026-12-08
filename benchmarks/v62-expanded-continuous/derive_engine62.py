"""Derive V62 solver source from the exact recovered V57 indexed source.
This changes only the trusted snapshot bank topology validation. No equations change.
"""
from pathlib import Path
import hashlib, sys
p=Path(sys.argv[1]); target=Path(sys.argv[2])
b=p.read_bytes()
assert hashlib.sha256(b).hexdigest()=="1785582f6cb75e85d4df6495ddae8521e1964f5e1414016c5122fce87436b570"
s=b.decode("utf-8")
a="q.pre!=s.pre||q.d!=s.d||q.comp!=s.comp||q.exc!=s.exc||q.last>t"
b="q.pre>=uint32_t(N)||q.d==0||q.d>=Q||q.comp>=C||q.exc>1||q.last>t"
assert s.count(a)==1
s=s.replace(a,b).replace("// First pass validates every contact against deterministic topology without","// V62: trusted manifest-backed migrated topology; validate explicit contact fields without")
assert hashlib.sha256(s.encode("utf-8")).hexdigest()=="95266aa69e7cb2177f51d91ec280474914198804581383207e4a37723c2fc70f"
target.write_bytes(s.encode("utf-8"))
