# Exact historical V50 API guard imported into V45
# Original source SHA-256: 0063a011109b8f0de7a2376f12c0e9c9291da15dc2a7e6265423b2bedbb60fdc
# Corrected source SHA-256: 4d2df5dcc843e670002de39c1f59776e316da74a4ba54fa4c88b92f13d866e42
from pathlib import Path
import hashlib
p = Path("engine/deep_v42.cpp")
s = p.read_bytes()
assert hashlib.sha256(s).hexdigest() == "0063a011109b8f0de7a2376f12c0e9c9291da15dc2a7e6265423b2bedbb60fdc"
old = b"||mode<0||mode>1)return -1;auto &p=flinks[l]"
new = b"||mode<0||mode>2)return -1;auto &p=flinks[l]"
assert s.count(old) == 1
out = s.replace(old, new)
assert hashlib.sha256(out).hexdigest() == "4d2df5dcc843e670002de39c1f59776e316da74a4ba54fa4c88b92f13d866e42"
Path("engine/deep_v55.cpp").write_bytes(out)
