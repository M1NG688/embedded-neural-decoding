"""Host-side float32 reference for the firmware SELFTEST lines (32x32, 64x17).
Only mirrors the generation/order; not an on-board result.
"""
import numpy as np

class RNG:
    def __init__(self): self.x = np.uint32(0x12345678)
    def next(self):
        x = self.x
        x = np.uint32(x ^ (x << np.uint32(13)))
        x = np.uint32(x ^ (x >> np.uint32(17)))
        x = np.uint32(x ^ (x << np.uint32(5)))
        self.x = x
        return x
    def randf(self):
        return np.float32(np.int32(self.next())) / np.float32(2147483648.0)

def make_spikes(rng, n, T, total):
    s = np.zeros(T*n, dtype=np.float32)
    if total <= 0: return s
    placed = 0; guard = 0
    while placed < total and guard < total*100+1000:
        guard += 1
        pos = int(rng.next() % np.uint32(T*n))
        if s[pos] == 0:
            s[pos] = np.float32(1); placed += 1
    return s

def checksum(a):
    s = np.float32(0)
    for v in a: s = np.float32(s + v)
    return s

def run(name, nin, nout, T, total):
    rng = RNG()
    w = np.array([rng.randf() for _ in range(nin*nout)], dtype=np.float32)
    x = np.array([rng.randf() for _ in range(4*nin)], dtype=np.float32)
    s = make_spikes(rng, nin, T, total)
    cnt = [int(np.count_nonzero(s[t*nin:(t+1)*nin])) for t in range(T)]
    acc = np.zeros(nout, dtype=np.float32)
    for t in range(T):
        for j in range(nin):
            sv = s[t*nin+j]
            for i in range(nout): acc[i] = np.float32(acc[i] + np.float32(w[j*nout+i] * sv))
    cd = checksum(acc)
    acc = np.zeros(nout, dtype=np.float32)
    for t in range(T):
        for j in range(nin):
            if s[t*nin+j] == 0: continue
            for i in range(nout): acc[i] = np.float32(acc[i] + w[j*nout+i])
    cs = checksum(acc)
    acc = np.zeros(nout, dtype=np.float32)
    for t in range(T):
        for k in range(cnt[t]):
            j = int(np.nonzero(s[t*nin:(t+1)*nin])[0][k])
            for i in range(nout): acc[i] = np.float32(acc[i] + w[j*nout+i])
    ci = checksum(acc)
    v = np.zeros(nout, dtype=np.float32); out = np.zeros(nout, dtype=np.float32)
    for t in range(T):
        cur = np.zeros(nout, dtype=np.float32)
        for j in range(nin):
            if s[t*nin+j] == 0: continue
            for i in range(nout): cur[i] = np.float32(cur[i] + w[j*nout+i])
        for i in range(nout):
            v[i] = np.float32(v[i] + cur[i])
            if v[i] >= 1:
                out[i] = np.float32(out[i] + 1); v[i] = np.float32(v[i] - 1)
    cp = checksum(out)
    # K-ANN 单次（T=1，真实输入 x）
    acc = np.zeros(nout, dtype=np.float32)
    for i in range(nout):
        a = np.float32(0)
        for j in range(nin): a = np.float32(a + np.float32(w[i*nin+j] * x[j]))
        acc[i] = a
    ca = checksum(acc)
    print(name, 'cnt', cnt, 'cd', repr(float(cd)), 'cs', repr(float(cs)), 'ci', repr(float(ci)), 'cp', repr(float(cp)), 'ca', repr(float(ca)))

run('R1_32x32', 32, 32, 2, 4)
run('R2_32x32', 32, 32, 2, 11)
run('R0_64x17', 64, 17, 1, 0)
