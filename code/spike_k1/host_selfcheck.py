"""SPIKE-K1 主机参考：复现固件随机数/脉冲模式，校验三种累加与 IF。"""
import json
from pathlib import Path
import numpy as np
ROOT = Path(r"D:\EEG_fNIRS_Efficiency_Project")
OUT = ROOT / "results/SPIKE_K1_20261108"
N = 128
MAX_T = 4
SEED = 0x12345678
RATES = [0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 0.70, 1.00]


class Rng:
    def __init__(self, seed=SEED): self.s = seed & 0xFFFFFFFF

    def next(self):
        x = self.s
        x ^= (x << 13) & 0xFFFFFFFF; x ^= x >> 17; x ^= (x << 5) & 0xFFFFFFFF
        self.s = x & 0xFFFFFFFF
        return self.s

    def randf(self):
        v = np.uint32(self.next()).astype(np.int32).item()
        return np.float32(v / 2147483648.0)


def make_weights(rng):
    return np.array([rng.randf() for _ in range(N * N)], dtype=np.float32).reshape(N, N)


def make_spikes(rng, T, rate, pattern):
    total = int(np.rint(np.float32(rate) * N * T))
    s = np.zeros((T, N), dtype=np.float32)
    if total <= 0: return s
    if pattern == "uniform":
        placed, guard = 0, 0
        while placed < total and guard < total * 100 + 1000:
            guard += 1; pos = rng.next() % (T * N)
            t, j = divmod(pos, N)
            if s[t, j] == 0: s[t, j] = 1; placed += 1
    elif pattern == "burst":
        active = max(1, min(T, (total + N - 1) // N))
        placed, guard = 0, 0
        while placed < total and guard < total * 100 + 1000:
            guard += 1; pos = rng.next() % (active * N)
            t, j = divmod(pos, N)
            if s[t, j] == 0: s[t, j] = 1; placed += 1
    else:
        ncols = max(1, min(N, (total + T - 1) // T))
        used = []
        while len(used) < ncols:
            j = rng.next() % N
            if j not in used: used.append(j)
        left = total
        for j in used:
            for t in range(T):
                if left <= 0: break
                s[t, j] = 1; left -= 1
    return s


def kernels(w, s, idx):
    T = s.shape[0]
    dense = np.zeros(N, np.float32); skip = np.zeros(N, np.float32); idxa = np.zeros(N, np.float32)
    for t in range(T):
        for j in range(N):
            sv = s[t, j]
            for i in range(N):
                dense[i] = np.float32(dense[i] + np.float32(w[j, i] * sv))
            if sv != 0:
                for i in range(N):
                    skip[i] = np.float32(skip[i] + w[j, i])
        for j in idx[t]:
            for i in range(N):
                idxa[i] = np.float32(idxa[i] + w[j, i])
    return dense, skip, idxa


def if_ref(w, s, idx):
    v = np.zeros(N, np.float32); out = np.zeros(N, np.float32)
    for t in range(s.shape[0]):
        cur = np.zeros(N, np.float32)
        for j in idx[t]:
            for i in range(N):
                cur[i] = np.float32(cur[i] + w[j, i])
        for i in range(N):
            v[i] = np.float32(v[i] + cur[i])
            if v[i] >= 1.0:
                out[i] = np.float32(out[i] + 1.0); v[i] = np.float32(v[i] - 1.0)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = Rng(); w = make_weights(rng)
    # 固件在自检前先消耗 MAX_T*N 个 xreal 随机数，再生成 T=2/10%/uniform 自检脉冲
    for _ in range(MAX_T * N): rng.randf()
    s_test = make_spikes(rng, 2, .10, "uniform")
    idx_test = [np.flatnonzero(s_test[t] != 0) for t in range(2)]
    d0, sk0, ix0 = kernels(w, s_test, idx_test)
    ifv = if_ref(w, s_test, idx_test)
    data = {"weights": w, "s_selftest": s_test}
    max_ds = float(np.max(np.abs(d0 - sk0))); max_di = float(np.max(np.abs(d0 - ix0)))
    if_expected = ifv
    for T in (1, 2, 4):
        for pat in ("uniform", "burst", "samecol"):
            for rate in RATES:
                s = make_spikes(rng, T, rate, pat)
                idx = [np.flatnonzero(s[t] != 0) for t in range(T)]
                d, sk, ix = kernels(w, s, idx)
                max_ds = max(max_ds, float(np.max(np.abs(d - sk))))
                max_di = max(max_di, float(np.max(np.abs(d - ix))))
                data[f"s_{pat}_{rate}_{T}"] = s
                if T == 2 and pat == "uniform" and abs(rate - .1) < 1e-9:
                    if_expected = if_ref(w, s, idx)
    # 固件自检是 T=2、10% uniform；这里用同一组数据
    s = s_test
    idx = idx_test
    d, sk, ix = kernels(w, s, idx)
    ifv = if_ref(w, s, idx)
    obj = {"N": N, "seed": SEED,
           "dense_skip_max_abs": max_ds, "dense_idx_max_abs": max_di,
           "pass_1e-5": bool(max_ds <= 1e-5 and max_di <= 1e-5),
           "if_checksum": float(ifv.sum()), "if_vector": ifv.tolist(),
           "note": "固件 SELFTEST/IFVEC 使用同一种子、同一 T=2/10%/uniform 数据；逐元素比较 IFVEC。"}
    np.savez_compressed(OUT / "test_data.npz", **data)
    (OUT / "host_selftest.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: obj[k] for k in ("dense_skip_max_abs", "dense_idx_max_abs", "pass_1e-5", "if_checksum")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()