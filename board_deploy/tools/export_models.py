"""把选定的上板路线导出成板上 C 代码，并生成核对用的“标准答案”。

上板路线（2026-10-28 用户确认：T1、T2 帕累托最优 → 等权平均最高 → 并列取更简单）：
  传统：A-E1-LDA、B-N1-LDA、C-E1-N3-DEC-LDA；深度：R1-A、R2-B、R1-C-DEC（R1-A 与 R1-B 概率平均）。

两种模式：
  fold：用正式运行中某一折的模型和该折测试试次。重算结果必须与正式结果表一致（第 1 层核对），用来证明板上流程与离线代码相同；
  full：用全员模型（train_full_models.py 的输出），这是真正部署的模型；输入取指定被试的试次，标准答案由项目代码算出。
两种模式都做第 2 层核对：BN 并入后用 numpy 按板上算法再算一遍，必须与 PyTorch 一致。第 3 层（板上与标准答案比对）由 bci_deploy.py check 完成。
"""
import argparse  # 命令行参数
import csv  # 读取逐试次结果表
import json  # 读写 JSON
import os  # 路径
import sys  # 导入项目代码
import numpy as np  # 数值计算

HERE = os.path.dirname(os.path.abspath(__file__))  # 本文件所在目录
DEPLOY = os.path.dirname(HERE)  # board_deploy 目录
ROOT = os.path.dirname(DEPLOY)  # 项目根目录
sys.path.insert(0, os.path.join(ROOT, "code"))  # 让 mlpipe、dlpipe 可以导入

# 传统路线：编号 → 各头（头名、特征字段）。决策融合时 EEG 头在前
ML_ROUTES = {"A-E1-LDA": [("single", "E1")], "B-N1-LDA": [("single", "N1")],
             "C-E1-N3-DEC-LDA": [("eeg", "E1"), ("nirs", "N3")]}
ML_NEED = {"A-E1-LDA": "eeg", "B-N1-LDA": "nirs", "C-E1-N3-DEC-LDA": "both"}  # 接受条件
# 深度路线：编号 → 组成它的单路结构（决策融合时 EEG 在前）
DL_ROUTES = {"R1-A": ["R1-A"], "R2-B": ["R2-B"], "R1-C-DEC": ["R1-A", "R1-B"]}
DL_INPUT = {"R1-A": "eeg", "R1-B": "nirs", "R2-B": "nirs"}  # 单路结构的输入类型


def load_local_config():
    """读取本机配置（不进开源仓库）；没有时用默认的相对位置。"""
    cfg = {"ml_run": os.path.join(ROOT, "results", "ABC_正式_20261014_01"),  # 第一阶段正式结果
           "dl_run": os.path.join(ROOT, "results", "DL_正式_R1R2_20261016_01"),  # 第二阶段正式结果
           "full_run": os.path.join(ROOT, "results", "上板全员模型_20261028"),  # 全员模型
           "data_root": None}  # 原始数据位置；None 表示用冻结参数里的位置
    path = os.path.join(DEPLOY, "local_config.json")  # 本机配置文件
    if os.path.exists(path):  # 有就读
        with open(path, encoding="utf-8") as f:
            cfg.update({k: v for k, v in json.load(f).items() if v})  # 只覆盖给了值的项
    return cfg  # 返回


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)  # 读取


def read_trials(path, task, outer_fold):
    """读取逐试次结果表中某任务、某外层折、被接受的试次。"""
    with open(path, encoding="utf-8-sig") as f:  # 表头带 BOM
        rows = [r for r in csv.DictReader(f)
                if r["task"] == task and int(r["outer_fold"]) == outer_fold and r["accepted"] == "1"]  # 筛选
    if not rows:
        raise RuntimeError(f"{path} 中没有 {task} 第 {outer_fold} 折的被接受试次")  # 停止
    return rows  # 返回


def key_of(r):
    return int(r["subject"]), int(r["original_session"]), int(r["trial_ordinal"])  # 逐试次结果表中的身份


# ---------------------------------------------------------------- BN 并入卷积与 numpy 镜像
def bn_affine(bn):
    """BN 推理形式 y = g·x + h 的 g、h（双精度）。"""
    g = (bn.weight / (bn.running_var + bn.eps).sqrt()).detach().double().numpy()  # 缩放
    h = bn.bias.detach().double().numpy() - bn.running_mean.detach().double().numpy() * g  # 平移
    return g, h  # 返回


def npd(t):
    return t.detach().double().numpy()  # 张量转双精度数组


def ksize(m):
    k = m.kernel_size  # 池化核
    return k[1] if isinstance(k, tuple) else k  # 取时间方向


def fold_eegnet(br, T):
    """EEGNet 骨架：三个 BN 并入卷积，返回与 bci_branch_t 对应的参数。"""
    F1, kt = br.temporal[0].conv.weight.shape[0], br.temporal[0].conv.weight.shape[-1]  # 时间滤波器数、核长
    wt = npd(br.temporal[0].conv.weight).reshape(F1, kt)  # 原始时间核
    g1, h1 = bn_affine(br.temporal[1])  # BN1
    w2 = npd(br.spatial.weight)  # 深度空间卷积 (F1·D, 1, rows, 1)
    C, rows = w2.shape[0], w2.shape[2]  # 输出通道数、行数
    D = C // F1  # 深度倍数
    w2 = w2.reshape(C, rows)
    g2, h2 = bn_affine(br.block1[0])  # BN2
    grp = np.arange(C) // D  # 每个输出通道属于哪个时间滤波器
    ws = (g2 * g1[grp])[:, None] * w2  # 空间权重并入 BN1、BN2 的缩放
    bs = g2 * h1[grp] * w2.sum(axis=1) + h2  # BN1 的平移经空间卷积求和，再经 BN2
    wd = npd(br.separable[1].weight)  # 可分离卷积的深度部分 (C, 1, 1, ksep)
    ksep = wd.shape[-1]
    wpt = npd(br.separable[2].weight)  # 逐点卷积 (F2, C, 1, 1)
    F2 = wpt.shape[0]
    g3, h3 = bn_affine(br.separable[3])  # BN3
    return {"type": 1, "rows": rows, "T": T, "F1": F1, "D": D, "F2": F2, "kt": kt, "pool1": ksize(br.block1[2]),
            "ksep": ksep, "pool2": ksize(br.separable[5]), "wt": wt, "bt": None, "ws": ws, "bs": bs,
            "wd": wd.reshape(C, ksep), "wp": g3[:, None] * wpt.reshape(F2, C), "bp": h3}  # 返回


def fold_fnirsnet(br, T):
    """fNIRSNet 骨架：BN1 并入整窗时间卷积，BN2 并入逐点卷积。"""
    w1 = npd(br.conv1.weight)  # (F1, 1, 1, T)
    F1 = w1.shape[0]
    g1, h1 = bn_affine(br.bn1)  # BN1
    wdp = npd(br.depth.weight)  # (F1, 1, rows, 1)
    rows = wdp.shape[2]
    wp = npd(br.point.weight).reshape(-1, F1)  # (F2, F1)
    F2 = wp.shape[0]
    g2, h2 = bn_affine(br.bn2)  # BN2
    return {"type": 2, "rows": rows, "T": T, "F1": F1, "D": 1, "F2": F2, "kt": T, "pool1": 1, "ksep": 1, "pool2": 1,
            "wt": g1[:, None] * w1.reshape(F1, T), "bt": g1 * npd(br.conv1.bias) + h1,
            "ws": wdp.reshape(F1, rows), "bs": npd(br.depth.bias), "wd": None,
            "wp": g2[:, None] * wp, "bp": g2 * npd(br.point.bias) + h2}  # 返回


def elu(v):
    return np.where(v > 0, v, np.expm1(np.minimum(v, 0)))  # ELU（alpha = 1）


def sigm(v):
    return 1.0 / (1.0 + np.exp(-v))  # Sigmoid


def mirror_branch(p, x):
    """按板上 C 代码的同一算法计算一路骨架（双精度），x 为 rows×T。"""
    if p["type"] == 2:  # fNIRSNet
        s1 = sigm(p["wt"] @ x.T + p["bt"][:, None])  # (F1, rows)
        s2 = (p["ws"] * s1).sum(axis=1) + p["bs"]  # (F1,)
        return sigm(p["wp"] @ s2 + p["bp"])  # (F2,)
    T, kt, ksep = x.shape[1], p["kt"], p["ksep"]  # 尺寸
    pl, pl2 = (kt - 1) // 2, (ksep - 1) // 2  # 左补边
    xp = np.pad(x, ((0, 0), (pl, kt - 1 - pl)))  # 补零
    conv = np.stack([sum(p["wt"][f, k] * xp[:, k:k + T] for k in range(kt)) for f in range(p["F1"])])  # (F1, rows, T)
    grp = np.arange(p["F1"] * p["D"]) // p["D"]
    z = np.einsum("cr,crt->ct", p["ws"], conv[grp]) + p["bs"][:, None]  # 空间卷积 + 偏置
    L1 = T // p["pool1"]
    a = elu(z)[:, :L1 * p["pool1"]].reshape(z.shape[0], L1, p["pool1"]).mean(axis=2)  # ELU + 池化
    ap = np.pad(a, ((0, 0), (pl2, ksep - 1 - pl2)))
    s = sum(p["wd"][:, k:k + 1] * ap[:, k:k + L1] for k in range(ksep))  # 深度卷积
    q = elu(p["wp"] @ s + p["bp"][:, None])  # 逐点卷积 + ELU
    L2 = L1 // p["pool2"]
    return q[:, :L2 * p["pool2"]].reshape(q.shape[0], L2, p["pool2"]).mean(axis=2).reshape(-1)  # 池化后展平


def mirror_single(net, x):
    """单路网络镜像：骨架 → 全连接 → 心算概率。"""
    z = net["wdense"] @ mirror_branch(net["parts"][0], x) + net["bdense"]  # 两类输出
    return 1.0 / (1.0 + np.exp(z[0] - z[1]))


def branch_scratch(p):
    """与 bci_branch_scratch 相同。"""
    if p["type"] == 2:
        return p["F1"] * p["rows"] + p["F1"]
    return p["T"] + p["D"] * p["T"] + 2 * p["F1"] * p["D"] * (p["T"] // p["pool1"])


def out_dim(p):
    return p["F2"] if p["type"] == 2 else p["F2"] * ((p["T"] // p["pool1"]) // p["pool2"])  # 与 bci_branch_out_dim 相同


# ---------------------------------------------------------------- 生成 C 代码
def cf(x):
    """单精度常数：9 位有效数字可精确往返；整数形式补小数点，否则 C 不接受 f 后缀。"""
    t = f"{float(x):.9g}"  # 文本
    return (t if any(c in t for c in ".e") else t + ".0") + "f"  # 加后缀


def c_array(name, arr):
    """把数组写成 C 的只读浮点数组。"""
    v = np.asarray(arr, dtype=np.float64).reshape(-1)  # 展平
    if not np.isfinite(v).all():
        raise RuntimeError(f"{name} 含非有限值")  # 不允许非有限值
    return f"static const float {name}[{v.size}] = {{{','.join(cf(x) for x in v)}}};\n"  # 单精度可精确往返的 9 位有效数字


FEAT_CODE = {"E1": 1, "N1": 2, "N3": 3}  # 与 bci_models.h 的 BCI_IN_* 对应
NET_CODE = {"eeg": 4, "nirs": 5}


def gen_c(entries):
    """entries：[(名称, 种类, 参数)]，生成 bci_models_gen.c 的全文（C99 指定初始化，字段顺序变化也不会错位）。"""
    out = ["/* 由 board_deploy/tools/export_models.py 自动生成，请勿手改。 */\n", "#include \"bci_models.h\"\n\n"]  # 文件头
    regs = []  # 模型清单各项

    def emit_lin(tag, h):
        for k in ("fill", "mean", "scale", "w"):  # 四个数组
            out.append(c_array(f"{tag}_{k}", h[k]))
        out.append(f"static const bci_lin_t {tag} = {{.n = {len(h['w'])}, .fill = {tag}_fill, .mean = {tag}_mean, .scale = {tag}_scale, "
                   f".w = {tag}_w, .b = {cf(h['b'])}, .norm = {cf(h['norm'])}}};\n")  # 线性头
        return f"&{tag}"

    def emit_net(tag, net, name):
        brs = []  # 骨架变量名
        for b, p in enumerate(net["parts"]):
            bt = f"{tag}_b{b}"
            refs = {}  # 各数组的变量名（不用的为 0）
            for k in ("wt", "bt", "ws", "bs", "wd", "wp", "bp"):
                if p[k] is None:
                    refs[k] = "0"
                else:
                    out.append(c_array(f"{bt}_{k}", p[k])); refs[k] = f"{bt}_{k}"
            out.append(f"static const bci_branch_t {bt} = {{.type = {p['type']}, .rows = {p['rows']}, .T = {p['T']}, .F1 = {p['F1']}, "
                       f".D = {p['D']}, .F2 = {p['F2']}, .kt = {p['kt']}, .pool1 = {p['pool1']}, .ksep = {p['ksep']}, .pool2 = {p['pool2']}, "
                       + ", ".join(f".{k} = {refs[k]}" for k in ("wt", "bt", "ws", "bs", "wd", "wp", "bp")) + "};\n")  # 骨架
            brs.append(f"&{bt}")
        out.append(c_array(f"{tag}_wdense", net["wdense"]))
        out.append(c_array(f"{tag}_bdense", net["bdense"]))
        std = ""  # fNIRS 网络输入的逐行标准化
        if net.get("std") is not None:
            out.append(c_array(f"{tag}_smean", net["std"]["mean"]))
            out.append(c_array(f"{tag}_sscale", net["std"]["scale"]))
            out.append(f"static const uint8_t {tag}_soff[{len(net['std']['inactive'])}] = {{{','.join(str(int(v)) for v in net['std']['inactive'])}}};\n")
            std = f", .std_mean = {tag}_smean, .std_scale = {tag}_sscale, .std_off = {tag}_soff"
        nin = sum(p["rows"] * p["T"] for p in net["parts"])  # 输入个数
        kind = "BCI_KIND_NET2" if len(brs) == 2 else "BCI_KIND_NET1"
        codes = net["codes"] + [0] * (2 - len(net["codes"]))  # 输入种类
        return (f"{{.name = \"{name}\", .kind = {kind}, .n_inputs = {nin}, .n_branch = {len(brs)}, .br = {{{', '.join(brs + ['0'] * (2 - len(brs)))}}}, "
                f".wdense = {tag}_wdense, .bdense = {tag}_bdense, .dense_in = {net['wdense'].shape[1]}, .need = {net['need']}, "
                f".in_code = {{{codes[0]}, {codes[1]}}}{std}}}")  # 模型初始化式

    for i, (name, kind, prm) in enumerate(entries):
        tag = f"m{i}"
        if kind in ("LIN", "LIN_DEC"):  # 传统路线
            hs = [emit_lin(f"{tag}_h{j}", h) for j, h in enumerate(prm["heads"])]
            n = sum(len(h["w"]) for h in prm["heads"])
            codes = prm["codes"] + [0] * (2 - len(prm["codes"]))
            regs.append(f"  {{.name = \"{name}\", .kind = BCI_KIND_{kind}, .n_inputs = {n}, .lin = {{{', '.join(hs + ['0'] * (2 - len(hs)))}}}, "
                        f".need = {prm['need']}, .in_code = {{{codes[0]}, {codes[1]}}}}}")
        elif kind == "NET":  # 深度单路
            regs.append("  " + emit_net(tag, prm["nets"][0], name))
        else:  # 深度决策融合：两个子模型单独定义
            subs = []
            for j, net in enumerate(prm["nets"]):
                out.append(f"static const bci_model_t {tag}_s{j} = " + emit_net(f"{tag}_s{j}", net, f"{name}#{j}") + ";\n")
                subs.append(f"&{tag}_s{j}")
            n = sum(sum(p["rows"] * p["T"] for p in net["parts"]) for net in prm["nets"])
            regs.append(f"  {{.name = \"{name}\", .kind = BCI_KIND_NET_DEC, .n_inputs = {n}, .sub = {{{subs[0]}, {subs[1]}}}, .need = {prm['need']}}}")
        out.append("\n")
    out.append("const bci_model_t bci_models[] = {\n" + ",\n".join(regs) + "\n};\n")  # 模型数组
    out.append(f"const int bci_n_models = {len(entries)};\n")  # 个数
    return "".join(out)


def gen_signal(params, chmap):
    """板上信号处理参数：用离线代码的同一组设计函数（mlpipe/filters.py、nirs.py）从冻结参数生成，返回 bci_signal_gen.c 全文。"""
    from scipy import signal  # 稳态初值
    from mlpipe import filters as FL, nirs as NR  # 离线设计函数
    ep, npar = params["eeg"], params["nirs"]
    out = ["/* 由 board_deploy/tools/export_models.py 从冻结参数自动生成，请勿手改。 */\n", "#include \"bci_signal.h\"\n\n"]

    def cascade(tag, stages):
        names = []
        for k, sos in enumerate(stages):  # 每一级：二阶节系数 + 稳态初值（mlpipe/filters.py run_cascade 用 sosfilt_zi）
            out.append(c_array(f"{tag}_s{k}_sos", sos)); out.append(c_array(f"{tag}_s{k}_zi", signal.sosfilt_zi(sos)))
            names.append(f"{{.nsec = {sos.shape[0]}, .sos = {tag}_s{k}_sos, .zi = {tag}_s{k}_zi}}")
        out.append(f"static const bci_stage_t {tag}_st[{len(stages)}] = {{{', '.join(names)}}};\n")
        return f"{{.nst = {len(stages)}, .st = {tag}_st}}"

    fs_e, fs_n = int(ep["fs_hz"]), int(npar["fs_hz"])
    base = cascade("eb", FL.eeg_base_stages(fs_e, ep))  # 基础滤波
    bands = [cascade(f"bd{i}", FL.band_stages(fs_e, lo, hi, ep["E1"]["per_band_highpass_order"], ep["E1"]["per_band_lowpass_order"]))
             for i, (lo, hi) in enumerate(ep["E1"]["bands_hz"])]  # 各频带
    out.append(f"static const bci_cascade_t bands[{len(bands)}] = {{{', '.join(bands)}}};\n")
    lp = cascade("nl", [FL.lowpass_stage(fs_n, npar["filter"]["hz"], npar["filter"]["order"])])  # fNIRS 低通
    names = list(chmap["eeg_names"])
    brain = [i for i, n in enumerate(names) if n not in ep["eog_channels"]]  # 头皮电极（与 mlpipe 的 brain_idx 相同）
    out.append(f"static const int16_t brain_idx[{len(brain)}] = {{{','.join(map(str, brain))}}};\n")
    ext = np.asarray(npar["extinction_decadic_M_inverse_cm_inverse"], dtype=np.float64)
    amat = np.log(10.0) * np.diag(npar["distance_cm"] * np.asarray(npar["ppf"], dtype=np.float64)) @ ext  # 与 preprocess_nirs 相同
    inv = np.linalg.inv(amat) * float(npar["output_scale_M_to_uM"])
    NT = int(round(10 * fs_n))  # 任务窗样本数
    t = np.arange(NT) / fs_n
    tc = t - t.mean()  # 斜率用的时间轴
    tpl = NR.hrf_template(fs_n, params)
    qc = tpl - tpl.mean()  # N3 模板
    out.append(c_array("tc", tc)); out.append(c_array("qc", qc))
    q = params["quality"]
    out.append(f"""
const bci_sigcfg_t bci_sig = {{
    .eeg_fs = {fs_e}, .eeg_nch = {len(names)}, .n_brain = {len(brain)}, .brain_idx = brain_idx,
    .eeg_base = {base}, .n_bands = {len(bands)}, .eeg_band = bands, .e1_eps = {cf(ep['E1']['eps_power_uV2'])},
    .nirs_fs = {fs_n}, .nirs_ncol = {2 * NR.N_PHYS}, .n_phys = {NR.N_PHYS}, .nirs_start = {int(npar['concentration_and_filter_start_index_zero_based'])},
    .inv = {{{', '.join(cf(v) for v in inv.reshape(-1))}}}, .nirs_lp = {lp}, .nirs_task = {NT},
    .tc = tc, .tc_ss = {cf((tc ** 2).sum())}, .qc = qc, .qc_ss = {cf((qc ** 2).sum())},
    .min_eeg = {int(q['minimum_valid_brain_channels'])}, .min_nirs = {int(q['minimum_valid_nirs_physical_channels'])}
}};
""")
    return "".join(out)


# ---------------------------------------------------------------- 主流程
def export(mode, folds, subjects, out_dir, routes=None):
    import torch  # 深度模型
    from mlpipe import params as P, data_io, evaluate as EV  # 第一阶段
    from dlpipe import inputs as IN, nets, config as CF  # 第二阶段
    cfgl = load_local_config()
    params = P.load_params()  # 冻结参数（核对哈希）
    chmap = data_io.load_channel_map()  # 通道映射
    raw_root = cfgl["data_root"] or params["data"]["raw_root"]  # 原始数据
    eff = load_json(os.path.join(cfgl["dl_run"], "effective_config.json"))  # 第二阶段生效设置
    net_cfg = CF.net_cfg(eff["dlp"], eff["a1"])  # 网络设置
    os.makedirs(os.path.join(out_dir, "golden"), exist_ok=True)
    cache = {}  # 被试数据缓存

    def subject(s):
        if s not in cache:  # 读原始数据并重建输入（与正式运行同一套代码）
            cache[s] = IN.build_dl_subject(data_io.load_subject(raw_root, s, params), params, chmap)
        return cache[s]

    def rows_of(keys):
        """把试次身份列表变成（特征表, 网络输入, 行号）列表。"""
        out = []
        for k in keys:
            table, inp = subject(k[0])
            idx = {(int(a), int(b), int(c)): i for i, (a, b, c) in
                   enumerate(zip(table["subject"], table["original_session"], table["trial_ordinal"]))}[tuple(k)]
            out.append((table, inp, idx))
        return out

    def accepted_keys(need):
        """full 模式：指定被试中满足接受条件的试次。"""
        keys = []
        for s in subjects:
            table, _ = subject(s)
            acc = EV.accept_mask(table, need, params)
            keys += [(int(table["subject"][i]), int(table["original_session"][i]), int(table["trial_ordinal"][i])) for i in np.flatnonzero(acc)]
        return keys

    def load_net(st, src):
        """载入一个单路深度模型：返回（PyTorch 模型, 导出参数, fNIRS 标准化记录）。"""
        mj = load_json(os.path.join(src, f"{st}_model.json"))  # 模型记录
        net = nets.build(st, mj["chosen_candidate"], net_cfg).eval()
        net.load_state_dict(torch.load(os.path.join(src, f"{st}_weights.pt"), weights_only=False))
        T = nets.SHAPES[DL_INPUT[st]][1]  # 时间长度
        part = fold_fnirsnet(net.branch, T) if st.startswith("R2") else fold_eegnet(net.branch, T)  # 并入 BN
        std = mj.get("standardization", {}).get("nirs")  # fNIRS 逐行标准化记录
        kind = DL_INPUT[st]
        exp = {"parts": [part], "wdense": npd(net.dense.weight), "bdense": npd(net.dense.bias), "need": 1 if kind == "eeg" else 2,
               "codes": [NET_CODE[kind]], "std": std if kind == "nirs" else None}
        return net, exp, std

    def dl_input(st, std, table, inp, i):
        """单路结构的网络输入（与 dlpipe.evaluate.prepare 相同）。"""
        if DL_INPUT[st] == "eeg":
            return inp["eeg"][i]  # 本试次参考窗基线校正后的 30×1000（无效通道已置 0）
        keep = inp["nirs_valid72"][i] & ~np.asarray(std["inactive"], dtype=bool)  # 参与计算的行
        xn = np.zeros((72, 100))  # 无效与 inactive 行置 0
        xn[keep] = (inp["nirs"][i][keep] - np.asarray(std["mean"])[keep, None]) / np.asarray(std["scale"])[keep, None]  # 逐行标准化
        return xn

    entries, manifest = [], []  # 导出项、清单
    plans = [(f, None) for f in folds] if mode == "fold" else [("FULL", None)]  # 逐个折，或全员模型一次
    for tag, _ in plans:
        if mode == "fold":
            task = tag.split("_")[0]
            fdir = os.path.join(cfgl["dl_run"], "folds", tag)
            outer = int(load_json(os.path.join(fdir, "R1-A_model.json"))["outer_fold"])  # 外层折号
        # 传统路线
        for rid, heads_def in ML_ROUTES.items():
            if routes and rid not in routes:
                continue  # 只导出指定路线（单路线固件用于测该路线的实际内存）
            if mode == "fold":
                hs = [m for m in load_json(os.path.join(cfgl["ml_run"], "models", f"{task}_{rid}.json")) if int(m["outer_fold"]) == outer][0]["heads"]
                trs = read_trials(os.path.join(cfgl["ml_run"], "trials", f"{task}_{rid}.csv"), task, outer)
                keys, ref = [key_of(r) for r in trs], np.asarray([float(r["score"]) for r in trs])
            else:
                hs = load_json(os.path.join(cfgl["full_run"], f"{rid}.json"))["heads"]
                keys, ref = accepted_keys(ML_NEED[rid]), None
            heads = [{"fill": np.asarray(hs[h]["fill"]), "mean": np.asarray(hs[h]["mean"]), "scale": np.asarray(hs[h]["scale"]),
                      "w": np.asarray(hs[h]["weights"]), "b": float(hs[h]["bias"]), "norm": float(hs[h]["weight_norm"])} for h, _ in heads_def]
            X = np.asarray([np.concatenate([t[f][i] for _, f in heads_def]) for t, _, i in rows_of(keys)])  # 特征（缺失为 NaN，各头依次拼接）
            fs, off = [], 0  # 各头决策值
            for h in heads:
                xs = X[:, off:off + len(h["w"])]; off += len(h["w"])
                fs.append((np.where(np.isfinite(xs), xs, h["fill"]) - h["mean"]) / h["scale"] @ h["w"] + h["b"])  # 与 mlpipe Head.decision 相同
            exp_v = fs[0] if len(heads) == 1 else 0.5 * (fs[0] / heads[0]["norm"] + fs[1] / heads[1]["norm"])  # 决策融合：距离等权平均
            err1 = float(np.max(np.abs(exp_v - ref))) if ref is not None else None  # 第 1 层核对
            if err1 is not None and err1 > 1e-6:
                raise RuntimeError(f"{tag}/{rid}：重算的决策值与正式结果不一致，最大差 {err1}")
            name = f"{tag}/{rid}"
            entries.append((name, "LIN" if len(heads) == 1 else "LIN_DEC", {"heads": heads, "need": {"eeg": 1, "nirs": 2, "both": 3}[ML_NEED[rid]],
                                                                      "codes": [FEAT_CODE[f] for _, f in heads_def]}))
            gname = f"{tag}_{rid}.npz"
            np.savez_compressed(os.path.join(out_dir, "golden", gname), x=X.astype(np.float32), expected=exp_v, keys=np.asarray(keys))
            manifest.append({"index": len(entries) - 1, "name": name, "kind": "LIN", "output": "decision", "golden": gname,
                             "n_trials": len(keys), "n_inputs": int(X.shape[1]), "scratch_floats": 0, "check1_max_abs_err": err1})
            print(f"[通过] {name}：{len(keys)} 个试次" + (f"，与正式结果最大差 {err1:.2e}" if err1 is not None else "（全员模型，无正式结果可比）"), flush=True)
        # 深度路线
        for rid, parts in DL_ROUTES.items():
            if routes and rid not in routes:
                continue
            src = fdir if mode == "fold" else cfgl["full_run"]
            loaded = [load_net(st, src) for st in parts]  # 各单路模型
            if mode == "fold":
                trs = read_trials(os.path.join(fdir, f"{rid}_trials.csv"), task, outer)
                keys, ref = [key_of(r) for r in trs], np.asarray([float(r["p_MA"]) for r in trs])
            else:
                keys, ref = accepted_keys("both" if len(parts) == 2 else DL_INPUT[parts[0]]), None
            rr = rows_of(keys)
            p_t, p_m, flats = [], [], []  # PyTorch 概率、镜像概率、各路输入
            for (net, exp, std), st in zip(loaded, parts):
                xs = np.stack([dl_input(st, std, t, inp, i) for t, inp, i in rr])  # (试次, 行, 时间)
                with torch.no_grad():
                    p_t.append(torch.softmax(net(torch.tensor(xs[:, None], dtype=torch.float32)), dim=1)[:, 1].double().numpy())
                p_m.append(np.asarray([mirror_single(exp, x) for x in xs]))  # 镜像
                flats.append(xs.reshape(len(xs), -1))
            pt, pm = np.mean(p_t, axis=0), np.mean(p_m, axis=0)  # 决策融合：概率等权平均（单路时就是本身）
            err1 = float(np.max(np.abs(pt - ref))) if ref is not None else None
            if err1 is not None and err1 > 1e-5:
                raise RuntimeError(f"{tag}/{rid}：重算的概率与正式结果不一致，最大差 {err1}")
            err2 = float(np.max(np.abs(pm - pt)))  # 第 2 层核对
            if err2 > 1e-4:
                raise RuntimeError(f"{tag}/{rid}：BN 并入后的镜像计算与 PyTorch 不一致，最大差 {err2}")
            name = f"{tag}/{rid}"
            exps = [e for _, e, _ in loaded]
            entries.append((name, "NET" if len(parts) == 1 else "NET_DEC", {"nets": exps, "need": 3 if len(parts) == 2 else exps[0]["need"]}))
            flat = np.concatenate(flats, axis=1).astype(np.float32)  # 各路输入依次拼接
            scratch = max(e["wdense"].shape[1] + max(branch_scratch(p) for p in e["parts"]) for e in exps)  # 与 bci_model_scratch 相同
            gname = f"{tag}_{rid}.npz"
            np.savez_compressed(os.path.join(out_dir, "golden", gname), x=flat, expected=pt, keys=np.asarray(keys))
            manifest.append({"index": len(entries) - 1, "name": name, "kind": "NET", "output": "p_MA", "golden": gname,
                             "n_trials": len(keys), "n_inputs": int(flat.shape[1]), "scratch_floats": int(scratch),
                             "check1_max_abs_err": err1, "check2_max_abs_err": err2})
            print(f"[通过] {name}：{len(keys)} 个试次" + (f"，与正式结果最大差 {err1:.2e}" if err1 is not None else "")
                  + f"，镜像与 PyTorch 最大差 {err2:.2e}", flush=True)
    with open(os.path.join(out_dir, "bci_models_gen.c"), "w", encoding="utf-8", newline="\n") as f:
        f.write(gen_c(entries))  # 模型的 C 代码
    with open(os.path.join(out_dir, "bci_signal_gen.c"), "w", encoding="utf-8", newline="\n") as f:
        f.write(gen_signal(params, chmap))  # 信号处理参数的 C 代码
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"mode": mode, "folds": folds if mode == "fold" else None, "subjects": subjects if mode == "full" else None,
                   "routes": routes or list(ML_ROUTES) + list(DL_ROUTES), "params_sha256": params["_sha256"],
                   "models": manifest}, f, ensure_ascii=False, indent=1)  # 清单（含冻结参数哈希）
    print(f"已导出 {len(entries)} 个模型到 {out_dir}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="导出上板模型与标准答案")
    ap.add_argument("--mode", choices=["full", "fold"], default="full", help="full：全员模型（部署用）；fold：正式运行某折的模型（与正式结果比对）")
    ap.add_argument("--folds", default="T1_s01", help="fold 模式：逗号分隔的折，例如 T1_s01,T2_s01")
    ap.add_argument("--subjects", default="1", help="full 模式：取哪些被试的试次做核对，逗号分隔")
    ap.add_argument("--out", default=os.path.join(DEPLOY, "build", "gen"), help="输出目录")
    ap.add_argument("--routes", default="", help="只导出这些路线（逗号分隔），默认全部 6 条")
    a = ap.parse_args(argv)
    routes = [r.strip() for r in a.routes.split(",") if r.strip()]
    bad = [r for r in routes if r not in ML_ROUTES and r not in DL_ROUTES]
    if bad:
        raise SystemExit(f"未知路线：{bad}")  # 拼错时明确报错，不静默跳过
    export(a.mode, [s.strip() for s in a.folds.split(",") if s.strip()], [int(s) for s in a.subjects.split(",") if s.strip()], a.out, routes or None)


if __name__ == "__main__":
    main()
