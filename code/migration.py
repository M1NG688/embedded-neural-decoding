"""SNN-02 一次性截止迁移的固定清单、校验与缓存来源记录（只服务本次迁移，不做通用迁移框架）。

本模块的原则：
  1. 允许差异由候选目录中的 migration_policy.json 固定；运行时只读取、不根据现场文件生成放行清单。
  2. 清单同时绑定旧身份、完整新身份、每个代码文件的新旧 SHA-256、停机后固定的旧折/旧单元路径与哈希。
  3. 旧单元的 COMMIT/权重/记录不改写；新单元若沿用旧 run 缓存命名空间，必须另写逐单元来源记录。
  4. 清单由审核方以 migration_review.json 独立签字；运行时只校验，不生成。
"""
import datetime
import hashlib
import json
import os

from snnpipe import runtime as RT

SCHEMA = 2
MANIFEST_NAME = "migration_manifest.json"
REVIEW_NAME = "migration_review.json"
APPLIED_NAME = "run_identity_migration.json"
LEGACY_PREFIX = "run_identity.legacy."
STATE_NAME = "migration_state.json"
DEADLINE_SUPERSEDED = "deadline_superseded.json"
PROVENANCE_DIR = os.path.join("provenance", "units")
PROVENANCE_APPLIED = os.path.join("provenance", "migration_applied.json")
POLICY_NAME = "migration_policy.json"


def canon(x):
    """规范化 JSON：与 run_snn2.canon 完全一致（排序键、ensure_ascii=False，保留默认分隔符）。
    运行身份哈希必须用同一规范化，否则同一身份会算出两个不同的 sha。"""
    return json.dumps(x, ensure_ascii=False, sort_keys=True)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    """原子写 JSON（fsync + 替换）；调用方负责保证父目录存在。"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    RT.write_durable(path, canon(obj))


def identity_sha(identity):
    """运行身份哈希：与 run_snn2.py 的 identity_sha 定义相同。"""
    return sha256_bytes(canon(identity).encode("utf-8"))


def relpath_record(path, base, what="路径"):
    """记录内使用的相对路径：必须与基准目录同盘；跨盘时给明确错误，不把绝对路径写进相对字段。"""
    try:
        return os.path.relpath(path, base).replace("\\", "/")
    except ValueError:
        raise RuntimeError(f"{what}与基准目录不在同一盘符，无法写成迁移记录中的相对路径：{path} / {base}")


def relpath_ref(path, base, what="引用"):
    """只用于展示/引用的相对路径：同盘用相对路径，跨盘回退到规范化绝对路径（仍指向同一文件）。"""
    try:
        return os.path.relpath(path, base).replace("\\", "/")
    except ValueError:
        return os.path.abspath(path).replace("\\", "/")


def valid_iso(value):
    """ISO 时间字段校验（允许带时区；不接受纯日期/空值）。"""
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        datetime.datetime.fromisoformat(value)
        return True
    except ValueError:
        return False


def verify_files(directory, declared):
    """核对清单声明的文件都实际存在且哈希一致；返回 (实际哈希字典, 是否完整)。"""
    actual = {}
    for name, want in (declared or {}).items():
        p = os.path.join(directory, name)
        actual[name] = sha256_file(p) if os.path.isfile(p) else None
    return actual, actual == (declared or {})


def manifest_digest(manifest):
    """清单摘要：去掉 manifest_sha256 自身后对规范化 JSON 取 SHA-256。"""
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    return sha256_bytes(canon(body).encode("utf-8"))


def training_core(identity, changed_code_files):
    """训练核心哈希（辅助证据）：去掉执行字段与本次固定变更的代码文件。"""
    body = {k: v for k, v in identity.items() if k not in ("code_version", "approval_sha256")}
    body["code"] = {k: v for k, v in identity.get("code", {}).items() if k not in set(changed_code_files)}
    return sha256_bytes(canon(body).encode("utf-8"))


def load_policy(path):
    """读取候选目录中固定的迁移策略。它不是运行时从现场生成的。"""
    p = read_json(path)
    if p.get("schema") != SCHEMA:
        raise RuntimeError("migration_policy.json 的 schema 不符")
    if not isinstance(p.get("changed_code_files"), list) or not p["changed_code_files"]:
        raise RuntimeError("migration_policy.json 缺少 changed_code_files")
    if not isinstance(p.get("allowed_identity_keys"), list):
        raise RuntimeError("migration_policy.json 缺少 allowed_identity_keys")
    return p


def actual_identity_diff(old, new):
    """逐键比较旧/新身份，返回 (差异键, code 差异文件)。只用于核对固定策略，不用于放行。"""
    keys = sorted(set(old) | set(new))
    diff_keys = [k for k in keys if (k in old) != (k in new) or old[k] != new[k]]  # 缺键与 null 不是同一件事
    code_old, code_new = old.get("code", {}), new.get("code", {})
    code_files = sorted(set(code_old) | set(code_new))
    diff_files = [f for f in code_files if code_old.get(f) != code_new.get(f)]
    return diff_keys, diff_files


def check_policy(policy, old, new):
    """核对实际差异是否恰好等于候选目录固定的策略；多一个、少一个都拒绝。"""
    diff_keys, diff_files = actual_identity_diff(old, new)
    allowed_keys = set(policy["allowed_identity_keys"]) | {"code"}
    bad = []
    for k in diff_keys:
        if k not in allowed_keys:
            bad.append(f"身份键 {k} 不在固定允许范围")
    if "code" not in diff_keys and diff_files:
        bad.append("code 有差异但整体键未标为差异")
    if set(diff_files) != set(policy["changed_code_files"]):
        bad.append(f"代码差异 {diff_files} 与固定清单 {policy['changed_code_files']} 不一致")
    if diff_keys and "code" not in diff_keys and diff_files:
        bad.append("代码差异未反映在差异键中")
    # 允许键里若实际没有差异，也拒绝（固定清单必须精确）
    for k in policy["allowed_identity_keys"]:
        if k not in diff_keys:
            bad.append(f"固定允许键 {k} 实际没有差异")
    return bad, diff_keys, diff_files


def build_manifest(policy, policy_path, old, new, old_file_sha, approval, approval_sha, deadline_info, snapshot, audit_files, baseline_files):
    """生成固定清单。只在 freeze_migration.py 中调用（停机后、审核前），运行时绝不调用。"""
    bad, diff_keys, diff_files = check_policy(policy, old, new)
    if bad:
        raise RuntimeError("；".join(bad))
    code_old, code_new = old["code"], new["code"]
    if set(code_old) != set(code_new):
        raise RuntimeError("代码文件集合发生变化，拒绝迁移")
    files = {}
    for f in sorted(code_old):
        files[f] = {"old_sha256": code_old[f], "new_sha256": code_new[f], "changed": code_old[f] != code_new[f]}
    allowed = []
    for k in policy["allowed_identity_keys"]:
        allowed.append({"key": k, "old_present": k in old, "new_present": k in new, "old": old.get(k), "new": new.get(k)})
    for f in policy["changed_code_files"]:
        allowed.append({"key": "code", "file": f, "old": code_old.get(f), "new": code_new.get(f)})
    man = {
        "schema": SCHEMA,
        "created_at": datetime.datetime.now().astimezone().isoformat(),
        "candidate": policy.get("candidate", ""),
        "policy_file": os.path.basename(policy_path),
        "policy_sha256": sha256_file(policy_path),
        "old_identity_sha256": identity_sha(old),
        "new_identity_sha256": identity_sha(new),
        "old_identity_file_sha256": old_file_sha,
        "old_identity": old,
        "new_identity": new,
        "allowed_changes": allowed,
        "files": files,
        "training_core_sha256": training_core(new, policy["changed_code_files"]),
        "baseline_files": baseline_files,
        "audit_files": audit_files,
        "approval": {"old_sha256": old.get("approval_sha256"), "new_sha256": approval_sha,
                     "supersedes_approval_sha256": (approval.get("deadline_cancelled") or {}).get("supersedes_approval_sha256")},
        "deadline": deadline_info,
        "accepted_old_folds": snapshot["folds"],
        "accepted_old_units": snapshot["units"],
        "unit_cache_namespace": {
            "old_run_sha256": identity_sha(old),
            "rule": "新单元沿用旧 run 缓存命名空间时，必须有 provenance/units 下的逐单元来源记录；旧键不代表新单元由旧程序生成",
        },
        "notes": "一次性截止迁移；旧折/旧单元按本清单固定路径与哈希接受；旧证据不改写。",
    }
    man["manifest_sha256"] = manifest_digest(man)
    return man


def validate_manifest(man, old, new, current_code, approval, review, out, require_review=True):
    """运行时校验固定清单。返回问题列表；空表示通过。"""
    bad = []
    if man.get("schema") != SCHEMA:
        bad.append("清单 schema 不符")
    if not valid_iso(man.get("created_at")):
        bad.append("清单 created_at 不是有效 ISO 时间")
    if man.get("manifest_sha256") != manifest_digest(man):
        bad.append("清单自身摘要不符")
    if man.get("old_identity") != old:
        bad.append("清单旧身份与磁盘旧身份不一致")
    if man.get("new_identity") != new:
        bad.append("清单新身份与本次运行身份不一致")
    if man.get("old_identity_sha256") != identity_sha(old):
        bad.append("清单旧身份 SHA 不符")
    if man.get("new_identity_sha256") != identity_sha(new):
        bad.append("清单新身份 SHA 不符")
    # 旧身份文件哈希由 apply/load 用实际文件核对；这里不再用当前 run_identity.json（迁移后它已是新身份）
    if current_code != new.get("code"):
        bad.append("当前代码哈希与新身份不一致")
    # 候选目录固定策略与审计工具也必须与清单一致，防止清单生成后工具被替换
    pol = os.path.join(os.path.dirname(os.path.abspath(__file__)), POLICY_NAME)
    if not os.path.isfile(pol):
        bad.append("候选目录缺少 migration_policy.json")
    elif sha256_file(pol) != man.get("policy_sha256"):
        bad.append("migration_policy.json 与清单固定的策略哈希不符")
    for name, h in (man.get("audit_files") or {}).items():
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
        if not os.path.isfile(p) or sha256_file(p) != h:
            bad.append(f"审计工具 {name} 与清单固定哈希不符")
    if man.get("files"):
        if set(man["files"]) != set(old.get("code", {})) or set(man["files"]) != set(new.get("code", {})):
            bad.append("清单文件集合与身份不一致")
        for f, rec in man["files"].items():
            if rec.get("old_sha256") != old["code"].get(f) or rec.get("new_sha256") != new["code"].get(f):
                bad.append(f"清单文件 {f} 的新旧哈希不符")
    # 允许差异必须与实际差异精确一致
    policy = {"changed_code_files": [x["file"] for x in man["allowed_changes"] if x.get("key") == "code"],
              "allowed_identity_keys": [x["key"] for x in man["allowed_changes"] if x.get("key") != "code"]}
    bad2, _, _ = check_policy(policy, old, new)
    bad += bad2
    # 清单允许项的值必须与实际身份一致
    for x in man["allowed_changes"]:
        if x.get("key") == "code":
            f = x.get("file")
            if old["code"].get(f) != x.get("old") or new["code"].get(f) != x.get("new"):
                bad.append(f"允许项 code/{f} 的值不符")
        else:
            if (x["key"] in old) != x.get("old_present", x["key"] in old) or (x["key"] in new) != x.get("new_present", x["key"] in new):
                bad.append(f"允许项 {x.get('key')} 的键存在性与身份不符")
            if old.get(x.get("key")) != x.get("old") or new.get(x.get("key")) != x.get("new"):
                bad.append(f"允许项 {x.get('key')} 的值不符")
    # 旧截止记录必须与清单固定值一致；不能在迁移时悄悄换掉 deadline.json
    dl_rec = man.get("deadline") or {}
    dl_path = os.path.join(out, "deadline.json")
    if dl_rec.get("new_policy") != "none":
        bad.append("清单旧截止记录不是 new_policy=none")
    if dl_rec.get("old_file_sha256"):
        if not os.path.isfile(dl_path):
            bad.append("清单固定了旧 deadline.json，但文件不存在")
        else:
            if sha256_file(dl_path) != dl_rec["old_file_sha256"]:
                bad.append("旧 deadline.json 的文件哈希与清单不符")
            else:
                dl = read_json(dl_path)
                for k in ("start_at", "start_iso", "limit_hours"):
                    if dl.get(k) != dl_rec.get(k):
                        bad.append(f"旧 deadline.json 的 {k} 与清单不符")
    elif os.path.isfile(dl_path):
        bad.append("清单记录没有旧 deadline.json，但输出目录存在 deadline.json")
    # 批准文件
    if approval is None:
        bad.append("缺少新批准文件")
    else:
        if approval.get("deadline_policy") != "none":
            bad.append("新批准不是 deadline_policy=none")
        if approval.get("budget_sha256") != new.get("budget_file_sha256"):
            bad.append("新批准的预算哈希与新身份不符")
        if approval.get("approved_workers") != new.get("workers"):
            bad.append("新批准的进程数与新身份不符")
        if approval.get("approved_by") != "用户":
            bad.append("新批准人不是用户")
        old_ap = old.get("approval_sha256")
        sup = (approval.get("deadline_cancelled") or {}).get("supersedes_approval_sha256")
        if old_ap is not None and sup != old_ap:
            bad.append("新批准没有正确取代旧批准")
        if old_ap is None and sup is not None:
            bad.append("合成迁移的旧批准为空，但新批准声明了被取代批准")
    # 审核签字
    if require_review:
        if review is None:
            bad.append("缺少 migration_review.json")
        else:
            if review.get("reviewed_by") != "员工6号" or review.get("decision") != "approved":
                bad.append("迁移清单未获员工6号审核通过")
            if review.get("manifest_sha256") != man.get("manifest_sha256"):
                bad.append("审核签字的清单摘要不符")
            if review.get("approval_sha256") != (man.get("approval") or {}).get("new_sha256"):
                bad.append("审核签字的批准文件哈希不符")
            if not valid_iso(review.get("reviewed_at")):
                bad.append("审核签字的 reviewed_at 不是有效 ISO 时间")
            if review.get("old_identity_sha256") != identity_sha(old) or review.get("new_identity_sha256") != identity_sha(new):
                bad.append("审核签字的身份哈希不符")
    return bad


def scan_folds(out):
    """扫描已提交外层折：路径、MANIFEST 哈希、身份、声明文件哈希与**实际文件完整性**。"""
    root = os.path.join(out, "folds")
    rows = []
    if not os.path.isdir(root):
        return rows
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        mp = os.path.join(d, "MANIFEST.json")
        if not os.path.isfile(mp):
            continue
        m = read_json(mp)
        declared = m.get("files", {})
        actual, files_ok = verify_files(d, declared)  # 旧折的记录/权重/试次文件必须与 MANIFEST 一致
        rows.append({"path": f"folds/{name}", "manifest_sha256": sha256_file(mp),
                     "identity_sha256": m.get("run_identity_sha256"), "files": declared,
                     "files_actual": actual, "files_verified": files_ok})
    return rows


def scan_units(out):
    """扫描已提交拟合单元：路径、COMMIT 哈希、身份、声明文件哈希与**实际文件完整性**。"""
    rows = []
    root = os.path.join(out, "units")
    if not os.path.isdir(root):
        return rows
    for d, _, fs in os.walk(root):
        for f in sorted(fs):
            if not f.endswith(".COMMIT.json"):
                continue
            p = os.path.join(d, f)
            m = read_json(p)
            declared = m.get("files", {})
            actual, files_ok = verify_files(d, declared)  # record/weights 被截断或改动时不能作为旧单元接受
            rel = relpath_record(p, out, "单元 COMMIT")
            rows.append({"path": rel, "commit_sha256": sha256_file(p), "key": f[:-len(".COMMIT.json")],
                         "identity_sha256": (m.get("identity") or {}).get("run"),
                         "unit_identity_sha256": sha256_bytes(canon(m.get("identity")).encode("utf-8")),
                         "files": declared, "files_actual": actual, "files_verified": files_ok})
    rows.sort(key=lambda x: x["path"])
    return rows


def build_snapshot(out):
    """停机后固定快照：旧折与旧单元的具体路径与哈希。"""
    return {"schema": SCHEMA, "created_at": datetime.datetime.now().astimezone().isoformat(),
            "folds": scan_folds(out), "units": scan_units(out)}


def validate_snapshot(out, man):
    """核对当前旧折/旧单元仍与清单固定值为同一份；返回问题列表。"""
    bad = []
    folds = {r["path"]: r for r in scan_folds(out)}
    for rec in man.get("accepted_old_folds", []):
        cur = folds.get(rec["path"])
        if cur is None:
            bad.append(f"旧折 {rec['path']} 不存在")
            continue
        if cur["manifest_sha256"] != rec["manifest_sha256"]:
            bad.append(f"旧折 {rec['path']} 的 MANIFEST 被改写")
        if cur["identity_sha256"] != rec["identity_sha256"]:
            bad.append(f"旧折 {rec['path']} 的身份被改写")
        if cur.get("files") != rec.get("files"):
            bad.append(f"旧折 {rec['path']} 的文件哈希表被改写")
        if not cur.get("files_verified"):
            bad.append(f"旧折 {rec['path']} 的实际产物缺失或哈希不符")
    units = {r["path"]: r for r in scan_units(out)}
    for rec in man.get("accepted_old_units", []):
        cur = units.get(rec["path"])
        if cur is None:
            bad.append(f"旧单元 {rec['path']} 不存在")
            continue
        if cur["commit_sha256"] != rec["commit_sha256"]:
            bad.append(f"旧单元 {rec['path']} 的 COMMIT 被改写")
        if cur["identity_sha256"] != rec["identity_sha256"]:
            bad.append(f"旧单元 {rec['path']} 的身份被改写")
        if cur.get("files") != rec.get("files"):
            bad.append(f"旧单元 {rec['path']} 的文件哈希表被改写")
        if not cur.get("files_verified"):
            bad.append(f"旧单元 {rec['path']} 的实际产物缺失或哈希不符")
    return bad


def provenance_rel(unit_dir, key, out):
    """某个新单元的逐单元来源记录相对路径（跨盘时明确拒绝，不写不可移植路径）。"""
    rel = relpath_record(unit_dir, os.path.join(out, "units"), "单元目录")
    return "/".join([PROVENANCE_DIR.replace("\\", "/"), rel, key + ".json"])


def write_unit_provenance(out, unit_dir, key, identity, new_identity, instance):
    """新单元沿用旧缓存命名空间时，写逐单元来源记录；必须在 UN.save 之前写，保证有 COMMIT 就有记录。"""
    rel = provenance_rel(unit_dir, key, out)
    rec = {
        "schema": SCHEMA,
        "unit_key": key,
        "unit_dir": relpath_record(unit_dir, out, "单元目录"),
        "unit_identity_sha256": sha256_bytes(canon(identity).encode("utf-8")),
        "cache_namespace": identity.get("run"),
        "new_identity_sha256": identity_sha(new_identity),
        "new_code_sha256": sha256_bytes(canon(new_identity.get("code")).encode("utf-8")),
        "new_approval_sha256": new_identity.get("approval_sha256"),
        "instance": instance,
        "pid": os.getpid(),
        "written_at": datetime.datetime.now().astimezone().isoformat(),
    }
    write_json(os.path.join(out, rel), rec)
    return rel


def validate_new_units(out, man):
    """核对所有非旧快照单元都有正确的逐单元来源记录；旧快照单元不得缺失/改写。"""
    bad = validate_snapshot(out, man)
    old = {r["path"]: r for r in man.get("accepted_old_units", [])}
    for cur in scan_units(out):
        if cur["path"] in old:
            continue
        if not cur.get("files_verified"):
            bad.append(f"新单元 {cur['path']} 的实际产物缺失或哈希不符")
        rel = provenance_rel(os.path.dirname(os.path.join(out, cur["path"])), cur["key"], out)
        p = os.path.join(out, rel)
        if not os.path.isfile(p):
            bad.append(f"新单元 {cur['path']} 缺少来源记录")
            continue
        rec = read_json(p)
        if rec.get("new_identity_sha256") != man.get("new_identity_sha256"):
            bad.append(f"新单元 {cur['path']} 的来源记录不是本次新身份")
        if rec.get("cache_namespace") != man.get("unit_cache_namespace", {}).get("old_run_sha256"):
            bad.append(f"新单元 {cur['path']} 的缓存命名空间不符")
        if rec.get("unit_identity_sha256") != cur.get("unit_identity_sha256"):
            bad.append(f"新单元 {cur['path']} 的来源记录与 COMMIT 身份不符")
    return bad


def validate_old_fold_scope(out, man):
    """旧折只能按固定清单接受；清单外的旧身份折拒绝，清单内不得缺失/改写。"""
    bad = validate_snapshot(out, man)
    listed = {r["path"] for r in man.get("accepted_old_folds", [])}
    for cur in scan_folds(out):
        if cur["path"] in listed:
            continue
        if cur["identity_sha256"] == man.get("old_identity_sha256"):
            bad.append(f"旧折 {cur['path']} 不在固定清单中，拒绝泛化接受")
    return bad


def load_review(path):
    return read_json(path) if path and os.path.isfile(path) else None


def validate_review(review, man):
    if review is None:
        return ["缺少 migration_review.json"]
    bad = []
    if review.get("schema") != SCHEMA:
        bad.append("审核文件 schema 不符")
    if review.get("decision") != "approved" or review.get("reviewed_by") != "员工6号":
        bad.append("审核文件未由员工6号批准")
    if review.get("manifest_sha256") != man.get("manifest_sha256"):
        bad.append("审核文件的清单摘要不符")
    if review.get("approval_sha256") != (man.get("approval") or {}).get("new_sha256"):
        bad.append("审核文件的批准文件哈希不符")
    if not valid_iso(review.get("reviewed_at")):
        bad.append("审核文件的 reviewed_at 不是有效 ISO 时间")
    if review.get("old_identity_sha256") != man.get("old_identity_sha256") or review.get("new_identity_sha256") != man.get("new_identity_sha256"):
        bad.append("审核文件的身份摘要不符")
    return bad


def deadline_supersede_record(out, man, approval, approval_sha=None):
    """旧 deadline.json 的取代记录（唯一规范；apply 与 run_snn2 共用，避免两处各写一份）。"""
    p = os.path.join(out, "deadline.json")
    base = {"schema": SCHEMA, "new_policy": "none",
            "new_approval_sha256": (man or {}).get("approval", {}).get("new_sha256") or approval_sha,
            "manifest_sha256": (man or {}).get("manifest_sha256"),
            "superseded_at": (man or {}).get("created_at"),
            "reason": ((approval or {}).get("deadline_cancelled") or {}).get("reason")}
    if not os.path.isfile(p):
        base.update({"old_file_sha256": None, "note": "原目录没有 deadline.json"})
        return base
    dl = read_json(p)
    base.update({"old_file_sha256": sha256_file(p), "old_start_at": dl.get("start_at"), "old_start_iso": dl.get("start_iso"),
                 "old_limit_hours": dl.get("limit_hours")})
    return base


def check_no_live_process(out):
    """迁移前确认 instance.json 登记的本实例进程全部不存活（按内核启动时间核验，防 PID 重用）。
    调用方已持有锁时用；锁本身由 RunLock 的 msvcrt/flock 内核锁保证。"""
    p = os.path.join(out, "instance.json")
    if not os.path.isfile(p):
        return []
    rec = read_json(p)
    inst = rec.get("instance")
    try:
        if inst:
            records = RT.instance_records(inst)  # 调度 + 全部 worker 登记
        else:
            records = [("instance.json", rec)]
        for name, r in records:
            if not isinstance(r, dict) or not r.get("pid"):
                return [f"实例登记 {name} 缺少 pid，无法核验"]
            if "create_time" not in r:
                # 旧入口写下的 instance/worker 登记没有 create_time；只能按 PID 存活判断（迁移后新登记会带 create_time）
                try:
                    import psutil
                    if psutil.Process(int(r["pid"])).is_running():
                        return [f"实例登记 {name} 的进程 {r.get('pid')} 仍存活（旧登记无 create_time）"]
                except Exception:
                    pass
                continue
            pr = RT.verify_proc(r)
            if pr is not None:
                return [f"实例登记 {name} 的进程 {r.get('pid')} 仍存活"]
    except RT.Unverifiable as exc:
        return [f"实例登记不可核验：{exc}"]
    return []


def verify_lock_self(lock, out, expected_instance):
    """取锁后核验：句柄存在、锁信息文件属于本进程与本次迁移（内核锁 + 登记双重校验）。"""
    if getattr(lock, "fh", None) is None:
        raise RuntimeError("迁移锁句柄不存在，内核锁未持有")
    p = os.path.join(out, "RUNNING.lock.info.json")
    if not os.path.isfile(p):
        raise RuntimeError("迁移锁信息文件不存在，无法确认内核锁归属")
    info = read_json(p)
    if info.get("instance") != expected_instance or int(info.get("pid", -1)) != os.getpid():
        raise RuntimeError("迁移锁信息不属于本进程/本次迁移，拒绝继续")
    return True


def check_no_live_run(out):
    """迁移前确认没有运行实例：独占锁未被占用，且 instance.json 登记的进程不存活。"""
    if RT.lock_is_held(out):
        return ["RUNNING.lock 仍被占用"]
    return check_no_live_process(out)


def write_applied(out, man, review, snapshot, approval_sha):
    """写已应用记录（内嵌固定清单与审核签字，便于运行时自包含核验）。"""
    rec = {"schema": SCHEMA, "applied_at": datetime.datetime.now().astimezone().isoformat(),
           "manifest_sha256": man["manifest_sha256"], "manifest": man, "review": review,
           "snapshot": snapshot, "approval_sha256": approval_sha}
    write_json(os.path.join(out, APPLIED_NAME), rec)
    return rec


def load_applied(out):
    p = os.path.join(out, APPLIED_NAME)
    if not os.path.isfile(p):
        return None
    rec = read_json(p)
    if rec.get("manifest_sha256") != manifest_digest(rec.get("manifest") or {}):
        raise RuntimeError("已应用迁移记录的清单摘要不符")
    if rec.get("manifest", {}).get("manifest_sha256") != rec.get("manifest_sha256"):
        raise RuntimeError("已应用迁移记录的清单自身摘要不符")
    return rec