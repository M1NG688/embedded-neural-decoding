"""正式包身份核对候选；没有启动或训练操作。"""
import hashlib  # 核对文件原始字节。
import json  # 生成稳定执行身份。
import math  # 验证墙钟约束。
import re  # 限制包编号和指纹格式。
from pathlib import Path, PurePosixPath  # 限制成员路径。
from authorization_gate import GateDenied, strict_json, consume_authorization  # 复用已单独检查的授权内核。


def file_sha256(path):  # 流式读取，不把大文件整体装进内存。
    digest = hashlib.sha256()  # 新文件独立计算。
    with Path(path).open('rb') as handle:  # 只读已定位文件。
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):  # 每块至多1MiB。
            digest.update(chunk)  # 累计文件字节。
    return digest.hexdigest()  # 返回完整指纹。


def member_path(root, member):  # 清单内仅允许项目相对路径。
    if not isinstance(member, str) or not member or '\\' in member or ':' in member:  # 禁止绝对盘符和另一种分隔符。
        raise GateDenied('清单成员路径非法')  # 不尝试修复不明确路径。
    raw_parts = member.split('/')  # 先检查原始段，避免规范化吞掉点目录。
    if any(x in ('', '.', '..') or x.endswith((' ', '.')) for x in raw_parts):  # 拒绝穿越和Windows歧义。
        raise GateDenied('清单成员越界或含歧义路径')  # 不访问其他目录。
    relative = PurePosixPath(member)  # 清单统一使用正斜线。
    if relative.is_absolute():  # Unix绝对路径也不可接受。
        raise GateDenied('清单成员不能为绝对路径')  # 拒绝根目录成员。
    current = Path(root).resolve()  # 项目根由可信调用方指定。
    for part in relative.parts:  # 每一层都检查链接或重解析点。
        current = current / part  # 下移一层。
        info = current.lstat()  # 不跟随该层符号链接。
        if current.is_symlink() or getattr(info, 'st_file_attributes', 0) & 1024:  # Windows目录联接同样拒绝。
            raise GateDenied('清单成员包含链接：' + member)  # 不允许映射到其他项目。
    if not current.is_file() or not current.resolve().is_relative_to(Path(root).resolve()):  # 只接受项目内普通文件。
        raise GateDenied('清单成员不是项目内文件：' + member)  # 不递归猜测来源。
    return current  # 返回已核对的文件路径。


def verify_package(manifest_path, approved_sha256, project_root, package_id, expected_kind):  # 指纹须由独立审核登记提供。
    if not isinstance(approved_sha256, str) or re.fullmatch('[0-9a-f]{64}', approved_sha256) is None:  # 不信任包内自报指纹。
        raise GateDenied('缺少独立审核登记的完整包指纹')  # 没有登记就不放行。
    manifest_raw = Path(manifest_path).read_bytes()  # 同一次读取的字节同时用于核验和解析，避免并发替换。
    if hashlib.sha256(manifest_raw).hexdigest() != approved_sha256:  # 先核对清单本身原始字节。
        raise GateDenied('正式包清单与独立审核登记不符')  # 不能自行生成新的期望值。
    value = strict_json(manifest_raw)  # 仅解析已核对的同一份字节。
    if not isinstance(value, dict) or value.get('schema') != 'snn2-package/1':  # 固定候选清单结构。
        raise GateDenied('正式包清单结构错误')  # 不沿用未知版本。
    if expected_kind not in ('formal', 'synthetic') or value.get('kind') != expected_kind or value.get('package_id') != package_id:  # 合成/正式严格分开。
        raise GateDenied('包编号或运行类别不符')  # 不用合成包启动正式实验。
    files = value.get('files')  # 由审核清单列出所有执行依赖。
    if not isinstance(files, dict) or not files:  # 空清单不能证明身份。
        raise GateDenied('正式包缺少文件清单')  # 拒绝空集合。
    budget_member = value.get('budget_file')  # 预算必须属于已核验集合。
    if not isinstance(budget_member, str) or budget_member not in files:  # 不允许另指一份未审核预算。
        raise GateDenied('预算文件未在审核清单中')  # 阻止参数替换。
    budget_raw = None  # 保存预算核验实际使用的字节。
    seen = set()  # Windows大小写别名不能重复。
    for member, expected in files.items():  # 逐个文件独立比对。
        if not isinstance(expected, str) or re.fullmatch('[0-9a-f]{64}', expected) is None:  # 每项必须完整SHA256。
            raise GateDenied('文件期望指纹非法')  # 不接受短指纹。
        if member.casefold() in seen:  # 同一Windows文件不能出现多个逻辑身份。
            raise GateDenied('清单含大小写重复成员')  # 保持成员集合唯一。
        seen.add(member.casefold())  # 登记当前路径。
        try:  # 缺文件也按拒绝处理。
            target = member_path(project_root, member)  # 先验证路径再读取。
            if member == budget_member:  # 预算核验与后续解析共享同一份字节。
                budget_raw = target.read_bytes()  # 不在核验后再次读取可能变化的文件。
                actual = hashlib.sha256(budget_raw).hexdigest()  # 对原始预算计算指纹。
            else:  # 其他依赖只核对文件身份。
                actual = file_sha256(target)  # 流式核验。
        except OSError as exc:  # 文件缺失、权限或读错误。
            raise GateDenied('清单文件不可核验：' + member) from exc  # 不跳过缺失项。
        if actual != expected:  # 代码、预算和来源任一变更都拒绝。
            raise GateDenied('文件指纹不符：' + member)  # 指出被改成员。
    budget = strict_json(budget_raw)  # 解析已经完成指纹核验的原始预算字节。
    if not isinstance(budget, dict) or budget.get('kind') != expected_kind:  # 类型必须与包对应。
        raise GateDenied('预算运行类别不符')  # 不沿用其他类型预算。
    resources = value.get('resources')  # 审核允许的固定执行资源。
    if not isinstance(resources, dict):  # 缺资源时不猜机器默认值。
        raise GateDenied('缺少审核资源约束')  # 拒绝。
    for key in ('max_epochs', 'checkpoint_every', 'workers', 'threads_per_process'):  # 训练预算与资源一起绑定。
        number = budget.get(key)  # 当前预算值。
        if type(number) is not int or number <= 0 or type(resources.get(key)) is not int or resources[key] != number:  # 不接受布尔数或资源覆盖。
            raise GateDenied('预算与审核约束不一致：' + key)  # 续跑也必须相同。
    if budget['max_epochs'] % budget['checkpoint_every'] or budget['workers'] > 16 or budget['threads_per_process'] != 1:  # 沿用已有SNN-02资源规则。
        raise GateDenied('预算违反SNN-02执行规则')  # 不改变研究模型。
    hours = value.get('wall_clock_limit_hours')  # 墙钟是执行约束，不是模型超参。
    if isinstance(hours, bool) or not isinstance(hours, (int, float)) or not math.isfinite(hours) or not 0 < hours <= 72:  # 不允许无限时长。
        raise GateDenied('墙钟上限非法或超过72小时')  # 与用户三天上限一致。
    return value  # 返回经审核身份核对的清单。


def prepare_execution(raw_authorization, expected, received_at, ledger_dir, manifest_path, project_root):  # 先核对全部文件，再消费授权。
    manifest = verify_package(manifest_path, expected['package_sha256'], project_root, expected['package_id'], expected['kind'])  # expected来自独立登记。
    consumed = consume_authorization(raw_authorization, expected, received_at, ledger_dir)  # 必须在任何未来启动之前完成。
    stable = {key: manifest[key] for key in ('package_id', 'kind', 'files', 'budget_file', 'resources', 'wall_clock_limit_hours')}  # 续跑稳定身份不含每次点击编号。
    stable['package_sha256'] = expected['package_sha256']  # 绑定正式包原件。
    stable['machine_id'] = expected['machine_id']  # 不允许把本机身份静默换成另一机器。
    raw = json.dumps(stable, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('utf-8')  # 固定执行身份。
    return {'execution_identity': stable, 'execution_sha256': hashlib.sha256(raw).hexdigest(), 'authorization_receipt': consumed}  # 仅返回准备结果，不启动进程。
