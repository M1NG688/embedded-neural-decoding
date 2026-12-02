"""项目侧一次性授权核验；只处理记录，不启动训练、不修改科研参数。"""
import hashlib  # 计算原始文件和规范声明指纹。
import json  # 读取和写入授权记录。
import math  # 拒绝非有限时刻。
import os  # 使用独占创建实现并发消费。
import re  # 校验授权编号和哈希格式。
from datetime import datetime  # 解析带时区授权时间。
from pathlib import Path  # 处理项目内文件路径。


class GateDenied(ValueError):  # 调用方应将本异常映射为门控拒绝退出码5。
    """记录不符合已审核执行身份。"""


def strict_json(raw):  # 拒绝重复字段和非有限JSON常量。
    def pairs(items):  # 字段重复时不能采用最后一项掩盖前项。
        result = {}  # 当前对象。
        for key, value in items:  # 逐字段验证。
            if key in result:  # 不允许同名字段。
                raise GateDenied('JSON字段重复：' + key)  # 明确拒绝原因。
            result[key] = value  # 保存唯一字段。
        return result  # 返回完整对象。
    def constant(value):  # NaN和Infinity不是有效执行约束。
        raise GateDenied('JSON包含非法常量：' + value)  # 拒绝非标准常量。
    try:  # 解析失败统一报告门控拒绝。
        return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)  # 严格读取。
    except (ValueError, UnicodeError) as exc:  # 保留实际错误原因。
        raise GateDenied('JSON无法核验：' + str(exc)) from exc  # 不静默补默认值。


def declaration_sha256(declaration):  # 与训练中心协议第7.1节一致。
    raw = json.dumps(declaration, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('utf-8')  # 固定编码与排序。
    return hashlib.sha256(raw).hexdigest()  # 返回规范声明指纹。


def validate_authorization(record, expected, received_at):  # expected必须来自项目的已审核登记，不从待核授权反推。
    if not isinstance(record, dict) or not isinstance(expected, dict):  # 必须是对象。
        raise GateDenied('授权及审核登记必须为对象')  # 拒绝错误格式。
    if isinstance(received_at, bool) or not isinstance(received_at, (int, float)) or not math.isfinite(received_at):  # 固定请求接收时刻。
        raise GateDenied('请求接收时间非法')  # 不允许非有限时间。
    if record.get('protocol') != 'ming/2':  # 仅处理新授权协议。
        raise GateDenied('授权协议不是ming/2')  # 不混用旧批准记录。
    ident = record.get('authorization_id')  # 一次点击的唯一编号。
    if not isinstance(ident, str) or re.fullmatch('[0-9a-f]{32}', ident) is None:  # 编号不得变成路径。
        raise GateDenied('授权编号非法')  # 拒绝路径注入与空编号。
    if expected.get('action') not in ('start', 'resume'):  # 其他动作不消费开跑授权。
        raise GateDenied('只有start或resume可消费授权')  # 限定动作。
    for field in ('project', 'package_id', 'package_sha256', 'declaration_sha256', 'machine_id', 'action'):  # 逐项独立绑定。
        value = expected.get(field)  # 审核登记给出的期望值。
        if not isinstance(value, str) or not value or record.get(field) != value:  # 不允许缺失值相互匹配。
            raise GateDenied('授权身份不符：' + field)  # 清楚指出身份差异。
    for field in ('package_sha256', 'declaration_sha256'):  # 哈希必须是完整小写SHA256。
        if re.fullmatch('[0-9a-f]{64}', expected[field]) is None:  # 校验独立登记格式。
            raise GateDenied('审核登记哈希非法：' + field)  # 不接受短哈希。
    if not isinstance(record.get('operator'), str) or not record['operator'].strip():  # 操作员身份必须留痕。
        raise GateDenied('缺少操作员记录')  # 不假称用户亲自点击。
    try:  # 解析授权签发时刻。
        issued = datetime.fromisoformat(record['at'])  # 要求ISO8601格式。
        if issued.utcoffset() is None:  # 无时区时间不可跨机器比较。
            raise ValueError('缺少时区')  # 明确拒绝。
        age = received_at - issued.timestamp()  # 从收到请求时核对，不被后续启动耗时影响。
    except (KeyError, TypeError, ValueError, OverflowError) as exc:  # 时间格式或范围错误。
        raise GateDenied('授权时间非法') from exc  # 不补造时间。
    if not 0 <= age <= 600:  # 有效期包含600秒边界，不接受未来时间。
        raise GateDenied('授权过期或签发时间位于未来')  # 拒绝重放窗口外授权。
    return ident  # 返回已经核验的唯一编号。


def consume_authorization(raw, expected, received_at, ledger_dir):  # 返回前必须持久化消费，调用方之后才允许启动。
    record = strict_json(raw)  # 先严格读取原始授权字节。
    ident = validate_authorization(record, expected, received_at)  # 核对完整执行身份。
    ledger = Path(ledger_dir)  # 项目拥有的独立消费目录。
    ledger.mkdir(parents=True, exist_ok=True)  # 失败时抛出异常，不启动。
    claim = ledger / (ident + '.consumed.json')  # 编号已限制为32位十六进制。
    value = {'authorization_id': ident, 'received_at': received_at, 'authorization_sha256': hashlib.sha256(raw).hexdigest(), 'expected': dict(expected)}  # 留下来源指纹。
    payload = json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False).encode('utf-8')  # 完整记录先在内存生成。
    try:  # 同一授权并发竞争时只能有一方创建成功。
        fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)  # 已存在即拒绝，包含上次崩溃留下的空记录。
    except FileExistsError as exc:  # 不能重新消费旧授权。
        raise GateDenied('授权已经使用；请重新点击开始或续跑') from exc  # 不自动复用。
    try:  # 所有写入失败都禁止启动，并保留已占用编号。
        with os.fdopen(fd, 'wb') as handle:  # 由上下文关闭句柄。
            handle.write(payload)  # 写入完整记录。
            handle.flush()  # 清空Python写缓存。
            os.fsync(handle.fileno())  # 请求持久化后才返回成功。
    except OSError as exc:  # 记录失败不可变成启动成功。
        raise GateDenied('授权消费记录写入失败；该编号不再复用') from exc  # 不删除占位来冒险重试。
    return value  # 这里没有任何进程启动操作。
