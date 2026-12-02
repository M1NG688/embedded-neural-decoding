"""离线合成核对：使用真实 USB 协议行、合成 GPIO/电流与只读工作簿。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile
import json
import numpy as np
import analyze_ppk2 as a

ROOT=Path(__file__).resolve().parents[3]
LOG=ROOT/'交接输出/2026-11-15_SNN省电来源_收尾实验/测量数据_实验A/第二步串口'
BOOK=ROOT/'交接输出/2026-11-05_最终九路线/九路线板上结果_最终版_20261105_v2.xlsx'

def win(i,secs,power):
    return dict(start_sample=i,end_sample=i+round(secs*a.FS),duration_s=secs,
                power_W=power,segment_J=secs*power)

with TemporaryDirectory() as td:
    # 在百万样本块边界两侧构造一个持续的高电平。
    p=Path(td)/'fixture.ppk2'
    x=np.zeros(1_000_020,dtype=a.DT)
    x["current"]=100_000
    x["digital"][999_990:1_000_010]=2
    with ZipFile(p,'w') as z:
        z.writestr('metadata.json',json.dumps(dict(formatVersion=2,metadata=dict(samplesPerSecond=a.FS))))
        z.writestr('session.raw',x.tobytes())
    windows,n=a.ppk_windows(p)
    assert n==len(x) and len(windows)==1 and np.isclose(windows[0]['segment_J'],.0001)
    assert windows[0]['start_sample']==999_990 and windows[0]['end_sample']==1_000_010
    print('PASS PPK2 原始编码、跨块边沿与 0.0001 J 手算积分')
    paths=[LOG/f'serial_{n}.log' for n in ('128','32','64x17')]
    counts={p:7*len(a.serial_blocks(p)[1]) for p in paths}
    def synth(p):
        return [win(600000*j,2,.45) for j in range(counts[p])],0
    with patch.object(a,'ppk_windows',synth):
        data=a.analysis_a([(p,p) for p in paths])
    b=data['recordings'][1]['groups'][0]
    row=b['K-IDX+']['segments'][0]
    assert np.isclose(row['method_A_J'], .9/row['repeats']-.9/b['K-NOP']['segments'][0]['repeats'])
    assert np.isclose(row['method_B_J'],.45*row['avg_cycles']/240e6)
    assert b['K-IDX+']['vs_ann_once']['power_within_5pct_vs_comparator']
    assert data['recordings'][0]['groups'][0]['K-IDX+']['summary']['method_A_J'] is None
    with patch.object(a,'ppk_windows',return_value=([],0)):
        try:
            a.analysis_a([(paths[0],paths[0])])
        except ValueError as err:
            assert 'SEG' in str(err)
        else:
            raise AssertionError('漏窗未拦住')
    print('PASS A 三维度对齐、甲乙手算、跨尺寸 ANN 参照、缺 NOP 留空、漏窗拒绝')
    s=[]; i=100
    for _ in range(3):
        for k in range(1,6):
            for j in range(k):
                s.append(win(i,.005,.5));i+=1000
            s.append(win(i,20,.5/k));i+=2_010_000
    with patch.object(a,'ppk_windows',return_value=(s,0)):
        result=a.analysis_c(paths[0],BOOK)
    assert len(result['windows'])==15 and len(result['estimates'])==36
    assert np.isclose(result['power']['S3']['mean_W'],.5/3)
    row=result['estimates'][0]
    assert np.isclose(row['E_trial_J']['S3'],row['E_work_J']+row['T_wait_s']*.5/3)
    assert 'S5' not in row['E_trial_J']
    for bad in (s[1:],s[:-1]):
        try:
            a.c_states(bad)
        except ValueError:
            pass
        else:
            raise AssertionError('错误状态帧未拦住')
    print('PASS C 15 状态、工作簿 18 行、两边界 36 个情景、S5 排除及残缺标记拒绝')
