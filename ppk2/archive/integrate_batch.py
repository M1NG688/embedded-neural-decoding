"""已通过同步检查的HW01第一批切窗、毛/净能量与节点能量；原件只读。"""
import bisect,csv,hashlib,json,math,pathlib,zipfile  # 文件与边界
import numpy as np  # 数值处理
R=pathlib.Path(r'D:\EEG_fNIRS_Efficiency_Project');O=R/'交接输出/2026-11-04_HW01_BATCH1分析'  # 独立分析目录
PPK=R/'board_deploy/reports/energy/2026-11-03/20261103_formal_batch1_s01_s06_UART.ppk2'  # 整批原件
sources=json.loads((O/'sources.json').read_text(encoding='utf-8'));sync=json.loads((O/'已完成同步检查.json').read_text(encoding='utf-8'));parse=json.loads((O/'ppk_parse.json').read_text())  # 已完成检查
if len(sync)!=12 or not all(x['sync_pass'] for x in sync):raise RuntimeError('同步未全部通过，停止积分')  # 不跳过异常
fs=100000;n=parse['samples'];edges=np.load(O/'digital_edges.npz');windows=[];recovery=[]  # 时间轴
baselines=[{'kind':'baseline_start','run_id':'baseline','trial':0,'a':0,'b':120*fs},{'kind':'baseline_end','run_id':'baseline','trial':0,'a':n-120*fs,'b':n}]  # 固定起止120秒
for win in baselines:  # 检查基线纯空闲
 for c in range(4):
  if np.any((edges[f'D{c}_rise']>=win['a'])&(edges[f'D{c}_rise']<win['b'])):raise RuntimeError('基线含节点活动，停止')  # 不混入任务
windows.extend(baselines)  # 先积分基线
for src,sy in zip(sources,sync):  # 段顺序绑定
 f=list(csv.DictReader(open(src['frames'],encoding='utf-8-sig')));data=[v for v in f if v['种类'] in ['E','N']]  # 仅数据帧
 raw=[json.loads(v) for v in pathlib.Path(src['raw']).read_text(encoding='utf-8').splitlines()];sm=json.loads(pathlib.Path(src['summary']).read_text(encoding='utf-8'))  # 20试次
 a=sy['map_a'];b=sy['map_b'];lo=sy['activity_first_sample'];hi=sy['activity_last_sample'];route=src['command']['route'];task=src['command']['task']  # 原身份
 end=edges['D0_fall'];end=end[(end>=lo)&(end<=hi)]/fs  # 20个结束时刻
 delta=sm['sessions'][0]['delta_s'];resids=sm['sessions'][0]['resid_s'];refplans=[]  # 原冻结两时钟对应
 for k,r in enumerate(raw):  # 逐试次构造窗口
  te=r['t_recv_s']-r['onset_to_answer_ms']/1000;tn=te+delta+resids[k]  # EEG和fNIRS各自onset，单位秒
  carriers=[];offsets={};plans=[]  # 单/双模态起点
  for typ,rate,onset,refbase in [('E',200,te,1000),('N',10,tn,50)]:  # 仅处理启用的模态
   ff=[v for v in data if v['种类']==typ]  # 分路帧
   if not ff:continue  # 模态未启用
   first=math.ceil(onset*rate-1e-9)-refbase  # 传统实际参考起点
   if typ=='E' and route in ['R1-A','R1-C-DEC']:first=2*(math.ceil(te*100-1e-9)-500)  # EEGNet 100Hz参考窗口对应200Hz源索引
   starts=np.array([int(v['起点']) for v in ff]);j=int(np.searchsorted(starts,first,side='right')-1)  # 承载帧
   if j<0 or first>=starts[j]+int(ff[j]['个数']):raise RuntimeError('参考首样本缺承载帧')  # 不插值缺失
   carriers.append(a*float(ff[j]['write返回_s'])+b);offsets[typ]=int(first-starts[j]);plans.append(first/rate-(delta if typ=='N' else 0))  # 共用主机轴映射
  start=min(carriers);refplans.append(min(plans));i0=math.ceil(start*fs);i1=math.ceil(end[k]*fs)  # 双模态取较早者
  if i0<0 or i1>n or i1<=i0:raise RuntimeError('积分窗边界异常')  # 异常即停
  windows.append({'kind':'trial','run_id':sy['run_id'],'route':route,'task':task,'trial':r['trial'],'a':i0,'b':i1,'start_frame_est_s':start,'end_D0_s':float(end[k]),'within_frame_sample_offset_E':offsets.get('E'),'within_frame_sample_offset_N':offsets.get('N'),'D0_residual_ms':sy['D0_residual_ms_all'][k]})  # 解释边界显式保留
 # 整段从首个数据处理起到最后一个数据处理结束，含preload与采集尾部，不含HELLO/SESSION初始化
 falls=np.r_[edges['D1_fall'],edges['D2_fall']];last=falls[(falls>=lo)&(falls<=hi+fs)]  # 最末采样脉冲下降沿
 windows.append({'kind':'segment','run_id':sy['run_id'],'route':route,'task':task,'trial':0,'a':lo,'b':max(int(last.max())+1,math.ceil(end[-1]*fs))})  # 不相加试次重叠窗
 plan=np.array([float(v['计划时刻_s']) for v in data]);late=np.array([float(v['迟到_s']) if v['迟到_s'] else np.nan for v in data])  # 排除preload空迟到
 boundary=[]  # 19个下一参考窗前检查
 for k,cut in enumerate(refplans[1:]):
  eligible=np.flatnonzero((plan<cut)&np.isfinite(late))  # 本次下一个参考窗前最后帧
  if len(eligible):boundary.append(float(late[eligible[-1]]))  # 不事后设置新阈值
 recovery.append({'run_id':sy['run_id'],'max_send_late_s':float(np.nanmax(late)),'final_send_late_s':float(late[-1]),'next_reference_late_s_all':boundary,'next_reference_max_s':max(boundary),'next_reference_slope_s_per_trial':float(np.polyfit(np.arange(len(boundary)),boundary,1)[0]),'max_pending_trials':sm['sessions'][0]['max_pending_trials']})  # 描述积压恢复
bounds=sorted(set(v for w in windows for v in [w['a'],w['b']]))  # 全部查询边界
values={0:np.zeros(9)};offset=0;acc=np.zeros(9);minimum=1e30;maximum=-1e30  # 电流累计和节点累计
with zipfile.ZipFile(PPK) as z,z.open('session.raw') as f:  # 整批流式精确积分
 while True:
  raw=f.read(6000000)  # 每块100万采样
  if not raw:break  # 结束
  x=np.frombuffer(raw,dtype=[('i','<f4'),('d','>u2')]);i=x['i'].astype(np.float64)  # μA
  if not np.isfinite(i).all():raise RuntimeError('电流非有限')  # 不跳坏点
  minimum=min(minimum,float(i.min()));maximum=max(maximum,float(i.max()));l=bisect.bisect_left(bounds,offset);h=bisect.bisect_right(bounds,offset+len(x));bs=bounds[l:h];local=np.array(bs,dtype=np.int64)-offset  # 块内边界
  components=[i]+[i*(((x['d']>>(2*c))&3)==2) for c in range(4)]+[(((x['d']>>(2*c))&3)==2).astype(np.float64) for c in range(4)]  # 总电流、节点电流、节点时长
  for col,v in enumerate(components):  # 逐列累计避免巨型矩阵
   cs=np.r_[0.,np.cumsum(v,dtype=np.float64)]  # 半开区间累计
   for k,j in zip(bs,local):
    if k not in values:values[k]=np.zeros(9)  # 单个边界
    values[k][col]=acc[col]+cs[j]  # 全局边界值
   acc[col]+=cs[-1]  # 块总量
  offset+=len(x)  # 全局推进
factor=5e-6/fs  # 5V、μA转换与采样间隔
for w in windows:  # 转成每窗物理量
 v=values[w['b']]-values[w['a']];w['duration_s']=(w['b']-w['a'])/fs;w['gross_J']=float(v[0]*factor)  # 毛能量
 for c in range(4):w[f'D{c}_high_gross_J']=float(v[1+c]*factor);w[f'D{c}_high_duration_s']=float(v[5+c]/fs)  # 高电平整板能量
base=windows[:2];pstart=base[0]['gross_J']/120;pend=base[1]['gross_J']/120;pmean=(pstart+pend)/2;drift=abs(pend-pstart)/pmean  # 前后基线平均，明确百分比定义
for w in windows[2:]:  # 净能量均保留三种基线便于>2%分列
 for label,power in [('mean',pmean),('start',pstart),('end',pend)]:w[f'net_{label}_J']=w['gross_J']-power*w['duration_s']  # 不把负值截断为零
 for c in range(4):w[f'D{c}_high_net_mean_J']=w[f'D{c}_high_gross_J']-pmean*w[f'D{c}_high_duration_s']  # 节点净能量
 if w['kind']=='segment':w['gross_per_valid_result_J']=w['gross_J']/20;w['net_mean_per_valid_result_J']=w['net_mean_J']/20  # 有效结果摊销
for kind,name in [('trial','240试次_帧级切窗能量.csv'),('segment','12段_毛净与节点能量.csv')]:  # 两种粒度分开
 rows=[w for w in windows if w['kind']==kind];keys=list(dict.fromkeys(k for w in rows for k in w))  # 字段并集
 with (O/name).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)  # CSV
summary={'supply_set_V':5.0,'fs_Hz':fs,'start_baseline_W':pstart,'end_baseline_W':pend,'mean_baseline_W':pmean,'baseline_relative_difference':drift,'baseline_difference_definition':'abs(end-start)/mean(start,end)','baseline_drift_over_2pct':drift>.02,'baselines':base,'recording_duration_s':n/fs,'recording_gross_J':float(acc[0]*factor),'current_min_uA':minimum,'current_max_uA':maximum,'segments':[w for w in windows if w['kind']=='segment'],'trial_count':240,'recovery':recovery,'limitations':['窗口起点按帧级定位；EEG可见脉冲不全，不称逐样本精确','融合统一以D2拟合主机轴，将E/N参考首帧映射后取较早者','节点高电平能量是该时段整板功率积分，不能称芯片模块独立功耗；试次重叠不得累加','整段定义为数据处理首脉冲至末数据脉冲结束，含fNIRS预装，不含HELLO/SESSION初始化与30秒间隔','净能量保留负值，它可能受底座波动影响，不解释为负耗电','STATS peak_bytes仅为数据流分配记账，不是整机RAM峰值；348模型合集Flash不是单模型Flash'],'formal_claim':'待Claude判定'}  # 完整口径
(O/'能量与基线汇总.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')  # 独立分析结果
print(json.dumps({k:v for k,v in summary.items() if k not in ['segments','recovery','baselines','limitations']},ensure_ascii=False,indent=2))  # 摘要
