"""只读解析整批PPK2：流式读取，保存数字边沿与每秒电流统计。"""
import pathlib,json,zipfile,time  # 文件和时间
import numpy as np  # 数值处理
P=pathlib.Path(r'D:\EEG_fNIRS_Efficiency_Project\board_deploy\reports\energy\2026-11-03\20261103_formal_batch1_s01_s06_UART.ppk2')  # 固定原件
O=pathlib.Path(r'D:\EEG_fNIRS_Efficiency_Project\交接输出\2026-11-04_HW01_BATCH1分析')  # 独立输出
edges={f'D{c}_{k}':[] for c in range(4) for k in ['rise','fall']}  # 四通道边沿
prev=[1]*4;bad=[0]*4;mixed=[0]*4;total=0;sec=[];t=time.time()  # 跨块状态
with zipfile.ZipFile(P) as z:  # 原件只读
 meta=json.loads(z.read('metadata.json'));fs=meta['metadata']['samplesPerSecond']  # 采样率
 with z.open('session.raw') as f:  # 流式解压，避免占用5GB内存
  while True:  # 顺序读取
   raw=f.read(6000000)  # 百万样本
   if not raw:break  # 完成
   a=np.frombuffer(raw,dtype=[('i','<f4'),('d','>u2')])  # 官方混合大小端
   if not np.isfinite(a['i']).all():raise ValueError('电流非有限')  # 异常即停止
   for s in range(0,len(a),fs):sec.append([total+s,len(a[s:s+fs]),float(np.sum(a['i'][s:s+fs],dtype=np.float64))])  # 秒块电流累计
   for c in range(4):  # 逐通道
    st=((a['d']>>(2*c))&3).astype(np.uint8);before=np.r_[prev[c],st[:-1]]  # 2bit状态
    bad[c]+=int(np.sum(st==0));mixed[c]+=int(np.sum(st==3))  # 记录异常/混合
    edges[f'D{c}_rise'].extend((np.flatnonzero((before==1)&(st==2))+total).tolist())  # 上升沿
    edges[f'D{c}_fall'].extend((np.flatnonzero((before==2)&(st==1))+total).tolist())  # 下降沿
    prev[c]=int(st[-1])  # 跨块保留
   total+=len(a)  # 样本计数
np.savez(O/'digital_edges.npz',**{k:np.array(v,dtype=np.int64) for k,v in edges.items()})  # 小型派生产物
np.save(O/'current_second_blocks.npy',np.array(sec))  # 空闲与粗分段辅助
summary={'file':str(P),'metadata':meta,'samples':total,'duration_s':total/fs,'invalid':bad,'mixed':mixed,'edges':{k:len(v) for k,v in edges.items()},'elapsed_s':time.time()-t}  # 可复核摘要
(O/'ppk_parse.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')  # 解析记录
print(json.dumps(summary,indent=2))  # 终端摘要
