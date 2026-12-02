"""Manuscript figures, second layout. Run python -B draw_figures.py."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D

SOURCE = Path(__file__).resolve().parent  # 读取随仓库发布的 CSV
OUT = SOURCE.parent / "generated" / "figures"  # 生成物集中保存
INK, BLUE, RED, VIO, GREEN, GOLD = "#20293A","#286598","#AF5534","#70579D","#247B68","#9A742B"
PALE = ["#E8F1FA","#F9EFE6","#EFEAF7","#E7F4EE","#F8F3E4"]
MUTED, GRID = "#536072","#CDD5DF"
mpl.rcParams.update({"font.family":"Arial","font.size":7.5,"axes.labelsize":7.5,
    "text.color":INK,"axes.labelcolor":INK,"xtick.color":MUTED,"ytick.color":INK,
    "axes.edgecolor":"#8390A2","axes.linewidth":.55,"axes.spines.top":False,
    "axes.spines.right":False,"pdf.fonttype":42,"svg.fonttype":"none",
    "svg.hashsalt":"eeg-fnirs-v2","savefig.facecolor":"white"})
def table(name):
    return pd.read_csv(SOURCE/name)
def save(fig,name):
    for ext in ["pdf","svg","png"]:
        fig.savefig(OUT/f"{name}.{ext}",dpi=270)
    plt.close(fig)
def page(height):
    fig=plt.figure(figsize=(7.55,height))
    return fig
def label(fig,x,y,s,size=8,bold=False,col=INK):
    fig.text(x,y,s,fontsize=size,weight="bold" if bold else "normal",color=col,va="center")
def panel(fig,x,y,letter,heading):
    label(fig,x,y,letter,11,True)
    label(fig,x+.032,y,heading,9.4,True)
def rule(fig,x1,x2,y):
    fig.add_artist(Line2D([x1,x2],[y,y],transform=fig.transFigure,color=GRID,lw=.65))
def diagram(fig,rect,w,h):
    ax=fig.add_axes(rect,xlim=(0,w),ylim=(h,0));ax.axis("off")
    return ax
def txt(ax,x,y,s,size=7,align="center",weight="normal",color=INK):
    ax.text(x,y,s,fontsize=size,ha=align,va="center",weight=weight,color=color,linespacing=1.17)
def box(ax,x,y,w,h,edge,fill,rad=.85,lw=.75,style="-"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={rad}",facecolor=fill,edgecolor=edge,lw=lw,linestyle=style))
def module(ax,x,y,w,h,s,edge,fill,size=7):
    box(ax,x,y,w,h,edge,fill); txt(ax,x+w/2,y+h/2,s,size)
def path(ax,pts,head=True,col=INK):
    x,y=zip(*pts)
    ax.plot(x,y,color=col,lw=.83,solid_capstyle="butt")
    if head:
        ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle="-|>",mutation_scale=7,color=col,lw=.7,shrinkA=0,shrinkB=0))
def fig1():
    fig=page(5.83); a=diagram(fig,[.012,.012,.976,.98],180,139)
    txt(a,2,3,"A   From synchronized signals to offline and on-board evaluation",10,"left","bold")
    # 波形是模态符号示意，不作为数据曲线使用
    for y,s,col,fill in [(12,"EEG",BLUE,PALE[0]),(27,"fNIRS",GREEN,PALE[3])]:
        box(a,2,y,22,12,col,fill)
        txt(a,13,y+3.2,s,7.5,weight="bold",color=col)
        t=np.linspace(0,1,90)
        wave=(np.sin(35*t)+.43*np.sin(76*t)) if s=="EEG" else np.sin(7*t-.6)
        a.plot(5+16*t,y+8-1.45*wave,color=col,lw=.8)
    txt(a,13,44,"Shin 2017 B  ·  n = 29",6.7,weight="bold")
    txt(a,13,47.5,"Arithmetic vs rest",6.25,color=MUTED)
    for y,h,s,col,fill in [(12,12,"30 channels\n1,000 samples",BLUE,PALE[0]),(27,12,"72 Hb signals\n100 samples",GREEN,PALE[3])]:
        path(a,[(24,y+6),(30,y+6)])
        module(a,30,y,30,h,s,col,fill)
    txt(a,45,44,"Neural input windows",6.8)
    path(a,[(60,18),(64,18),(64,33)],False)
    path(a,[(60,33),(64,33)],False)
    path(a,[(64,25.5),(70,25.5)])
    box(a,70,10,45,31,VIO,PALE[2])
    txt(a,92.5,14,"Decoder × modality",7.5,weight="bold",color=VIO)
    for i,s in enumerate(["EEG","fNIRS","Both"]): txt(a,89+9*i,20,s,6.45)
    for i,(s,c) in enumerate([("LDA",BLUE),("ANN",RED),("SNN",VIO)]):
        y=25+i*5.7;txt(a,74,y,s,6.7,"left",color=c)
        for j in range(3):
            a.add_patch(Rectangle((87.6+j*9,y-1.15),2.8,2.3,facecolor=c,edgecolor="none"))
    txt(a,92.5,44,"Nine decoding routes",6.8)
    path(a,[(115,25),(120,25),(120,16),(125,16)])
    path(a,[(120,25),(120,34),(125,34)])
    module(a,125,10,51,12,"Offline  ·  balanced accuracy\nT1 across subjects / T2 within subjects",BLUE,PALE[0],7)
    module(a,125,28,51,12,"ESP32-S3  ·  real-time replay\nCurrent + digital stage markers",GREEN,PALE[3],7)
    txt(a,150.5,44,"2017 A and 2018: offline validation only",6.2)
    # 左侧放大紧凑模型，右侧展示双分支输出如何合并
    box(a,1,51,101,37,VIO,"#FBF9FD",1.9,.8)
    txt(a,4,55.5,"B   Compact SNN branch",9,"left","bold")
    blocks=[(4,17,"Spatial\nmixing"),(24,18,"Causal\ndepthwise FIR"),(45,15,"ON/OFF\nspikes"),(63,18,"Segment\ncounts"),(84,15,"Linear\nreadout")]
    for i,(x,w,s) in enumerate(blocks):
        box(a,x,60,w,17,VIO,PALE[2])
        cx=x+w/2
        txt(a,cx,72.1,s,6.3)
        # 五个矢量局部图分别表示投影矩阵、滤波器抽头、脉冲、计数和线性读出
        if i==0:
            for rr in range(2):
                for cc in range(4):
                    a.add_patch(Rectangle((cx-4.8+2.45*cc,62+rr*2),1.9,1.5,facecolor=["#B7CDED",BLUE][(rr+cc)%2],edgecolor=BLUE,lw=.28))
        elif i==1:
            for k,v in enumerate([1.7,-.9,2.5,.8,-1.6]):
                xk=cx-4.8+2.4*k
                a.plot([xk,xk],[64,64-v],color=VIO,lw=.85)
                a.plot(xk,64-v,".",ms=2,color=VIO)
            a.plot([cx-6,cx+6],[64,64],lw=.45,color=VIO)
        elif i==2:
            a.plot([cx-5.8,cx-4,cx-4,cx-3.3,cx-3.3,cx,cx,cx+.8,cx+.8,cx+3,cx+3,cx+3.8,cx+3.8,cx+5.8],[64,64,61.7,61.7,64,64,66,66,64,64,61.7,61.7,64,64],color=VIO,lw=.9)
        elif i==3:
            for k,v in enumerate([2,3.7,1,2.8,4]):
                a.add_patch(Rectangle((cx-5+k*2.1,66-v),1.5,v,color=GREEN,lw=0))
        else:
            for v in [61.8,64,66.2]:
                a.plot([cx-4,cx+3.2],[v,64],lw=.5,color=VIO)
                a.plot(cx-4,v,"o",ms=1.9,color=VIO)
            a.plot(cx+3.2,64,"o",ms=2.9,color=VIO)
        if i<4: path(a,[(x+w,69.5),(blocks[i+1][0],69.5)])
    txt(a,13,80,"1 × 1",6.5);txt(a,33,80,"K = 50 / 20",6.5)
    txt(a,52.5,80,"≤2 per step",6.5);txt(a,72,80,"10 / 5 bins",6.5)
    txt(a,91.5,80,"after log1p",6.5)
    txt(a,4,85,"Paired values refer to EEG / fNIRS.",6.4,"left",color=MUTED)
    box(a,104,51,74,37,GREEN,"#F8FCFA",1.9,.8)
    txt(a,107,55.5,"C   Decision-level fusion",9,"left","bold")
    for y,s,col,fill in [(61,"EEG branch",BLUE,PALE[0]),(72,"fNIRS branch",GREEN,PALE[3])]:
        module(a,107,y,24,8,s,col,fill)
        path(a,[(131,y+4),(135,y+4),(135,70.5)],False)
    path(a,[(135,70.5),(140,70.5)])
    module(a,140,65,15,11,"Mean",GREEN,PALE[3])
    path(a,[(155,70.5),(159,70.5)])
    module(a,159,65,16,11,"Class",GREEN,PALE[3])
    txt(a,107,84,"LDA: signed distances.   ANN / SNN: probabilities.",6.65,"left")
    box(a,1,92,177,45,BLUE,"#F9FBFE",1.9,.8)
    txt(a,4,96.5,"D   Board measurement and timing boundaries",9,"left","bold")
    module(a,4,103,24,8,"ESP32-S3",GREEN,PALE[3]);module(a,4,119,24,8,"PPK2",BLUE,PALE[0])
    path(a,[(12,111),(12,118.7)]);txt(a,18,115,"GPIO",6,"left")
    txt(a,4,132,"100 kS/s  ·  5 V setting",6.3,"left")
    l,t,e,r=41,82,143,170
    for x in [l,t,e,r]:a.plot([x,x],[105,128],ls=":",color="#A8B1C1",lw=.65)
    def bracket(x1,x2,y,s):
        a.plot([x1,x2],[y,y],color=INK,lw=.8);a.plot([x1,x2],[y,y],"|",ms=4,color=INK);txt(a,(x1+x2)/2,y-2.6,s,6.9,weight="bold")
    bracket(l,e,106,"Gross energy  ·  5 V × integrated board current")
    a.add_patch(Rectangle((l,112),e-l,3.5,color="#DFE3E7"))
    for x,w,c in [(45,5,BLUE),(52,3,GOLD),(85,6,BLUE),(95,3,GOLD),(110,6,BLUE),(121,4,GOLD),(130,13,VIO)]:
        a.add_patch(Rectangle((x,112),w,3.5,color=c))
    bracket(t,r,123,"Task onset to host response")
    for x,s in [(l,"Reference starts"),(t,"Task onset"),(e,"Model ends"),(r,"Host result")]:txt(a,x,128,s,6.15)
    txt(a,41,133,"Blue: preprocessing     Gold: features     Purple: model execution     Gray: unmarked time",6.4,"left",color=MUTED)
    save(fig,"Fig1_workflow")


def fig2():
    fig=page(5.82)
    panel(fig,.025,.963,"A","Nine routes on the primary mental-arithmetic dataset")
    routes=table("Fig2A_source.csv")
    # 同一行配对两种协议及两类指标，避免相邻路线的点互相遮挡
    order=routes.loc[routes.scene=="T1","route"].tolist()
    ys=np.array([0,1,2,3.6,4.6,5.6,7.2,8.2,9.2])
    rect=[.47,.845]  # 所有比较共用同一组纵坐标
    axs=[]
    for x,w in [(.015,.205),(.245,.205),(.50,.205),(.755,.22)]:
        ax=fig.add_axes([x,rect[0],w,rect[1]-rect[0]],ylim=(9.85,-.65))
        for y in [2.8,6.4]:ax.axhline(y,color=GRID,lw=.55)
        ax.tick_params(axis="y",left=False,labelleft=False)
        ax.spines["left"].set_visible(False);axs.append(ax)
    labels,t1,t2,eng=axs
    labels.set(xlim=(0,1),xticks=[]);labels.spines["bottom"].set_visible(False)
    for ax,s in [(labels,"Route"),(t1,"T1 · Across subjects"),(t2,"T2 · Within subjects"),(eng,"Model execution")]:
        ax.set_title(s,loc="left",weight="bold",fontsize=8)
    for ax in [t1,t2]:
        ax.set(xlim=(54,91),xticks=[60,70,80,90],xlabel="Balanced accuracy (%)")
        ax.grid(axis="x",lw=.45,color=GRID)
    eng.set(xscale="log",xlim=(.017,720),xticks=[.1,1,10,100],xticklabels=["0.1","1","10","100"],xlabel="Gross energy (mJ)")
    eng.grid(axis="x",color=GRID,lw=.45)
    for i,(r,y) in enumerate(zip(order,ys)):
        pair=routes.loc[routes.route==r].set_index("scene")
        col=[BLUE,RED,VIO][i//3]
        if i%3==0:labels.text(.03,y,pair.loc["T1","family"],va="center",color=col,weight="bold",fontsize=7.4)
        labels.text(.44,y,pair.loc["T1","modality"],va="center",fontsize=7.2)
        for scene,ax,m in [("T1",t1,"o"),("T2",t2,"s")]:
            d=pair.loc[scene];v=d.BA_pct
            ax.errorbar(v,y,xerr=[[v-d.CI_low_pct],[d.CI_high_pct-v]],fmt=m,color=col,mfc=col if scene=="T1" else "white",ms=4.2,capsize=2,lw=1)
        for scene,dy,m in [("T1",-.13,"o"),("T2",.13,"s")]:
            eng.scatter(pair.loc[scene,"model_gross_mJ"],y+dy,marker=m,s=16,facecolor=col if scene=="T1" else "white",edgecolor=col,lw=.8,zorder=3)
    label(fig,.026,.91,"D0  ·  29 subjects  ·  mean balanced accuracy and 95% CI",7.5,col=MUTED)
    label(fig,.752,.91,"●  T1     □  T2",7.5)
    rule(fig,.025,.975,.386)
    panel(fig,.025,.353,"B","Modality imbalance and decision-fusion gain")
    ax=fig.add_axes([.092,.095,.432,.186])
    p=table("Fig2B_points.csv")
    # 仅将同一坐标的真实观测合并为按频次缩放的符号
    g=p.assign(x=p.gap.round(8),y=p.gain.round(8)).groupby(["x","y"],as_index=False).size()
    assert g["size"].sum()==174
    ax.axhline(0,ls="--",lw=.65,color=MUTED);ax.axvline(0,ls=":",lw=.7,color=MUTED)
    ax.scatter(g.x,g.y,s=7*g["size"],facecolor="#9EC5BA",edgecolor=GREEN,lw=.55)
    ax.set(xlabel="EEG − fNIRS branch BA (pp)",ylabel="Fusion − EEG BA (pp)")
    ax.set_title("Observed pairs  ·  area gives frequency",fontsize=7.6,loc="left",weight="bold")
    ax=fig.add_axes([.69,.095,.262,.186]);f=table("Fig2B_slopes.csv")
    for i,row in f.iterrows():
        ax.errorbar(row.coef,i,xerr=[[row.coef-row.CI_low],[row.CI_high-row.coef]],fmt="D",ms=4,color=GREEN if i==0 else BLUE,capsize=3,lw=1.1)
    ax.axvline(0,color=MUTED,ls="--",lw=.7)
    ax.set(ylim=(2.55,-.55),xlim=(-.7,.03),yticks=[0,1,2],yticklabels=["2017 B","2017 A","2018"],xticks=[-.6,-.4,-.2,0],xlabel="Adjusted slope (pp/pp)")
    ax.set_title("Dataset estimates  ·  95% CI",fontsize=7.6,loc="left",weight="bold")
    save(fig,"Fig2_performance")

def fig3():
    fig=page(5.75)
    panel(fig,.025,.965,"A","Compact SNN: energy by processing stage")
    s=table("Fig3A_source.csv").set_index("route")
    # 将两条路线共同的处理节点按执行顺序展开
    a=diagram(fig,[.035,.71,.93,.202],180,34)
    for i,(field,stage,edge,fill) in enumerate([("preprocessing_mJ","Signal preprocessing",BLUE,PALE[0]),("features_mJ","Feature preparation",GOLD,PALE[4]),("model_mJ","Model execution",VIO,PALE[2])]):
        x=30+i*50
        module(a,x,1,44,9,stage,edge,fill,7.5)
        if i<2:path(a,[(x+44,5.5),(x+50,5.5)])
        for j,route in enumerate(["R1-A","S3-A"]):
            v=s.loc[route,field]
            txt(a,x+19,17+j*10,f"{v:.1f}",8.4,weight="bold" if i==2 else "normal")
            txt(a,x+29,17+j*10,"mJ",6.6,color=MUTED)
            a.add_patch(Rectangle((x+2,20.5+j*10),40*v/360,.85,facecolor=RED if j==0 else VIO,edgecolor="none"))
    txt(a,1,17,"ANN",8,"left","bold",RED);txt(a,1,27,"Compact SNN",8,"left","bold",VIO)
    label(fig,.041,.696,"EEG only, T1. Values include board power during each marked interval.",7.2,col=MUTED)
    rule(fig,.025,.975,.659)
    panel(fig,.025,.622,"B","Spike skipping in a weighted layer")
    panel(fig,.568,.622,"C","Board power during waiting")
    # 位掩码为机制示意；下方八个条件均来自验收 JSON
    a=diagram(fig,[.04,.491,.472,.097],100,20)
    for i,v in enumerate([0,1,0,1]):
        module(a,1+i*7,5,6,7,str(v),GREEN if v else GRID,PALE[3] if v else "white",7)
    path(a,[(29,8.5),(36,8.5)]);module(a,36,3,24,11,"Active indices",GREEN,PALE[3],6.5)
    path(a,[(60,8.5),(68,8.5)]);module(a,68,3,30,11,"Add weights",VIO,PALE[2],6.5)
    txt(a,14,17,"Binary input",6.5)
    d=table("Fig3B_source.csv")
    ax=fig.add_axes([.181,.122,.302,.335]);values=d.ratio.values
    ax.axvline(1,color=INK,lw=.85,ls="--")
    for i,v in enumerate(values):
        c=GREEN if v<1 else RED
        ax.plot([1,v],[i,i],color=c,lw=1.4)
        ax.scatter(v,i,s=18,marker="o" if v<1 else "D",color=c,zorder=3)
        ax.annotate(f"{v:.2f}",(v,i),xytext=((-5 if v<1 else 5),0),textcoords="offset points",va="center",ha="right" if v<1 else "left",color=c,fontsize=6.7)
    ax.set(xlim=(0,2.35),ylim=(7.6,-.6),yticks=range(8),yticklabels=[f"{r.memory}   {r.steps}   {r.density_pct:.0f}%" for r in d.itertuples()],xticks=[0,.5,1,1.5,2],xlabel="Gross energy ratio (skip / ANN)")
    ax.tick_params(axis="y",length=0,labelsize=6.9)
    label(fig,.046,.475,"Memory   T   Activity",6.6,col=MUTED)
    q=table("Fig3C_source.csv");ax=fig.add_axes([.718,.122,.252,.335])
    cols=[BLUE,BLUE,GREEN,GREEN,VIO]
    for i,r in q.iterrows():
        ax.barh(i,r.mean_mW,height=.44,color=cols[i],alpha=.82)
        vals=r[["round_1_mW","round_2_mW","round_3_mW"]].to_numpy(float)
        ax.plot([min(vals),max(vals)],[i,i],"|",color=INK,ms=4)
        ax.text(r.mean_mW+9,i,f"{r.mean_mW:.1f}",fontsize=7.1,va="center")
    ax.set(ylim=(4.6,-.6),xlim=(0,520),yticks=range(5),yticklabels=q["mode"],xlabel="Whole-board power (mW)",xticks=[0,200,400])
    ax.tick_params(axis="y",length=0,labelsize=7)
    saving=100*(1-q.mean_mW.iloc[2]/q.mean_mW.iloc[0])
    label(fig,.60,.548,f"{saving:.2f}% lower waiting power",9,True,GREEN)
    label(fig,.60,.509,"Periodic wake vs 240 MHz polling",7,col=MUTED)
    label(fig,.028,.034,"B   Same-size 128 × 128 kernels; seven segments per condition.      C   Three full-window measurements per state.",6.9,col=MUTED)
    save(fig,"Fig3_energy")

if __name__=="__main__":
    OUT.mkdir(parents=True, exist_ok=True)  # 确保输出目录存在
    fig1()
    fig2()
    fig3()

