"""Vector artwork shared by the paper and the two final talks."""
import os
os.environ.setdefault('MPLBACKEND', 'Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
from paper_data import (ROOT, fmt, mean, trials, pipeline, graphs, samples, vector, cat,
                        root, stack, net, local, contrast, segments, checks, curves, stats)

OUT = ROOT/'figures/final'
OUT.mkdir(exist_ok=True, parents=True)
ink, slate, blue, teal, ochre, red = '#142F42','#536879','#315FA1','#00756D','#935409','#AF423C'
pale, line = '#EEF4F6', '#CBD8DE'
palette = [ochre, blue, teal]
markers = ['s','^','o']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.labelcolor':ink,'axes.edgecolor':line,
                     'axes.titleweight':'bold','axes.titlesize':12,'text.color':ink,
                     'xtick.color':ink,'ytick.color':ink,'xtick.labelsize':10,'ytick.labelsize':10,
                     'axes.grid':True,'axes.axisbelow':True,'grid.color':line,'grid.linewidth':.6,
                     'lines.linewidth':2.1,'legend.frameon':False,'legend.fontsize':10,
                     'pdf.fonttype':42,'axes.unicode_minus':True})


def save(name):
    fig=plt.gcf()
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight',pad_inches=.08,metadata={'CreationDate':None})
    if name == 'gain':
        fig.savefig(OUT/'gain.png',bbox_inches='tight',pad_inches=.08,dpi=190)
    plt.close(fig)


def basic(h=3.0, cols=1, **kw):
    fig,axes = plt.subplots(1,cols,figsize=(9,h),layout='constrained',**kw)
    for a in np.atleast_1d(axes):
        a.tick_params(length=0,pad=6)
        a.yaxis.set_major_locator(MaxNLocator(5))
        a.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',',')))
    return fig,axes


def board(height):
    fig,ax=plt.subplots(figsize=(9,height))
    ax.set_position([0,0,1,1])
    ax.set(xlim=(0,9),ylim=(0,height))
    ax.axis('off')
    return ax


def box(ax,x,y,w,h,t,color=ink,fill=pale,fs=11,bold=False):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.01,rounding_size=0.05',
                                linewidth=0,facecolor=fill))
    ax.text(x,y,t,color=color,va='center',ha='center',fontsize=fs,weight='bold' if bold else 'normal')


def arrow(a,p,q,color=slate,style='-',bend=0):
    a.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=12,linewidth=1.6,
                 color=color,linestyle=style,connectionstyle=f'arc3,rad={bend}'))


def diagrams():
    # Each step of the research question has a matching result on the last slide.
    ax=board(1.15)
    for y in (.22,.57,.92):
        ax.scatter([.96],[y],s=117,c=blue,zorder=3)
        arrow(ax,(1.06,y),(1.83,.57),blue)
    ax.scatter([1.98],[.57],s=248,c=teal,zorder=3)
    arrow(ax,(2.43,.57),(3.3,.57))
    for y,label,c in [(.87,'CatBoost',ochre),(.27,'Сеть',teal)]:
        box(ax,4.0,y,1.15,.42,label,'white',c,12,True)
        arrow(ax,(4.58,y),(5.02,.57),c)
    box(ax,5.46,.57,.86,.46,'Риск','white',ink,12,True)
    arrow(ax,(6.14,.57),(6.92,.57))
    for y,w,c in [(.96,1.53,teal),(.7,1.22,teal),(.44,.9,line),(.18,.48,line)]:
        box(ax,7.06+w/2,y,w,.15,'',fill=c)
    ax.plot([6.98,8.7],[.57,.57],color=ink,ls='--',lw=1.2)
    save('goal')

    ax=board(1.37)
    for x,label,col in [(1.26,'Прошлые платежи',blue),(4.5,'Новая операция',teal),(7.74,'Очередь проверок',ink)]:
        box(ax,x,.69,2.4,.74,label,'white',col,12,True)
    arrow(ax,(2.50,.69),(3.25,.69))
    arrow(ax,(5.75,.69),(6.48,.69))
    save('intro')
    ax=board(2.53)
    labels=['Время','Сумма','Код карты','Адрес','Допуск для цели']
    for x,t in zip([.67,2.1,3.54,5.05,7.38],labels):
        ax.text(x,2.30,t,ha='center',weight='bold')
    for j,(when,amount,key,address,allowed) in enumerate([
        ('09:08','36','A','14','✓   В истории'),('09:37','88','B','21','✓   В истории'),
        ('10:00','61','A','14','×   Одновременно'),('10:00','92','A','14','Целевая операция'),
        ('10:02','40','A','14','×   Позже')]):
        y=1.94-.43*j
        box(ax,4.5,y,8.94,.39,'',fill=('#DDF2ED' if j==3 else pale if j%2==0 else '#FFFFFF'))
        for x,t in zip([.67,2.1,3.54,5.05,7.38],[when,amount,key,address,allowed]):
            ax.text(x,y,t,ha='center',va='center',color=(teal if j<2 else red) if x>7 and j!=3 else ink,
                    weight='bold' if j==3 else 'normal')
    save('events')
    ax=board(3.0)
    for k,(g,rule,color) in enumerate([('G0','Одно поле',blue),('G2','Пара полей',teal),('G4','Редкость',ochre)]):
        x=1.5+3*k
        ax.text(x,2.77,g+'   '+rule,weight='bold',color=color,ha='center',size=12)
        for i,t in enumerate(['A  ·  14','B  ·  14','A  ·  21']):
            xp=x+(.94*(i-1))
            box(ax,xp,2.28,.86,.41,t,bold=(i==0))
            if k!=1 or not i:
                arrow(ax,(xp,2.05),(x+.22*(i-1),1.12),color, '--' if k==2 and i else '-')
        box(ax,x,.86,1.43,.47,'Цель   A  ·  14','white',color,11,True)
        ax.text(x,.25,['Три совпадения','Одна полная пара','Сумма весов полей'][k],ha='center',size=10.4)
        if k<2:ax.plot([x+1.5]*2,[.13,2.9],color=line,lw=1)
    save('edges')
    ax=board(2.82)
    box(ax,1.02,1.51,1.97,.83,'Текущая строка\nи время',bold=True)
    box(ax,4.0,2.23,1.85,.65,'CatBoost','white',ochre,12,True)
    box(ax,3.37,.80,1.91,.73,'Составные\nключи G2',teal,'#DDF2ED',11,True)
    box(ax,5.37,.8,1.50,.73,'Графовая\nсеть','white',teal,11,True)
    box(ax,7.69,1.53,2.31,.91,'Логистическая\nрегрессия','white',ink,12,True)
    arrow(ax,(2.00,1.73),(3.06,2.22),ochre)
    arrow(ax,(2.00,1.29),(2.42,.85),teal)
    ax.plot([2.0,5.37],[1.51,1.51],color=teal,lw=1.6)
    arrow(ax,(5.37,1.55),(5.37,1.16),teal)
    arrow(ax,(4.32,.8),(4.62,.8),teal)
    arrow(ax,(4.93,2.23),(6.56,1.76),ochre)
    arrow(ax,(6.12,.8),(6.65,1.08),teal)
    ax.text(5.78,2.40,'Логит бустинга',ha='center',color=ochre)
    ax.text(5.83,.13,'Логит сети',ha='center',color=teal)
    ax.text(1.09,.12,'Прошлые строки',ha='center',color=slate)
    arrow(ax,(2.00,.20),(2.65,.43))
    arrow(ax,(7.7,1.06),(7.7,.64))
    ax.text(7.7,.32,'Итоговый риск',ha='center',weight='bold')
    save('hybrid')
    ax=board(2.35)
    for y,header,cells in [
        (1.72,'Базовое сравнение',[('0–60 %','Обучение'),('60–65 %','Настройка'),('65–80 %','Проверка'),('80–100 %','Тест')]),
        (.55,'Стекинг',[('0–48 %','Базы'),('48–51 %','Эпоха'),('51–54 %','Стекинг'),('54–60 %','Контроль'),('60–80 %','Проверка'),('80–100 %','Тест')])]:
        ax.text(.05,y+.40,header,va='bottom',weight='bold')
        w=8.9/len(cells)
        for i,(l1,l2) in enumerate(cells):
            color=ink if i==len(cells)-1 else teal if l2=='Стекинг' else blue if i==0 else pale
            box(ax,.05+w*(i+.5),y,w-.075,.64,l1+'\n'+l2,ink if color==pale else 'white',color,10.5)
    save('protocol')


def headline():
    fig,ax=basic(3.25)
    ax.set_xlim(-.52,2.52)
    ax.set_ylim(.426,.451)
    ax.set_yticks([.428,.432,.436,.440,.444,.448])
    ax.set_ylabel('Средняя AP')
    ax.grid(axis='x',visible=False)
    ax.set_xticks(range(3),[p[2] for p in pipeline],fontsize=11.4,weight='bold')
    values=[mean(vector(m,p)) for m,p,_ in pipeline]
    for i,(v,c) in enumerate(zip(values,palette)):
        if i:
            prev=values[i-1]
            ax.plot([i-1,i,i],[prev,prev,v],color=c,lw=2.1,linestyle='--',zorder=1)
            ax.text(i-.50,prev+.0013,fmt(v-prev,signed=True),ha='center',weight='bold',color=c,size=13)
            ax.text(i-.50,prev-.0019,['','Сеть и метамодель','Сообщения G2'][i],ha='center',size=10.3,color=c)
        ax.scatter(i,v,c=c,marker=markers[i],s=103,zorder=3)
        ax.text(i,v+.002,fmt(v),ha='center',color=c,weight='bold',size=15)
    save('gain')


def structure(talk=False):
    fig,axes=basic(2.85 if talk else 3.2,2,width_ratios=[1.35,1])
    subset=[graphs[i] for i in [0,1,2,4]] if talk else graphs
    labels=['G0  Поле','G1  Фильтр','G2  Ключ','G4  Редкость'] if talk else [r['graph'] for r in graphs]
    for j,ax in enumerate(axes):
        values=[100*(float(g['fraud_root_weighted']) if not j else 1-float(g['isolated_fraction'])) for g in subset]
        ax.set_yticks(range(len(labels)),labels if not j or not talk else [r['graph'] for r in subset])
        ax.set_ylim(len(labels)-.4,-.65)
        ax.grid(axis='y',visible=False)
        ax.set_xlim(0,29 if not j else 121)
        ax.set_xticks([0,5,10,15,20,25] if not j else [0,25,50,75,100])
        ax.set_title(['Доля мошеннических соседей, %','Охват историей, %'][j],loc='left',pad=10)
        for i,v in enumerate(values):
            color=teal if i==2 else blue if i==0 else ochre if subset[i]['graph']=='G4' else slate
            ax.barh(i,v,.48,color=color)
            ax.text(v+(.45 if not j else 1.5),i,fmt(v,2 if not j else 1),va='center',
                    color=color,weight='bold' if i in (0,2) else 'normal')
    save('structure_talk' if talk else 'structure')


def architecture():
    fig,axes=basic(2.95,3)
    a=[r for r in trials if r['stage']=='A']
    for ax,axis,label in zip(axes,['width','depth','fanout'],['Ширина','Глубина','Соседей на тип']):
        for role,c,symbol,mode in [('neighbor',blue,'o','-'),('hybrid',teal,'^','--')]:
            data=sorted((int(r['search_value']),float(r['average_precision'])) for r in a
                        if r['search_role']==role and r['search_axis']==axis and
                        (axis!='depth' or r['depth_sharing']=='shared'))
            if not data:
                continue
            x,y=zip(*data)
            ax.plot(range(len(x)),y,mode,marker=symbol,c=c,label='Full GNN' if role=='hybrid' else 'Neighbor-only')
            ax.set_xticks(range(len(x)),x,fontsize=9)
        ax.set_xlabel(label)
    axes[0].set_ylabel('AP на валидации')
    axes[0].legend(loc='best',fontsize=8.5)
    save('search')
    fig,axes=basic(2.60,2)
    for model,color,mark,mode,name in [('matched_root',blue,'s','--','Root-only'),('neighbor_only',teal,'o','-','Neighbor-only')]:
        data=sorted([r for r in curves if r['stage']=='C' and r['seed']=='42' and r['model']==model],key=lambda r:int(r['epoch']))
        for ax,field,label in zip(axes,['train_loss','val_ap'],['Потери на обучении','AP при выборе эпохи']):
            x,y=samples(data,'epoch'),samples(data,field)
            ax.plot(x,y,mode,marker=mark,color=color,label=name,ms=4)
            ax.set(xlabel='Эпоха',ylabel=label,xticks=x)
            if field=='val_ap':
                idx=int(data[0]['best_epoch'])-1
                ax.scatter(x[idx],y[idx],s=111,facecolors='none',edgecolors=ink,lw=1.4)
    axes[0].legend()
    save('learning')


def scale(talk=False):
    fig,ax=basic(3.2)
    budgets=['16384','32768','65536','131072','262144','full']
    for model,name,c,mark,ls in [('catboost_raw','CatBoost',ochre,'s','-'),('lightgbm_history','LightGBM + история',red,'D',':'),
                                 ('full_gnn','Full GNN',teal,'o','-'),('neighbor_only','Neighbor-only',blue,'^','--')]:
        if talk and model not in ('catboost_raw','full_gnn'):
            continue
        values=[vector(model,'baseline' if b=='full' else 'scale',b)[0] for b in budgets]
        ax.plot(range(6),values,color=c,label=name,marker=mark,ls=ls)
    ax.set_xticks(range(6),[f'{int(n):,}'.replace(',',' ') for n in budgets[:-1]+[stats['splits']['train']['n']]])
    ax.set(xlabel='Обучающие метки',ylabel='AP на тесте')
    ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1.01),fontsize=10)
    save('scale_talk' if talk else 'scale')


def forest():
    for key,models in [('messages',[(net,local,'Сеть G2  −  корень','65536'),
                        ('full_gnn','full_entity_matched','Full  −  Entity, 354 тыс.','full'),
                        ('full_gnn','full_entity_matched','Full  −  Entity, 65 тыс.','65536'),
                        ('neighbor_only','neighbor_root_matched','Neighbor  −  Root, 354 тыс.','full')]),
                       ('stack',[(stack,cat,'Графовый  −  CatBoost','65536'),
                        (root,cat,'Корневой  −  CatBoost','65536'),(stack,root,'Графовый  −  корневой','65536')])]:
        fig,ax=basic(2.9)
        ax.axvline(0,color=ink,lw=1.15)
        ax.set_yticks(range(len(models)),[r[2] for r in models],fontsize=10.6)
        ax.set_ylim(len(models)-.45,-.58)
        ax.set_xlabel('Разность AP на тесте')
        ax.grid(axis='y',visible=False)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:fmt(x,3)))
        ax.xaxis.set_major_locator(MaxNLocator(6))
        for i,(model,ref,_,budget) in enumerate(models):
            for d,dy,c,mark in [(1,-.12,teal,'o'),(7,.12,blue,'s')]:
                v,low,high=contrast(model,ref,budget,days=d)
                ax.errorbar(v,i+dy,xerr=[[v-low],[high-v]],fmt=mark,color=c,ms=6,capsize=4,lw=1.8,
                            label=('Сутки' if d==1 else 'Неделя') if not i else None)
        ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.0))
        save(key)
    fig,ax=basic(2.52)
    ax.set_yticks(range(3),['1–1 000','1 001–5 000','После 5 000'],fontsize=12)
    ax.grid(axis='y',visible=False)
    ax.axvline(0,color=ink,lw=1)
    ax.set_ylim(2.52,-.52)
    ax.set_xlim(-.0047,.008)
    ax.set_xlabel('Вклад диапазона позиций в разность AP')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:fmt(x,3)))
    for i,v in enumerate(segments):
        c=teal if v>0 else red
        ax.barh(i,v,.48,color=c)
        ax.text(v+np.sign(v)*.00022,i,fmt(v,signed=True),weight='bold',color=c,va='center',
                ha='left' if v>0 else 'right',size=12)
    save('ranks')


def frontier(talk=False):
    fig,ax=basic(3.2)
    for i,(model,stage,label) in enumerate(pipeline if talk else pipeline+[
            ('catboost_rare_history','hybrids','CatBoost + G4'),
            ('cat_correction_rare_w05','hybrids','Поправка G4')]):
        x=mean(vector(model,stage,key='inference_s'))
        y=mean(vector(model,stage))
        if not i:pts=[]
        pts.append((x,y))
        ax.scatter(x,y,s=78,marker=(markers+['D','X'])[i],color=(palette+[ochre,red])[i],zorder=3)
        ax.annotate(label,(x,y),xytext=[(-4,14),(0,10),(-5,10),(6,-15),(-4,8)][i],
                    textcoords='offset points',ha=['center','center','right','left','right'][i])
    ax.set(xlabel='Оценка времени на весь тест, с',ylabel='Средняя AP',ylim=(.382,.454),xlim=(1.5,13))
    if talk:
        ax.set(ylim=(.429,.448),xlim=(1.5,11))
    front=[p for p in sorted(pts) if not any(x<=p[0] and y>p[1] for x,y in pts)]
    ax.plot(*zip(*front),ls='--',lw=1.45,c=slate)
    save('pareto_talk' if talk else 'pareto')


def operating():
    data=checks['small']
    if not data:
        return
    fig,axes=basic(3.18,2)
    for i,(arm,title) in enumerate([('cat','CatBoost'),('root','Корневой'),('G2','Графовый'),('augmented','CatBoost + метки')]):
        hits=[r['results'][arm]['hits'] for r in data]
        k=np.array([int(t) for t in hits[0] if int(t)>=100])
        pos=np.mean([[h[str(n)] for n in k] for h in hits],axis=0)
        for j,ax in enumerate(axes):
            ax.plot(k,pos/(k if not j else stats['splits']['test']['positive']),label=title,marker=(markers+['d'])[i],
                    ms=4,ls=[':','--','-','-.'][i],color=(palette+[red])[i],lw=1.65)
            ax.set(xscale='log',xlabel='Число проверок',ylabel=['Точность','Полнота'][j])
            ax.set_xticks([100,300,1000,3000,10000],['100','300','1 000','3 000','10 000'],fontsize=10)
            ax.minorticks_off()
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc='lower center',bbox_to_anchor=(.5,1.0),fontsize=10)
    save('operating')


if __name__ == '__main__':
    diagrams()
    headline()
    structure()
    architecture()
    scale()
    forest()
    frontier()
    structure(talk=True)
    scale(talk=True)
    frontier(talk=True)
    operating()
