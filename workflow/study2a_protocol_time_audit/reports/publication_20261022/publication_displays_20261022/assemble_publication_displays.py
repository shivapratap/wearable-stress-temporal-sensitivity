#!/usr/bin/env python3
"""Assemble tables and vector/raster displays from frozen Study 2A outputs only."""
import csv, math
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[4]
R=ROOT/'study2a_protocol_time_audit/reports/generated'
PUB=ROOT/'study2a_protocol_time_audit/reports/publication_20261022'
SIM=PUB/'minimal_simulation_20261022/production_run_20261022'
HR=PUB/'hr_free_sensitivity_20261022'
OUT=Path(__file__).resolve().parent
OUT.mkdir(parents=True,exist_ok=True)
BOOT=10000; SEED=2027
COLORS={'primary':'#1f4e79','adjusted':'#cf5a37','hrfree':'#278b7d','shuffle':'#8b8b8b'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,'legend.fontsize':7,'pdf.fonttype':42,'ps.fonttype':42})

def read(p):
    with open(p,newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def write(p,rows):
    if not rows: raise RuntimeError(f'no rows: {p}')
    with open(p,'w',newline='',encoding='utf-8') as f:
        fields=list(dict.fromkeys(k for row in rows for k in row))
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
def val(x):return float(x) if x not in ('',None) else math.nan
def boot_ci(xs,seed=SEED):
    x=np.asarray(xs,float); rng=np.random.default_rng(seed); ix=rng.integers(0,len(x),size=(BOOT,len(x))); b=x[ix].mean(axis=1)
    return float(x.mean()),float(np.percentile(b,2.5)),float(np.percentile(b,97.5))
def fmt(x):return f'{float(x):.12g}'

# Read current validated evidence; rows remain separate by dataset and representation.
s2=read(R/'STAGE2_SUMMARY_METRICS.csv'); s4=read(R/'STAGE4_SUMMARY_METRICS.csv')
s2_by={(x['dataset'],x['metric']):x for x in s2}; s4_by={(x['dataset'],x['metric']):x for x in s4}
p2=read(R/'STAGE2_PER_PARTICIPANT_METRICS.csv'); p4=read(R/'STAGE4_PER_PARTICIPANT_METRICS.csv')
hfmetrics=read(HR/'primary_participant_metrics.csv'); hfcis=read(HR/'paired_comparisons_bootstrap.csv')
hfcis_by={(x['dataset'],x['endpoint']):x for x in hfcis}
DATA={'WESAD':(15,400),'Non-EEG':(20,139)}
metrics_out=[]
for d,(n,w) in DATA.items():
  for rep in ('3_signal','EDA+temperature'):
    for met in ('balanced_accuracy','auroc'):
      if rep=='3_signal':
        old=val(s2_by[d,met]['equal_participant_mean']); new=val(s4_by[d,met]['nuisance_removed_equal_participant_mean']); delta=val(s4_by[d,met]['mean_delta'])
        dcilo=val(s4_by[d,met]['delta_ci_2.5']);dcihi=val(s4_by[d,met]['delta_ci_97.5'])
        origci=(val(s2_by[d,met]['ci_2.5']),val(s2_by[d,met]['ci_97.5']))
        vals2=[val(x[met]) for x in p2 if x['dataset']==d]
        vals4=[val(x[f'nuisance_removed_{met}']) for x in p4 if x['dataset']==d]
        _,nlo,nhi=boot_ci(vals4)
      else:
        rs=[x for x in hfmetrics if x['dataset']==d]
        oldkey=f'hr_free_original_{met}';newkey=f'hr_free_adjusted_{met}'
        old=float(np.mean([val(x[oldkey]) for x in rs]));new=float(np.mean([val(x[newkey]) for x in rs]))
        c1=hfcis_by[d,oldkey]; c2=hfcis_by[d,newkey]; cd=hfcis_by[d,f'hr_free_delta_{"ba" if met=="balanced_accuracy" else "auroc"}']
        origci=(val(c1['ci_2.5']),val(c1['ci_97.5'])); nlo,nhi=val(c2['ci_2.5']),val(c2['ci_97.5']);delta=val(cd['equal_participant_mean']);dcilo, dcihi=val(cd['ci_2.5']),val(cd['ci_97.5'])
      if rep=='3_signal':
        assert abs(old-val(s2_by[d,met]['equal_participant_mean']))<1e-10
        assert abs(new-val(s4_by[d,met]['nuisance_removed_equal_participant_mean']))<1e-10
        assert abs(delta-val(s4_by[d,met]['mean_delta']))<1e-10
      metrics_out.append({'section':'primary_classification','dataset':d,'representation':rep,'endpoint':met,'n_participants':n,'n_windows':w,'original_equal_participant_mean':fmt(old),'original_participant_bootstrap_ci_low':fmt(origci[0]),'original_participant_bootstrap_ci_high':fmt(origci[1]),'adjusted_equal_participant_mean':fmt(new),'adjusted_participant_bootstrap_ci_low':fmt(nlo),'adjusted_participant_bootstrap_ci_high':fmt(nhi),'paired_adjusted_minus_original':fmt(delta),'paired_change_ci_low':fmt(dcilo),'paired_change_ci_high':fmt(dcihi),'reference_mean':'','reference_ci_low':'','reference_ci_high':'','reference_replicates':'','uncertainty':'Participant bootstrap; 10,000 resamples; percentile 2.5-97.5%; paired changes use same participant resamples','source_paths':('reports/generated/STAGE2_SUMMARY_METRICS.csv; reports/generated/STAGE4_SUMMARY_METRICS.csv; reports/generated/STAGE2_PER_PARTICIPANT_METRICS.csv; reports/generated/STAGE4_PER_PARTICIPANT_METRICS.csv' if rep=='3_signal' else 'reports/publication_20261022/hr_free_sensitivity_20261022/primary_participant_metrics.csv; reports/publication_20261022/hr_free_sensitivity_20261022/paired_comparisons_bootstrap.csv')})

# Shuffle reference, as the frozen Stage 5 operation-specific comparison, not a causal null.
shuf=read(R/'STAGE5_SHUFFLED_SUMMARY.csv')
for d in DATA:
 q=next(x for x in shuf if x['dataset']==d and x['metric']=='balanced_accuracy')
 metrics_out.append({'section':'shuffle_reference','dataset':d,'representation':'3_signal','endpoint':'paired adjusted_minus_original_BA','n_participants':DATA[d][0],'n_windows':DATA[d][1],'original_equal_participant_mean':fmt(q['real_stage4_minus_stage2_delta']),'original_participant_bootstrap_ci_low':'','original_participant_bootstrap_ci_high':'','adjusted_equal_participant_mean':'','adjusted_participant_bootstrap_ci_low':'','adjusted_participant_bootstrap_ci_high':'','paired_adjusted_minus_original':fmt(q['real_stage4_minus_stage2_delta']),'paired_change_ci_low':'','paired_change_ci_high':'','reference_mean':fmt(q['shuffled_mean_delta']),'reference_ci_low':fmt(q['shuffled_ci_2.5']),'reference_ci_high':fmt(q['shuffled_ci_97.5']),'reference_replicates':q['repetitions'],'uncertainty':'500 within-participant shuffled-time reference repetitions; empirical 2.5-97.5% range; reported one-sided rank p is (1+k)/501','source_paths':'reports/generated/STAGE5_SHUFFLED_SUMMARY.csv'})

# Simulation calibration: group the frozen repetition-level equal-participant outcomes.
rep=read(SIM/'repetition_metrics.csv')
main=[x for x in rep if x['generator'] in ('condition_only','linear_time_only')]
groups=defaultdict(list)
for x in main:groups[(x['dataset'],x['schedule'],x['generator'],x['arm'])].append(x)
simout=[]
for (d,s,g,a),xs in sorted(groups.items()):
  keys=('original_equal_participant_BA','arm_equal_participant_BA','mean_paired_change_BA','original_equal_participant_AUROC','arm_equal_participant_AUROC','mean_paired_change_AUROC')
  outrow={'section':'simulation_calibration','dataset':d,'schedule':s,'signal_origin':g,'arm':a,'repetitions':len(xs),'n_participants':int(xs[0]['participants']),'n_windows':('400' if d=='WESAD' else '139')}
  for k in keys:
    z=np.asarray([val(x[k]) for x in xs]); base=k.replace('equal_participant','mean')
    outrow[k+'_mean']=fmt(z.mean());outrow[k+'_MC_SD']=fmt(z.std(ddof=1));outrow[k+'_MC_SE']=fmt(z.std(ddof=1)/math.sqrt(len(z)))
  outrow['uncertainty']='Monte Carlo SD/SE across repetitions; conditional on fixed audited cohort/schedule; not participant bootstrap'
  outrow['source_paths']='reports/publication_20261022/minimal_simulation_20261022/production_run_20261022/repetition_metrics.csv; summary.csv'
  simout.append(outrow)

# Keep zero-signal controls in supporting table, not the main figure.
zero=defaultdict(list)
for x in rep:
  if x['generator']=='zero_signal':zero[(x['dataset'],x['schedule'],x['arm'])].append(x)
zeroout=[]
for (d,s,a),xs in sorted(zero.items()):
 row={'dataset':d,'schedule':s,'signal_origin':'zero_signal_control','arm':a,'repetitions':len(xs),'n_participants':xs[0]['participants'],'n_windows':'400' if d=='WESAD' else '139'}
 for k in ('arm_equal_participant_BA','mean_paired_change_BA','arm_equal_participant_AUROC','mean_paired_change_AUROC'):
  z=np.asarray([val(x[k]) for x in xs]);row[k+'_mean']=fmt(z.mean());row[k+'_MC_SD']=fmt(z.std(ddof=1));row[k+'_MC_SE']=fmt(z.std(ddof=1)/math.sqrt(len(z)))
 row['uncertainty']='Monte Carlo SD/SE across 10 zero-signal repetitions; implementation control, not exact-chance requirement'
 row['source_paths']='reports/publication_20261022/minimal_simulation_20261022/production_run_20261022/repetition_metrics.csv; summary.csv'
 zeroout.append(row)

# Historical and HR-free relaxation score summaries and paired block changes.
fullblock=read(R/'STAGE2_NONEEG_RELAXATION_BLOCK_SUMMARY.csv')
fullpaired=read(R/'STAGE2_NONEEG_RELAXATION_PAIRED_SUMMARY.csv')
fullcounts=read(R/'STAGE2_NONEEG_RELAXATION_WINDOW_COUNTS.csv')
hfcblock=read(HR/'challenge_participant_block_summaries.csv')
hfcpaired=read(HR/'challenge_paired_participant_changes.csv')
challenge_out=[]
for repname,blocks,pairs in (('3_signal',fullblock,fullpaired),('EDA+temperature',hfcblock,hfcpaired)):
 for b in ('Relax_1','Relax_2','Relax_3','Relax_4'):
  q=next(x for x in blocks if x['block_id']==b)
  nwin=sum(int(x['eligible_diagnostic_windows']) for x in fullcounts if x['block_id']==b) if repname=='3_signal' else sum(int(x['n_windows']) for x in hfcblock if x['block_id']==b)
  mean_key='participant_mean_probability_mean' if repname=='3_signal' else 'hr_free_mean_score'
  lo_key='participant_mean_probability_ci_2.5' if repname=='3_signal' else None
  if repname=='3_signal':est=val(q[mean_key]);lo=val(q[lo_key]);hi=val(q['participant_mean_probability_ci_97.5'])
  else:
   cq=next(x for x in hfcis if x['dataset']=='Non-EEG_challenge' and x['endpoint']==f'{b}_hr_free_mean_score');est=val(cq['equal_participant_mean']);lo=val(cq['ci_2.5']);hi=val(cq['ci_97.5'])
  challenge_out.append({'section':'relaxation_block_score','dataset':'Non-EEG','representation':repname,'comparison':b,'endpoint':'equal-participant mean of participant mean score','n_participants':20,'n_windows':nwin,'estimate':fmt(est),'ci_low':fmt(lo),'ci_high':fmt(hi),'uncertainty':'Participant bootstrap; 10,000 resamples; percentile 2.5-97.5%','source_paths':('reports/generated/STAGE2_NONEEG_RELAXATION_BLOCK_SUMMARY.csv' if repname=='3_signal' else 'reports/publication_20261022/hr_free_sensitivity_20261022/paired_comparisons_bootstrap.csv')})
  if repname=='3_signal':
   med=val(q['participant_median_probability_mean']);mlo=val(q['participant_median_probability_ci_2.5']);mhi=val(q['participant_median_probability_ci_97.5'])
  else:
   mq=next(x for x in hfcis if x['dataset']=='Non-EEG_challenge' and x['endpoint']==f'{b}_hr_free_median_score');med=val(mq['equal_participant_mean']);mlo=val(mq['ci_2.5']);mhi=val(mq['ci_97.5'])
  challenge_out.append({'section':'relaxation_block_score','dataset':'Non-EEG','representation':repname,'comparison':b,'endpoint':'equal-participant mean of participant median score','n_participants':20,'n_windows':nwin,'estimate':fmt(med),'ci_low':fmt(mlo),'ci_high':fmt(mhi),'uncertainty':'Participant bootstrap; 10,000 resamples; percentile 2.5-97.5%','source_paths':('reports/generated/STAGE2_NONEEG_RELAXATION_BLOCK_SUMMARY.csv' if repname=='3_signal' else 'reports/publication_20261022/hr_free_sensitivity_20261022/paired_comparisons_bootstrap.csv')})
 for b in ('Relax_2','Relax_3','Relax_4'):
  if repname=='3_signal':
   q=next(x for x in pairs if x['comparison_block']==b)
   est=val(q['mean_difference_equal_participant_mean']);lo=val(q['mean_difference_ci_2.5']);hi=val(q['mean_difference_ci_97.5'])
  else:
   q=next(x for x in hfcis if x['dataset']=='Non-EEG_challenge_paired' and x['endpoint']==f'{b}_minus_Relax_1_hr_free_mean_score_change')
   est=val(q['equal_participant_mean']);lo=val(q['ci_2.5']);hi=val(q['ci_97.5'])
  challenge_out.append({'section':'relaxation_paired_change','dataset':'Non-EEG','representation':repname,'comparison':f'{b}-Relax_1','endpoint':'paired participant mean-score change','n_participants':20,'n_windows':'block-specific; see block rows','estimate':fmt(est),'ci_low':fmt(lo),'ci_high':fmt(hi),'uncertainty':'Paired participant bootstrap; 10,000 resamples; percentile 2.5-97.5%','source_paths':('reports/generated/STAGE2_NONEEG_RELAXATION_PAIRED_SUMMARY.csv' if repname=='3_signal' else 'reports/publication_20261022/hr_free_sensitivity_20261022/paired_comparisons_bootstrap.csv')})
  if repname=='3_signal':
   mq=next(x for x in pairs if x['comparison_block']==b);med=val(mq['median_difference_equal_participant_mean']);mlo=val(mq['median_difference_ci_2.5']);mhi=val(mq['median_difference_ci_97.5'])
  else:
   mq=next(x for x in hfcis if x['dataset']=='Non-EEG_challenge_paired' and x['endpoint']==f'{b}_minus_Relax_1_hr_free_median_score_change');med=val(mq['equal_participant_mean']);mlo=val(mq['ci_2.5']);mhi=val(mq['ci_97.5'])
  challenge_out.append({'section':'relaxation_paired_change','dataset':'Non-EEG','representation':repname,'comparison':f'{b}-Relax_1','endpoint':'paired participant median-score change','n_participants':20,'n_windows':'block-specific; see block rows','estimate':fmt(med),'ci_low':fmt(mlo),'ci_high':fmt(mhi),'uncertainty':'Paired participant bootstrap; 10,000 resamples; percentile 2.5-97.5%','source_paths':('reports/generated/STAGE2_NONEEG_RELAXATION_PAIRED_SUMMARY.csv' if repname=='3_signal' else 'reports/publication_20261022/hr_free_sensitivity_20261022/paired_comparisons_bootstrap.csv')})

write(OUT/'PUBLICATION_RESULTS_TABLE.csv',metrics_out+simout+challenge_out)
write(OUT/'ZERO_SIGNAL_SUPPORT.csv',zeroout)
write(OUT/'RELAXATION_CHALLENGE_TABLE.csv',challenge_out)

# Figure 1: absolute performance and paired deltas, with Stage 5 reference range.
fig,axs=plt.subplots(2,2,figsize=(7.25,5.35))
reps=['3_signal','EDA+temperature']; rep_label={'3_signal':'3-signal primary','EDA+temperature':'EDA+temp sensitivity'}
for row,met in enumerate(('balanced_accuracy','auroc')):
 ax=axs[row,0]; ad=axs[row,1]
 for di,d in enumerate(DATA):
  for ri,repn in enumerate(reps):
   q=next(x for x in metrics_out if x['section']=='primary_classification' and x['dataset']==d and x['representation']==repn and x['endpoint']==met)
   x=di*3.5+ri*1.4; color=COLORS['primary'] if repn=='3_signal' else COLORS['hrfree']
   for shift,est,lo,hi,marker,c in ((-.12,val(q['original_equal_participant_mean']),val(q['original_participant_bootstrap_ci_low']),val(q['original_participant_bootstrap_ci_high']),'o',color),(.12,val(q['adjusted_equal_participant_mean']),val(q['adjusted_participant_bootstrap_ci_low']),val(q['adjusted_participant_bootstrap_ci_high']),'s',COLORS['adjusted'] if repn=='3_signal' else '#70b7a9')):
    ax.errorbar(x+shift,est,yerr=[[est-lo],[hi-est]],fmt=marker,color=c,ecolor=c,capsize=2,ms=4,label=None)
   ax.plot([x-.12,x+.12],[val(q['original_equal_participant_mean']),val(q['adjusted_equal_participant_mean'])],color=color,alpha=.45,lw=.8)
   delt=val(q['paired_adjusted_minus_original']); dlo=val(q['paired_change_ci_low']); dhi=val(q['paired_change_ci_high'])
   ad.errorbar(x,delt,yerr=[[delt-dlo],[dhi-delt]],fmt='o',color=color,capsize=2,ms=4)
  sq=next(x for x in shuf if x['dataset']==d and x['metric']==met)
  # Show Stage 5 range only on the primary representation's x position.
  ad.errorbar(di*3.5-.4,val(sq['shuffled_mean_delta']),yerr=[[val(sq['shuffled_mean_delta'])-val(sq['shuffled_ci_2.5'])],[val(sq['shuffled_ci_97.5'])-val(sq['shuffled_mean_delta'])]],fmt='D',color=COLORS['shuffle'],capsize=2,ms=3)
 ax.set_xticks([0,1.4,3.5,4.9]);ax.set_xticklabels(['WESAD\n3-signal','WESAD\nEDA+temp','Non-EEG\n3-signal','Non-EEG\nEDA+temp'],rotation=0,ha='center')
 ax.set_xlim(-.7,5.6);ax.set_ylabel('Participant-equal '+('BA' if met=='balanced_accuracy' else 'AUROC'))
 ax.set_title(('A' if row==0 else 'C')+'  '+('Balanced accuracy' if met=='balanced_accuracy' else 'AUROC'))
 ax.grid(axis='y',alpha=.2)
 ad.axhline(0,color='#555',lw=.8);ad.set_xticks([0,1.4,3.5,4.9]);ad.set_xticklabels(['WESAD\n3-signal','WESAD\nEDA+temp','Non-EEG\n3-signal','Non-EEG\nEDA+temp'],rotation=0,ha='center');ad.set_xlim(-.7,5.6)
 ad.set_ylabel('Adjusted - original');ad.set_title(('B' if row==0 else 'D')+'  Paired change; gray diamond = 500-shuffle range');ad.grid(axis='y',alpha=.2)
 if met=='balanced_accuracy':
  ax.axhline(.5,ls='--',lw=.8,color='#777');ax.set_ylim(.35,1.03);ad.set_ylim(-.56,.2)
 else: ax.set_ylim(.3,1.03);ad.set_ylim(-.7,.2)
fig.suptitle('Participant-held-out classification by representation',fontsize=11,y=.98)
fig.legend(handles=[Line2D([],[],marker='o',color=COLORS['primary'],linestyle='-',label='3-signal original'),Line2D([],[],marker='s',color=COLORS['adjusted'],linestyle='-',label='3-signal adjusted'),Line2D([],[],marker='o',color=COLORS['hrfree'],linestyle='-',label='EDA+temp original'),Line2D([],[],marker='s',color='#70b7a9',linestyle='-',label='EDA+temp adjusted'),Line2D([],[],marker='D',color=COLORS['shuffle'],linestyle='None',label='500-shuffle reference')],loc='lower center',bbox_to_anchor=(.5,.005),ncol=3,frameon=False)
fig.subplots_adjust(left=.10,right=.98,top=.85,bottom=.19,wspace=.36,hspace=.45)
fig.savefig(OUT/'Figure1_primary_temporal_sensitivity.pdf',bbox_inches='tight');fig.savefig(OUT/'Figure1_primary_temporal_sensitivity.png',dpi=300,bbox_inches='tight');plt.close(fig)

# Figure 2: synthetic known-origin calibration, absolute BA with Monte Carlo SE.
fig,axs=plt.subplots(2,2,figsize=(7.2,4.9),sharey=True)
armnames=('original','actual_time_adjusted','shuffled_time_adjusted');armshort=('original','actual-time adjusted','shuffled-time adjusted')
for di,d in enumerate(('WESAD','Non-EEG')):
 for si,sch in enumerate(('original','partially_counterbalanced')):
  ax=axs[di,si];
  for gi,gen in enumerate(('condition_only','linear_time_only')):
   xx=gi*1.75
   for ai,(arm,lab) in enumerate(zip(armnames,armshort)):
    xs=groups[d,sch,gen,arm]; z=np.asarray([val(x['arm_equal_participant_BA']) for x in xs]); mean=z.mean();se=z.std(ddof=1)/math.sqrt(len(z))
    ax.bar(xx+(ai-1)*.34,mean,width=.28,color=('#355f87','#cf5a37','#909090')[ai],yerr=se,capsize=2,label=lab if gi==0 else None)
   ax.text(xx,.04,f"Δactual {np.mean([val(x['mean_paired_change_BA']) for x in groups[d,sch,gen,'actual_time_adjusted']]):+.3f}",ha='center',fontsize=7)
  ax.axhline(.5,ls='--',color='#666',lw=.7);ax.set_xticks([0,1.75]);ax.set_xticklabels(['condition-only','linear-time-only']);ax.set_ylim(0,1.03);ax.set_title(f'{d} | {sch.replace("_"," ")}')
  ax.grid(axis='y',alpha=.18)
fig.text(.018,.5,'Equal-participant BA (mean +/- MC SE)',rotation=90,va='center',ha='left',fontsize=8)
fig.suptitle('Synthetic features: known signal origin, two schedules',fontsize=11,y=.98)
fig.legend(handles=[Line2D([],[],color='#355f87',marker='s',linestyle='None',label='original'),Line2D([],[],color='#cf5a37',marker='s',linestyle='None',label='actual-time adjusted'),Line2D([],[],color='#909090',marker='s',linestyle='None',label='shuffled-time adjusted')],loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.01))
fig.subplots_adjust(left=.09,right=.99,top=.86,bottom=.19,wspace=.08,hspace=.28)
fig.savefig(OUT/'Figure2_simulation_calibration.pdf',bbox_inches='tight');fig.savefig(OUT/'Figure2_simulation_calibration.png',dpi=300,bbox_inches='tight');plt.close(fig)

# Figure 3: individual participant-mean scores across relaxation blocks.
fullpred=read(R/'STAGE2_NONEEG_RELAXATION_PROBABILITIES.csv'); hfpred=read(HR/'challenge_heldout_predictions.csv')
block_order=('Relax_1','Relax_2','Relax_3','Relax_4'); context={'Relax_1':'R1 initial','Relax_2':'R2 physical','Relax_3':'R3 cognitive','Relax_4':'R4 emotional'}
fig,axs=plt.subplots(1,2,figsize=(7.3,3.6),sharey=True,constrained_layout=True)
for ax,data,title,scorecol in ((axs[0],fullpred,'3-signal primary','stress_probability'),(axs[1],hfpred,'EDA + temperature sensitivity','hr_free_stress_score')):
 g=defaultdict(list)
 for r in data:g[(r['participant'],r['block_id'])].append(val(r[scorecol]))
 ps=sorted({k[0] for k in g});
 for p in ps:ax.plot(range(4),[np.mean(g[p,b]) for b in block_order],color='#777',alpha=.22,lw=.7)
 for i,b in enumerate(block_order):
  zz=[np.mean(g[p,b]) for p in ps]
  if data is fullpred:q=next(x for x in read(R/'STAGE2_NONEEG_RELAXATION_BLOCK_SUMMARY.csv') if x['block_id']==b);m=val(q['participant_mean_probability_mean']);lo=val(q['participant_mean_probability_ci_2.5']);hi=val(q['participant_mean_probability_ci_97.5'])
  else:
   q=next(x for x in hfcis if x['dataset']=='Non-EEG_challenge' and x['endpoint']==f'{b}_hr_free_mean_score');m=val(q['equal_participant_mean']);lo=val(q['ci_2.5']);hi=val(q['ci_97.5'])
  ax.errorbar(i,m,yerr=[[m-lo],[hi-m]],fmt='o-',color='#bd4b35',lw=2,capsize=3,ms=4,zorder=5)
  nw=sum(1 for r in data if r['block_id']==b)
 ax.set_xticks(range(4));ax.set_xticklabels([f'{context[b]}\n(n={sum(1 for r in data if r["block_id"]==b)})' for b in block_order],rotation=0,ha='center')
 ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.set_ylim(-.02,1.02);ax.set_ylabel('Stress-classifier score' if ax is axs[0] else '')
fig.suptitle('Non-EEG relaxation challenge: participant means and equal-participant summaries',fontsize=10.5)
fig.savefig(OUT/'Figure3_relaxation_challenge.pdf',bbox_inches='tight');fig.savefig(OUT/'Figure3_relaxation_challenge.png',dpi=300,bbox_inches='tight');plt.close(fig)

# Formatted table for quick review (full source-linked detail remains in CSV).
lines=['# Publication results table','', 'Primary participant-held-out classification (539 windows; 35 participants total). Values are equal-participant means; intervals are percentile participant bootstrap CIs, 10,000 resamples. Paired-change CIs are calculated from paired participant values, not from marginal intervals.','', '| Dataset | Features | Participants / windows | BA original (95% CI) | BA adjusted (95% CI) | Paired BA change (95% CI) | AUROC original (95% CI) | AUROC adjusted (95% CI) | Paired AUROC change (95% CI) |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
for d in DATA:
 for repn in reps:
  b=next(x for x in metrics_out if x['section']=='primary_classification' and x['dataset']==d and x['representation']==repn and x['endpoint']=='balanced_accuracy');a=next(x for x in metrics_out if x['section']=='primary_classification' and x['dataset']==d and x['representation']==repn and x['endpoint']=='auroc')
  lines.append(f"| {d} | {rep_label[repn]} | {DATA[d][0]} / {DATA[d][1]} | {float(b['original_equal_participant_mean']):.3f} ({float(b['original_participant_bootstrap_ci_low']):.3f}, {float(b['original_participant_bootstrap_ci_high']):.3f}) | {float(b['adjusted_equal_participant_mean']):.3f} ({float(b['adjusted_participant_bootstrap_ci_low']):.3f}, {float(b['adjusted_participant_bootstrap_ci_high']):.3f}) | {float(b['paired_adjusted_minus_original']):+.3f} ({float(b['paired_change_ci_low']):+.3f}, {float(b['paired_change_ci_high']):+.3f}) | {float(a['original_equal_participant_mean']):.3f} ({float(a['original_participant_bootstrap_ci_low']):.3f}, {float(a['original_participant_bootstrap_ci_high']):.3f}) | {float(a['adjusted_equal_participant_mean']):.3f} ({float(a['adjusted_participant_bootstrap_ci_low']):.3f}, {float(a['adjusted_participant_bootstrap_ci_high']):.3f}) | {float(a['paired_adjusted_minus_original']):+.3f} ({float(a['paired_change_ci_low']):+.3f}, {float(a['paired_change_ci_high']):+.3f}) |")
lines += ['', 'The 500 shuffled-time comparison is an operation-specific reference, not a causal test. Simulation SD/SE values are Monte Carlo variation conditional on the fixed schedules; they are not participant bootstrap uncertainty. The relaxation challenge reports uncalibrated classifier scores, not stress labels. See the full-precision CSVs for source paths, all simulation arms, challenge endpoints, and zero-signal controls.','']
(OUT/'PUBLICATION_RESULTS_TABLE.md').write_text('\n'.join(lines),encoding='utf-8')
print(f'primary rows={len(metrics_out)}; simulation rows={len(simout)}; zero controls={len(zeroout)}; challenge rows={len(challenge_out)}')
