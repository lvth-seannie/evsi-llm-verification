from pathlib import Path
import hashlib, platform, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA = Path('data')  # change only this path if your CSVs are elsewhere
FIG = Path('figures'); FIG.mkdir(exist_ok=True)
TAB = Path('tables'); TAB.mkdir(exist_ok=True)
sns.set_theme(style='whitegrid', context='notebook', palette='colorblind')
pd.set_option('display.max_columns', 30)
pd.set_option('display.width', 180)
pd.set_option('display.max_rows', 60)
def table(x, name):
    x.to_csv(TAB / (name + '.csv'), index=False)
    print(x.to_string(index=False))
def finish(name):
    plt.tight_layout()
    plt.savefig(FIG / (name + '.png'), dpi=160, bbox_inches='tight')
    plt.show()
    plt.close('all')
b = pd.read_csv(DATA / 'evsi_baseline_dt.csv')
g = pd.read_csv(DATA / 'feasibility_grid.csv')
params = pd.read_csv(DATA / 'parameter_table.csv')
b['date'] = pd.to_datetime(b['date'], errors='raise')
manifest = pd.DataFrame([{'file':p.name, 'bytes':p.stat().st_size,
    'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(DATA.iterdir()) if p.is_file()])
table(manifest, 'input_manifest')
print('Runtime:', platform.python_version(), 'pandas',pd.__version__,'numpy',np.__version__)

inventory = pd.DataFrame([{'file':name,'rows':len(d),'columns':d.shape[1],
    'missing_cells':int(d.isna().sum().sum()),'duplicate_full_rows':int(d.duplicated().sum())}
    for name,d in [('baseline',b),('feasibility grid',g),('parameter metadata',params)]])
table(inventory,'inventory')
profile = pd.DataFrame({'column':b.columns,'dtype':b.dtypes.astype(str).values,
    'missing':b.isna().sum().values,'distinct':b.nunique().values})
table(profile,'baseline_profile')
key_dups = int(b.duplicated(['date','dest_iso3']).sum())
print('Duplicate date-destination keys:',key_dups)
assert key_dups == 0 and not b.isna().any().any()
assert b.groupby('date').dest_iso3.nunique().eq(b.dest_iso3.nunique()).all()
assert (b['year'] == b.date.dt.year).all()
assert (b.blk == b.date.dt.strftime('%Y-%m')).all()
assert (b.short_state_dely < b.long_state_dely).all()
assert b[['rel','p_late','dec_frac']].ge(0).all().all() and b[['rel','p_late','dec_frac']].le(1).all().all()
date_cols = ['sea_fr','rel','p_late','late_extra']
assert b.groupby('date')[date_cols].nunique().eq(1).all().all()
assert b.groupby('blk')[['rel','p_late','late_extra']].nunique().eq(1).all().all()
assert b.groupby(['year','dest_iso3'])[['lt_m','lt_md']].nunique().eq(1).all().all()
assert b.groupby('dest_iso3').dest_country.nunique().eq(1).all()
formulas = {
 'total_transit_baseline = lt_m':(b.total_transit_baseline,b.lt_m,1e-9),
 'decision_moment = baseline × dec_frac':(b.decision_moment,b.total_transit_baseline*b.dec_frac,1e-9),
 'remaining = baseline − decision_moment':(b.remaining,b.total_transit_baseline-b.decision_moment,1e-9),
 'short_state_dely = remaining + late_extra (rounded)':(b.short_state_dely,b.remaining+b.late_extra,0.005000001),
 'long_state_dely = remaining + long_extra':(b.long_state_dely,b.remaining+b.long_extra,1e-9),
 'std_sea_frt_cost = sea_fr':(b.std_sea_frt_cost,b.sea_fr,1e-9),
 'exped_replc_cost = freight × exped_mult':(b.exped_replc_cost,b.std_sea_frt_cost*b.exped_mult,1e-9),
 'p_late = 1 − rel (rounded)':(b.p_late,1-b.rel,0.000500001)}
checks = pd.DataFrame([{'formula':name,'max_abs_error':float(abs(a-z).max()),
    'tolerance':tol,'pass':bool((abs(a-z)<=tol).all())} for name,(a,z,tol) in formulas.items()])
table(checks,'formula_checks'); assert checks['pass'].all()
assert np.allclose(b.short_state_dely,(b.remaining+b.late_extra).round(2))
assert np.allclose(b.p_late,(1-b.rel).round(3))
print('Constants:',b.columns[b.nunique().eq(1)].tolist())

params_v1 = params.copy()
params_v1.loc[params_v1.parameter.eq('short_state_dely'),'note'] = 'remaining plus late_extra, rounded to 2 decimals; days from the decision moment'
params_v1.loc[params_v1.parameter.eq('p_late'),'note'] = 'round(1 - rel, 3); global schedule non-reliability proxy, not the prior probability p of the long-delay state'
params_v1.to_csv(TAB/'parameter_table_eda_v1.csv',index=False)
print('Saved a metadata-only correction. No numeric parameters or original files changed.')

daily = b.sort_values('date').drop_duplicates('date').copy()
monthly = b.sort_values('date').drop_duplicates('blk').copy()
routes = b.drop_duplicates(['dest_iso3','year']).sort_values(['dest_iso3','year'])
print(f'{len(b):,} joined rows; {len(daily)} dates; {len(monthly)} months; {b.dest_iso3.nunique()} destinations; {len(routes)} destination-years.')
table(b.select_dtypes('number').describe().T.rename_axis('variable').reset_index(),'numeric_summary_joined_rows')
table(daily.groupby('year').agg(dates=('date','count'),min_freight=('sea_fr','min'),median_freight=('sea_fr','median'),mean_freight=('sea_fr','mean'),max_freight=('sea_fr','max')).reset_index(),'freight_by_year')
fig,ax=plt.subplots(2,3,figsize=(13,7))
for a,(frame,col,title) in zip(ax.flat,[(daily,'sea_fr','Freight: 500 dates (USD / container)'),(routes,'lt_m','Transit mean: 18 destination-years (days)'),(monthly,'p_late','Delay proxy: 24 months'),(monthly,'late_extra','Late-arrival delay: 24 months (days)'),(b,'short_state_dely','Short state: joined pool (days)'),(b,'long_state_dely','Long state: joined pool (days)')]):
    a.hist(frame[col],bins=min(25,frame[col].nunique()),color='#237a92',edgecolor='white');a.set_title(title,fontsize=10);a.set_ylabel('Count')
finish('01_distributions')
fig,axes=plt.subplots(3,1,figsize=(12,8),sharex=True)
axes[0].plot(daily.date,daily.sea_fr,color='#237a92');axes[0].set_ylabel('USD / container');axes[0].set_title('Empirical input series at their native aggregation levels')
month_edges = list(pd.to_datetime(monthly.blk + '-01')) + [pd.Timestamp('2025-01-01')]
axes[1].stairs(monthly.p_late,month_edges,baseline=None,color='#b25c38');axes[1].set_ylabel('Delay proxy')
axes[2].stairs(monthly.late_extra,month_edges,baseline=None,color='#675a9d');axes[2].set_ylabel('Delay (days)')
finish('02_time_series')

corr = pd.DataFrame([{'slice':str(label),'dates':len(x),'pearson_freight_p_late':x.sea_fr.corr(x.p_late)}
    for label,x in [('pooled',daily),*list(daily.groupby('year'))]])
table(corr,'freight_delay_correlations')
daily['change'] = daily.sea_fr.diff()
daily['abs_change'] = daily.change.abs()
daily['new_month'] = daily.blk.ne(daily.blk.shift())
changes=daily.iloc[1:].copy()
table(changes.groupby('new_month').agg(transitions=('change','size'),median_abs_change=('abs_change','median'),mean_abs_change=('abs_change','mean'),max_abs_change=('abs_change','max')).reset_index(),'month_boundary_changes')
table(changes.nlargest(10,'abs_change')[['date','blk','sea_fr','change','new_month']],'largest_freight_changes')
print('Lag-1 freight autocorrelation overall:',daily.sea_fr.autocorr())
print('Lag-1 freight autocorrelation by year:',{int(y):x.sea_fr.autocorr() for y,x in daily.groupby('year')})
fig,axes=plt.subplots(1,2,figsize=(12,4.5))
sns.scatterplot(data=daily,x='p_late',y='sea_fr',hue='year',palette=['#237a92','#b25c38'],alpha=.55,ax=axes[0]);axes[0].set(xlabel='Global delay proxy (rounded)',ylabel='Freight (USD / container)',title='Freight / delay association differs by year')
sns.boxplot(data=changes,x='new_month',y='abs_change',ax=axes[1]);axes[1].set(xlabel='First observed date of a new month',ylabel='Absolute change (USD / container)',title='Month-boundary changes')
finish('03_regimes_and_boundaries')

state = b.assign(short_late=b.short_state_dely>b.buf,long_late=b.long_state_dely>b.buf,
    buffer_between=(b.short_state_dely<=b.buf)&(b.buf<b.long_state_dely))
table(state.groupby(['dest_iso3','year'])[['short_late','long_late','buffer_between']].mean().reset_index(),'state_exposure_by_destination_year')
table(state.groupby('dest_iso3')[['short_late','long_late','buffer_between']].mean().reset_index(),'state_exposure_by_destination')
buf_scan=pd.DataFrame([{'buffer_days':v,'short_late':(b.short_state_dely>v).mean(),
    'long_late':(b.long_state_dely>v).mean(),'buffer_between':((b.short_state_dely<=v)&(v<b.long_state_dely)).mean()} for v in range(15,36)])
table(buf_scan,'buffer_exposure_scan')
fig,axes=plt.subplots(1,2,figsize=(13,4.5))
heat=state.groupby(['dest_iso3','year']).short_late.mean().unstack()
sns.heatmap(heat,annot=True,fmt='.0%',vmin=0,vmax=1,cmap='Blues',ax=axes[0]);axes[0].set_title('Short-state inventory exhaustion at buffer 25')
for col in ['short_late','long_late','buffer_between']:axes[1].plot(buf_scan.buffer_days,buf_scan[col],label=col.replace('_',' '))
axes[1].set(xlabel='Assumed buffer (days)',ylabel='Share of joined case pool',ylim=(0,1.03),title='Arrival exposure as the buffer changes');axes[1].legend(fontsize=9)
finish('04_state_and_buffer')
median_short=(b.lt_md*(1-b.dec_frac)+b.late_extra).round(2)
median_long=b.lt_md*(1-b.dec_frac)+b.long_extra
print('Mean → median transit sensitivity: short-late classification changes:',int(((median_short>b.buf)!=(b.short_state_dely>b.buf)).sum()),'of',len(b))
print('Mean → median transit sensitivity: long-late classification changes:',int(((median_long>b.buf)!=(b.long_state_dely>b.buf)).sum()),'of',len(b))

keys=['buf','long_extra','p','c','t_e','tau','f','s','q']
outcomes=['wait_optimal','expedite_optimal','verify_worthwhile','verify_2023','verify_2024','expedite_2023','expedite_2024']
assert not g.duplicated(keys).any() and not g.isna().any().any()
assert g[outcomes].ge(0).all().all() and g[outcomes].le(1).all().all()
assert np.allclose(g.wait_optimal+g.expedite_optimal,1)
assert g.s.eq(g.q).all()
assert len(g)==np.prod([g[k].nunique() for k in keys if k!='q'])
default = g[g.buf.eq(25)&g.long_extra.eq(10.5)]
shares=['wait_optimal','expedite_optimal','verify_worthwhile']
grid_summary=pd.DataFrame([{'slice':name,'settings':len(x),**x[shares].mean().to_dict(),
    'settings_meeting_all_10pct':int(x[shares].ge(.1-1e-12).all(axis=1).sum())}
    for name,x in [('full grid',g),('baseline defaults',default),*[(f'buffer {v}',x) for v,x in g.groupby('buf')]]])
table(grid_summary,'grid_summary')
table(pd.DataFrame([{'parameter':k,'values':', '.join(map(str,sorted(g[k].unique())))} for k in keys]),'grid_parameter_ranges')
qualified=g[g[shares].ge(.1-1e-12).all(axis=1)].copy()
qualified.to_csv(TAB/'grid_settings_meeting_10pct.csv',index=False)
print('Settings satisfying all three 10% heuristics:',len(qualified),'/',len(g))
fig,axes=plt.subplots(2,3,figsize=(13,7))
for a,k in zip(axes.flat,['buf','long_extra','c','s','f','tau']):
    means=g.groupby(k).verify_worthwhile.mean()
    a.bar(means.index.astype(str),means.values,color='#237a92');a.set_title(k);a.set_ylabel('Mean verification share');a.set_ylim(0,.23)
finish('05_feasibility_marginals')

def evaluate(ts,tl,ce,buf,p,c,te,tau,s,q,tie_tol=0.0):
    ws=c*np.maximum(0,ts-buf); wl=c*np.maximum(0,tl-buf)
    es=ce+c*np.maximum(0,np.minimum(ts,te)-buf)
    el=ce+c*np.maximum(0,np.minimum(tl,te)-buf)
    w=(1-p)*ws+p*wl; e=(1-p)*es+p*el
    prob=s*p+(1-q)*(1-p)
    post_l=s*p/prob if prob>0 else p
    post_s=(1-s)*p/(1-prob) if prob<1 else p
    ds=ce+c*np.maximum(0,np.minimum(ts,tau+te)-buf)
    dl=ce+c*np.maximum(0,np.minimum(tl,tau+te)-buf)
    after=prob*np.minimum((1-post_l)*ws+post_l*wl,(1-post_l)*ds+post_l*dl)
    after+=(1-prob)*np.minimum((1-post_s)*ws+post_s*wl,(1-post_s)*ds+post_s*dl)
    return e < w - tie_tol, np.minimum(w,e)-after

# Boundary checks independent of the CSV outputs.
_,v=evaluate(np.array([22.]),np.array([30.]),np.array([10000.]),25,.5,5000,7,3,1,1)
assert np.isclose(v[0],5000)
assert v[0]>4900 and not v[0]>5100
_,v0=evaluate(np.array([22.]),np.array([30.]),np.array([10000.]),25,.5,5000,7,3,.5,.5)
assert np.isclose(v0[0],0)
# Uninformative report with harmful delay: waiting-for-information benefit is negative.
_,vd=evaluate(np.array([10.]),np.array([20.]),np.array([100.]),0,.5,100,1,5,.5,.5)
assert np.isclose(vd[0],-500)
ts=b.short_state_dely.to_numpy();rem=b.remaining.to_numpy();ce=b.exped_replc_cost.to_numpy()
y23=b.year.eq(2023).to_numpy();y24=~y23
reproduced=[];counterexample=None
for row in g.itertuples(index=False):
    tl=rem+row.long_extra
    expedite,value=evaluate(ts,tl,ce,row.buf,row.p,row.c,row.t_e,row.tau,row.s,row.q)
    verify=value>row.f
    reproduced.append([(~expedite).mean(),expedite.mean(),verify.mean(),verify[y23].mean(),verify[y24].mean(),expedite[y23].mean(),expedite[y24].mean()])
    ids=np.flatnonzero(verify & (ts>row.buf)&(tl>row.buf))
    if counterexample is None and len(ids):
        i=int(ids[0]);counterexample={'date':str(b.iloc[i].date.date()),'destination':b.iloc[i].dest_iso3,
          **{k:getattr(row,k) for k in keys},'short_days':float(ts[i]),'long_days':float(tl[i]),
          'replacement_cost':float(ce[i]),'benefit_before_fee':float(value[i]),'net_benefit':float(value[i]-row.f)}
reproduced=np.array(reproduced)
repro_errors=np.abs(reproduced-g[outcomes].to_numpy())
table(pd.DataFrame({'outcome':outcomes,'max_abs_error':repro_errors.max(axis=0),'rows_outside_1e_10':(repro_errors>1e-10).sum(axis=0)}),'grid_reproduction_checks')
assert np.allclose(reproduced,g[outcomes].to_numpy(),atol=1e-10,rtol=0)
COST_TOL = 1e-7  # USD; conservative treatment of numerical ties
stable=[]
for row in g.itertuples(index=False):
    ex,value=evaluate(ts,rem+row.long_extra,ce,row.buf,row.p,row.c,row.t_e,row.tau,row.s,row.q,tie_tol=COST_TOL)
    yes=value>row.f+COST_TOL
    stable.append([(~ex).mean(),ex.mean(),yes.mean(),yes[y23].mean(),yes[y24].mean(),ex[y23].mean(),ex[y24].mean()])
stable_grid=g.copy();stable_grid[outcomes]=np.array(stable)
stable_grid.to_csv(TAB/'feasibility_grid_stable_ties.csv',index=False)
tie_audit=pd.DataFrame({'outcome':outcomes,'settings_changed':(abs(stable_grid[outcomes]-g[outcomes])>1e-10).sum().values,
    'max_share_change':abs(stable_grid[outcomes]-g[outcomes]).max().values})
table(tie_audit,'numerical_tie_audit')
print('Stable full-grid means:',stable_grid[shares].mean().to_dict())
print('Stable default-slice means:',stable_grid.loc[g.buf.eq(25)&g.long_extra.eq(10.5),shares].mean().to_dict())
print('Both-states-late counterexample:',json.dumps(counterexample,indent=2))
Path('tables/counterexample.json').write_text(json.dumps(counterexample,indent=2))

from itertools import product
focused=[]
for buf,p,c,te,tau,f,s in product([22,24,25,26,28,30],sorted(g.p.unique()),sorted(g.c.unique()),sorted(g.t_e.unique()),sorted(g.tau.unique()),sorted(g.f.unique()),sorted(g.s.unique())):
    ex,v=evaluate(ts,rem+10.5,ce,buf,p,c,te,tau,s,s,tie_tol=COST_TOL)
    focused.append({'buf':buf,'long_extra':10.5,'p':p,'c':c,'t_e':te,'tau':tau,'f':f,'s':s,'q':s,
        'wait_optimal':(~ex).mean(),'expedite_optimal':ex.mean(),'verify_worthwhile':(v>f+COST_TOL).mean()})
focused=pd.DataFrame(focused)
focused['all_three_at_least_10pct']=focused[shares].ge(.1-1e-12).all(axis=1)
focused.to_csv(TAB/'focused_exploratory_grid.csv',index=False)
focused_summary=focused.groupby('buf').agg(settings=('p','size'),wait_share=('wait_optimal','mean'),expedite_share=('expedite_optimal','mean'),verify_share=('verify_worthwhile','mean'),qualified_settings=('all_three_at_least_10pct','sum')).reset_index()
table(focused_summary,'focused_grid_summary')
fig,ax=plt.subplots(figsize=(9,4.5))
for k in ['wait_share','expedite_share','verify_share']:ax.plot(focused_summary.buf,focused_summary[k],marker='o',label=k.replace('_',' '))
ax.set(xlabel='Buffer (days)',ylabel='Mean share across the exploratory grid',title='Focused sensitivity at long extra = 10.5 days',ylim=(0,1));ax.legend()
finish('06_focused_sensitivity')

# Monetary savings and distance from the two decision thresholds.
# Each setting receives equal weight, as in the original grid summary.
# Dollar bands below are descriptive diagnostics, not error tolerances.
bands = np.array([1., 10., 100., 500., 1000.])
cost_edges = np.array([0., 1., 10., 100., 500., 1000., 5000., 10000., np.inf])
records = []
for r in g.itertuples(index=False):
    short = b.short_state_dely.to_numpy()
    long = b.remaining.to_numpy() + r.long_extra
    replacement = b.exped_replc_cost.to_numpy()
    wait_cost = r.c * ((1-r.p)*np.maximum(short-r.buf, 0) + r.p*np.maximum(long-r.buf, 0))
    expedite_cost = replacement + r.c * ((1-r.p)*np.maximum(np.minimum(short,r.t_e)-r.buf, 0) + r.p*np.maximum(np.minimum(long,r.t_e)-r.buf, 0))
    _, benefit = evaluate(short, long, replacement, r.buf, r.p, r.c, r.t_e, r.tau, r.s, r.q, tie_tol=COST_TOL)
    net = benefit-r.f
    buy = net > COST_TOL
    action_margin = np.abs(wait_cost-expedite_cost)
    verify_margin = np.abs(net)
    # Benefit from choosing verification only when it pays, relative to never verifying.
    policy_saving = np.where(buy, net, 0.)
    for year, mask in [('all',np.ones(len(b),dtype=bool)), ('2023',b.year.eq(2023).to_numpy()), ('2024',b.year.eq(2024).to_numpy())]:
        x=net[mask]; purchased=buy[mask]; a=action_margin[mask]; v=verify_margin[mask]
        row={k:getattr(r,k) for k in keys}
        row.update(year=year, cases=int(mask.sum()), purchases=int(purchased.sum()),
            net_sum=float(x.sum()), saving_sum=float(policy_saving[mask].sum()),
            purchased_net_sum=float(x[purchased].sum()),
            immediate_cost_sum=float(np.minimum(wait_cost,expedite_cost)[mask].sum()),
            action_ties=int((a<=COST_TOL).sum()), verify_ties=int((v<=COST_TOL).sum()))
        for d in bands:
            label=str(int(d))
            row['action_within_'+label]=int((a<=d+COST_TOL).sum())
            row['verify_within_'+label]=int((v<=d+COST_TOL).sum())
        # Snap values within the cost tolerance to histogram boundaries.
        purchased_net=x[purchased].copy()
        for edge in cost_edges[np.isfinite(cost_edges)]:
            purchased_net[np.abs(purchased_net-edge)<=COST_TOL]=edge
        for j,count in enumerate(np.histogram(purchased_net,bins=cost_edges)[0]):row['saving_bin_'+str(j)]=int(count)
        records.append(row)
monetary=pd.DataFrame(records)
monetary.to_csv(TAB/'monetary_and_margin_by_setting_year.csv',index=False)
summary_rows=[]; margin_rows=[]; hist_rows=[]
for label, subset in [('full grid',monetary),('baseline slice',monetary[monetary.buf.eq(25)&monetary.long_extra.eq(10.5)])]:
    for year in ['all','2023','2024']:
        z=subset[subset.year.eq(year)]; count=z.cases.sum(); bought=z.purchases.sum()
        base=z.immediate_cost_sum.sum(); saving=z.saving_sum.sum()
        summary_rows.append({'slice':label,'year':year,'settings':len(z),'case_setting_pairs':int(count),
            'verify_share':bought/count,
            'mean_net_if_always_verify_usd':z.net_sum.sum()/count,
            'mean_net_when_purchased_usd':z.purchased_net_sum.sum()/bought if bought else np.nan,
            'mean_saving_vs_never_verify_usd':saving/count,
            'saving_fraction_of_expected_immediate_cost':saving/base if base else np.nan})
        for decision in ['action','verify']:
            for d in bands:
                margin_rows.append({'slice':label,'year':year,'decision':decision,'band_usd':int(d),
                    'share_within_band':z[decision+'_within_'+str(int(d))].sum()/count,
                    'numerical_tie_share':z[decision+'_ties'].sum()/count})
        if year=='all':
            for j in range(len(cost_edges)-1):
                hist_rows.append({'slice':label,'lower_usd':cost_edges[j],'upper_usd':cost_edges[j+1],
                    'purchased_pairs':int(z['saving_bin_'+str(j)].sum()),
                    'share_of_purchases':z['saving_bin_'+str(j)].sum()/bought if bought else np.nan})
monetary_summary=pd.DataFrame(summary_rows)
margin_summary=pd.DataFrame(margin_rows)
saving_distribution=pd.DataFrame(hist_rows)
table(monetary_summary,'monetary_summary')
table(margin_summary,'decision_margin_summary')
table(saving_distribution,'purchased_savings_distribution')
# Cross-check purchase counts against the independently validated stable grid.
for label, frame in [('full grid',stable_grid),('baseline slice',stable_grid[stable_grid.buf.eq(25)&stable_grid.long_extra.eq(10.5)])]:
    observed=monetary_summary[(monetary_summary['slice']==label)&monetary_summary.year.eq('all')].verify_share.iloc[0]
    assert np.isclose(observed,frame.verify_worthwhile.mean(),atol=1e-12,rtol=0)
assert (monetary_summary.mean_saving_vs_never_verify_usd>=0).all()
assert np.allclose(monetary_summary.mean_saving_vs_never_verify_usd,
    monetary_summary.verify_share*monetary_summary.mean_net_when_purchased_usd)
fig,axes=plt.subplots(1,2,figsize=(12,4.5))
for label,color in [('full grid','#237a92'),('baseline slice','#b25c38')]:
    z=margin_summary[margin_summary['slice'].eq(label)&margin_summary.year.eq('all')]
    for ax,decision,title in zip(axes,['action','verify'],['Wait versus expedite','Verify versus decide now']):
        zz=z[z.decision.eq(decision)]
        ax.plot(zz.band_usd,100*zz.share_within_band,marker='o',label=label,color=color)
        ax.set(xscale='log',xlabel='Absolute expected-cost gap (USD)',ylabel='Pairs within the gap (%)',title=title)
        ax.legend()
finish('07_decision_margins')
fig,ax=plt.subplots(figsize=(10,4.5))
labels=['0–1','1–10','10–100','100–500','500–1,000','1,000–5,000','5,000–10,000','10,000+']
x=np.arange(len(labels))
for offset,label in [(-.2,'full grid'),(.2,'baseline slice')]:
    zz=saving_distribution[saving_distribution['slice'].eq(label)]
    ax.bar(x+offset,100*zz.share_of_purchases,width=.4,label=label)
ax.set(xticks=x,xticklabels=labels,xlabel='Expected net saving after the fee (USD)',ylabel='Purchased pairs (%)',title='Savings when verification is worth buying')
ax.tick_params(axis='x',rotation=25);ax.legend()
finish('08_verification_savings')
