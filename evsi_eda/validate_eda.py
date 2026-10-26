from pathlib import Path
import ast, json, zipfile, hashlib
import numpy as np
import pandas as pd

orig=Path('.')
b=pd.read_csv(orig/'data/evsi_baseline_dt.csv')
g=pd.read_csv(orig/'data/feasibility_grid.csv')
fg=pd.read_csv(orig/'tables/focused_exploratory_grid.csv')
nb=json.loads((orig/'EVSI_EDA.ipynb').read_text())
assert nb['nbformat']==4 and nb['nbformat_minor']==5
ids=[c['id'] for c in nb['cells']];assert len(set(ids))==len(ids)
code=[c for c in nb['cells'] if c['cell_type']=='code']
assert [c['execution_count'] for c in code]==list(range(1,len(code)+1))
for c in code:
    compile(c['source'],'notebook','exec')
    assert all(o['output_type'] in ['stream','display_data'] for o in c['outputs'])
script=(orig/'run_eda.py').read_text()
assert ast.dump(ast.parse(script))==ast.dump(ast.parse('\n\n'.join(c['source'] for c in code)))
# Extract only the function under test; do not import or execute the EDA script.
tree=ast.parse(script)
fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='evaluate')
scope={'np':np};exec(compile(ast.Module(body=[fn],type_ignores=[]),'function','exec'),scope)
evaluate=scope['evaluate']

# Independent state x report joint-probability calculation, no Bayesian posteriors.
def joint_oracle(ts,tl,ce,buf,p,c,te,tau,s,q,tol=0.0):
    arrival=np.stack([ts,tl],axis=0)
    wait=c*np.clip(arrival-buf,0,None)
    costs_now=ce+c*np.clip(np.minimum(arrival,te)-buf,0,None)
    costs_later=ce+c*np.clip(np.minimum(arrival,te+tau)-buf,0,None)
    prior=np.array([1-p,p])
    wait_now=prior@wait; expedite_now=prior@costs_now
    # Report order: short, long; state order: short, long.
    joint=np.array([[(1-p)*q,p*(1-s)],[(1-p)*(1-q),p*s]])
    report_wait=joint@wait; report_expedite=joint@costs_later
    later=np.minimum(report_wait,report_expedite).sum(axis=0)
    return expedite_now < wait_now-tol,np.minimum(wait_now,expedite_now)-later

ts=b.short_state_dely.to_numpy();ce=b.exped_replc_cost.to_numpy();rem=b.remaining.to_numpy()
ys=[b.year.eq(y).to_numpy() for y in [2023,2024]]
cols=['wait_optimal','expedite_optimal','verify_worthwhile','verify_2023','verify_2024','expedite_2023','expedite_2024']
def check_grid(frame,full,tol=0.0):
    errors=[]
    for r in frame.itertuples(index=False):
        ex,val=joint_oracle(ts,rem+r.long_extra,ce,r.buf,r.p,r.c,r.t_e,r.tau,r.s,r.q,tol)
        verify=val>r.f+tol
        expected=[(~ex).mean(),ex.mean(),verify.mean()]
        if full:expected += [verify[y].mean() for y in ys]+[ex[y].mean() for y in ys]
        errors.append(np.abs(np.array(expected)-np.array([getattr(r,k) for k in cols[:len(expected)]])))
    e=np.array(errors)
    return {'settings':len(frame),'max_share_error':float(e.max()),'mismatched_cells_at_1e_10':int((e>1e-10).sum())}
full=check_grid(g,True);focused=check_grid(fg,False,1e-7)
stable=check_grid(pd.read_csv(orig/'tables/feasibility_grid_stable_ties.csv'),True,1e-7)
assert stable['mismatched_cells_at_1e_10']==0
assert full['mismatched_cells_at_1e_10']==0
assert focused['mismatched_cells_at_1e_10']==0

rng=np.random.default_rng(20261024);max_error=0
for i in range(2000):
    short=rng.uniform(0,35,8);long=short+rng.uniform(.01,25,8)
    cost=rng.uniform(0,80000,8);buf=rng.uniform(0,40);p,s,q=rng.uniform(0,1,3)
    if i<8:p,s,q=[(0,0,0),(1,1,1),(0,1,0),(1,0,1),(.5,0,0),(.5,1,1),(.5,.5,.5),(.5,1,0)][i]
    c=rng.uniform(0,20000);te=rng.uniform(0,30);tau=rng.uniform(0,15)
    a,v=evaluate(short,long,cost,buf,p,c,te,tau,s,q)
    aa,vv=joint_oracle(short,long,cost,buf,p,c,te,tau,s,q)
    max_error=max(max_error,float(np.abs(v-vv).max()))
    assert np.allclose(v,vv,atol=1e-7,rtol=1e-12)
    assert np.array_equal(a,aa)
    _,perfect=joint_oracle(short,long,cost,buf,p,c,te,0,1,1)
    _,free=joint_oracle(short,long,cost,buf,p,c,te,0,s,q)
    assert (free>=-1e-7).all() and (v<=perfect+1e-7).all()
    _,uninform=joint_oracle(short,long,cost,buf,p,c,te,0,.5,.5)
    assert np.allclose(uninform,0,atol=1e-7)

for df in [b,g,fg]:assert np.isfinite(df.select_dtypes('number')).all().all()
assert (b.select_dtypes('number')>=0).all().all()
assert len(b)==4500 and b.date.nunique()==500 and b.blk.nunique()==24
assert b.duplicated(['date','dest_iso3']).sum()==0
# Check source integrity against the recorded hashes.
manifest=pd.read_csv(orig/'tables/input_manifest.csv')
for r in manifest.itertuples(index=False): assert hashlib.sha256((orig/'data'/r.file).read_bytes()).hexdigest()==r.sha256
summary={'original_grid_joint_oracle':full,'stable_grid_joint_oracle':stable,'focused_grid_joint_oracle':focused,
 'random_boundary_scenarios':2000,'random_cases':16000,'max_cost_error_usd':max_error,
 'input_hashes_verified':len(manifest),'notebook_script_ast_identical':True,
 'formal_nbformat_schema_or_Jupyter_execution':'not available; structural checks and Python execution only'}
(orig/'tables/validation_results.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))

# Independently check every monetary and margin output using joint probabilities.
financial=pd.read_csv(orig/'tables/monetary_and_margin_by_setting_year.csv')
financial_keys=['buf','long_extra','p','c','t_e','tau','f','s','q','year']
assert not financial.duplicated(financial_keys).any()
assert len(financial)==3*len(g)
financial=financial.set_index(financial_keys)
max_financial_error=0.;financial_rows_checked=0
bands=[1,10,100,500,1000]
edges=np.array([0.,1.,10.,100.,500.,1000.,5000.,10000.,np.inf])
for r in g.itertuples(index=False):
    tl=rem+r.long_extra
    _,benefit=joint_oracle(ts,tl,ce,r.buf,r.p,r.c,r.t_e,r.tau,r.s,r.q,1e-7)
    net=benefit-r.f;buy=net>1e-7
    # State costs are formed separately from the EDA's expected-cost formula.
    arrival=np.stack([ts,tl])
    state_wait=r.c*np.clip(arrival-r.buf,0,None)
    state_expedite=ce+r.c*np.clip(np.minimum(arrival,r.t_e)-r.buf,0,None)
    prior=np.array([1-r.p,r.p])
    w=prior@state_wait;e=prior@state_expedite
    am=np.abs(w-e);vm=np.abs(net)
    prefix=tuple(getattr(r,k) for k in financial_keys[:-1])
    for year,mask in [('all',np.ones(len(b),dtype=bool)),('2023',ys[0]),('2024',ys[1])]:
        row=financial.loc[prefix+(year,)]
        x=net[mask];purchased=buy[mask];a=am[mask];v=vm[mask]
        assert row.cases==int(mask.sum()) and row.purchases==int(purchased.sum())
        expected={'net_sum':x.sum(),'saving_sum':np.where(purchased,x,0).sum(),
            'purchased_net_sum':x[purchased].sum(),'immediate_cost_sum':np.minimum(w,e)[mask].sum()}
        for name,value in expected.items():
            difference=abs(row[name]-value);max_financial_error=max(max_financial_error,float(difference))
            assert np.isclose(row[name],value,atol=1e-5,rtol=1e-12),(prefix,year,name,difference)
        assert row.action_ties==(a<=1e-7).sum() and row.verify_ties==(v<=1e-7).sum()
        for band in bands:
            assert row['action_within_'+str(band)]==(a<=band+1e-7).sum()
            assert row['verify_within_'+str(band)]==(v<=band+1e-7).sum()
        positive=x[purchased].copy()
        for edge in edges[np.isfinite(edges)]:positive[np.abs(positive-edge)<=1e-7]=edge
        counts=np.histogram(positive,bins=edges)[0]
        for j,count in enumerate(counts):assert row['saving_bin_'+str(j)]==count
        assert counts.sum()==row.purchases
        financial_rows_checked+=1
# Reconcile the published summaries against independently checked setting-level data.
financial=financial.reset_index()
summary_table=pd.read_csv(orig/'tables/monetary_summary.csv',dtype={'year':str})
margin_table=pd.read_csv(orig/'tables/decision_margin_summary.csv',dtype={'year':str})
hist_table=pd.read_csv(orig/'tables/purchased_savings_distribution.csv')
for r in summary_table.itertuples(index=False):
    z=financial[financial.year.eq(r.year)]
    if r.slice=='baseline slice':z=z[z.buf.eq(25)&z.long_extra.eq(10.5)]
    count=z.cases.sum();purchases=z.purchases.sum()
    assert r.settings==len(z) and r.case_setting_pairs==count
    expectations={'verify_share':purchases/count,'mean_net_if_always_verify_usd':z.net_sum.sum()/count,
        'mean_net_when_purchased_usd':z.purchased_net_sum.sum()/purchases,
        'mean_saving_vs_never_verify_usd':z.saving_sum.sum()/count,
        'saving_fraction_of_expected_immediate_cost':z.saving_sum.sum()/z.immediate_cost_sum.sum()}
    for name,value in expectations.items():assert np.isclose(getattr(r,name),value,atol=1e-9,rtol=1e-12)
    for decision in ['action','verify']:
        mm=margin_table[(margin_table['slice']==r.slice)&(margin_table.year==r.year)&(margin_table.decision==decision)].sort_values('band_usd')
        assert len(mm)==5 and (mm.share_within_band.diff().dropna()>=-1e-12).all()
        for rr in mm.itertuples(index=False):
            assert np.isclose(rr.share_within_band,z[decision+'_within_'+str(rr.band_usd)].sum()/count,atol=1e-12)
            assert np.isclose(rr.numerical_tie_share,z[decision+'_ties'].sum()/count,atol=1e-12)
    if r.year=='all':
        hh=hist_table[hist_table['slice']==r.slice]
        assert len(hh)==8 and hh.purchased_pairs.sum()==purchases
        assert np.isclose(hh.share_of_purchases.sum(),1,atol=1e-12)
        for j,rr in enumerate(hh.itertuples(index=False)):
            assert rr.purchased_pairs==z['saving_bin_'+str(j)].sum()
            assert np.isclose(rr.share_of_purchases,rr.purchased_pairs/purchases,atol=1e-12)
summary['monetary_margin_oracle']={'settings':len(g),'year_setting_rows':financial_rows_checked,
    'max_total_dollar_difference':max_financial_error,'purchase_margin_histogram_counts_match':True,
    'published_summaries_reconciled':True,'band_boundary_tolerance_usd':1e-7}
(orig/'tables/validation_results.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary['monetary_margin_oracle'],indent=2))
