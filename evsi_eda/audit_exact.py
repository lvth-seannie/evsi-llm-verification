from pathlib import Path
import numpy as np,pandas as pd,json
p=Path('.')
b=pd.read_csv(p/'data/evsi_baseline_dt.csv');g=pd.read_csv(p/'tables/feasibility_grid_stable_ties.csv');m=pd.read_csv(p/'tables/monetary_and_margin_by_setting_year.csv');m=m[m.year.eq('all')].reset_index(drop=True)
# Grid inputs are decimal multiples permitting exact integer cost arithmetic.
for key in ['buf','long_extra','p','c','t_e','tau','f','s','q']:
 assert np.array_equal(m[key].to_numpy(),g[key].to_numpy())
assert len(m)==len(g)
def scaled(a,scale):
 x=np.asarray(a)*scale;y=np.rint(x).astype(np.int64)
 assert np.allclose(x,y,rtol=0,atol=1e-7)
 return y
short=scaled(b.short_state_dely,100);rem=scaled(b.remaining,100);ce=scaled(b.exped_replc_cost,1)
bands=np.array([1,10,100,500,1000])*100
edges=np.array([0,1,10,100,500,1000,5000,10000])*100
max_money=0;sample_count=0;zero_within100={'full grid':0,'baseline slice':0};within100={'full grid':0,'baseline slice':0};pairs={'full grid':0,'baseline slice':0}
for i,r in enumerate(g.itertuples(index=False)):
 buf=int(scaled(r.buf,100));tl=rem+int(scaled(r.long_extra,100));c=int(r.c);assert c%100==0
 te=int(scaled(r.t_e,100));ta=int(scaled(r.tau,100));prior=int(scaled(r.p,10));s=int(scaled(r.s,10));q=int(scaled(r.q,10));fee=int(scaled(r.f,100))
 ws=(c//100)*np.maximum(short-buf,0);wl=(c//100)*np.maximum(tl-buf,0)
 es=ce+(c//100)*np.maximum(np.minimum(short,te)-buf,0);el=ce+(c//100)*np.maximum(np.minimum(tl,te)-buf,0)
 ds=ce+(c//100)*np.maximum(np.minimum(short,ta+te)-buf,0);dl=ce+(c//100)*np.maximum(np.minimum(tl,ta+te)-buf,0)
 # Costs below are numerators in cents; no floating-point posterior or costs.
 wait10=(10-prior)*ws+prior*wl;exp10=(10-prior)*es+prior*el
 aftershort=np.minimum((10-prior)*q*ws+prior*(10-s)*wl,(10-prior)*q*ds+prior*(10-s)*dl)
 afterlong=np.minimum((10-prior)*(10-q)*ws+prior*s*wl,(10-prior)*(10-q)*ds+prior*s*dl)
 benefit=10*np.minimum(wait10,exp10)-aftershort-afterlong
 net=benefit-fee;buy=net>0;action=np.abs(wait10-exp10)*10
 old=m.iloc[i]
 assert int(buy.sum())==old.purchases
 assert abs(buy.mean()-r.verify_worthwhile)<1e-12
 assert abs((exp10<wait10).mean()-r.expedite_optimal)<1e-12
 for band in bands:
  assert int((action<=band).sum())==old['action_within_'+str(band//100)]
  assert int((abs(net)<=band).sum())==old['verify_within_'+str(band//100)]
 assert int((action==0).sum())==old.action_ties
 assert int((net==0).sum())==old.verify_ties
 sums={'saving_sum':int(net[buy].sum())/100,'purchased_net_sum':int(net[buy].sum())/100,'net_sum':int(net.sum())/100,'immediate_cost_sum':int(np.minimum(wait10,exp10).sum())/10}
 for key,v in sums.items():
  err=abs(v-old[key]);max_money=max(max_money,err);assert err<1e-5
 counts=np.bincount(np.searchsorted(edges,net[buy],side='right')-1,minlength=8)
 for j,count in enumerate(counts):assert count==old['saving_bin_'+str(j)]
 for label in ['full grid']+(['baseline slice'] if r.buf==25 and r.long_extra==10.5 else []):
  pairs[label]+=len(b);within100[label]+=int((abs(net)<=10000).sum());zero_within100[label]+=int(((abs(net)<=10000)&(benefit==0)).sum())
 sample_count+=len(b)
# Exact structural invariance across time settings in baseline and focused pool.
base=g[g.buf.eq(25)&g.long_extra.eq(10.5)]
focus=pd.read_csv(p/'tables/focused_exploratory_grid.csv')
cols=['wait_optimal','expedite_optimal','verify_worthwhile']
keys=['buf','long_extra','p','c','f','s','q']
for frame in [base,focus]:assert frame.groupby(keys)[cols].nunique().eq(1).all().all()
res={'exact_integer_full_grid_settings':len(g),'exact_case_setting_pairs':sample_count,'purchase_action_margin_tie_histogram_mismatches':0,'max_difference_total_dollars':max_money,'verification_margin_100':{label:{'share':within100[label]/pairs[label],'zero_benefit_share_among_within100':zero_within100[label]/within100[label]} for label in pairs},'timing_invariance':{'maximum_replacement_arrival_after_report':int((g.t_e+g.tau).max()),'baseline_buffer':25,'focused_min_buffer':int(focus.buf.min()),'baseline_settings':len(base),'baseline_settings_after_removing_t_e_and_tau':len(base[keys].drop_duplicates()),'focused_settings':len(focus),'focused_settings_after_removing_t_e_and_tau':len(focus[keys].drop_duplicates())}}
(p/'tables/exact_arithmetic_audit.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
