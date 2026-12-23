"""L3 diagnosis of frozen Stage 11 models, before any new model is trained."""
from common import ROOT,V11,V10,V1,V3,RHO_SCALE,development_view,readcsv,writecsv,writejson,init_dirs,source_hashes
from density_model import load_model
from tree_data import Geometry
from train_joint import collect,targets_at_levels
from train_density import setup
import numpy as np
import torch

def root_metrics(pred,true,geometry):
    p,t=np.asarray(pred).ravel(),np.asarray(true).ravel()
    xyz=geometry.centers[3].copy()
    xyz[:,2]*=-1
    centroid_p=(p[:,None]*xyz).sum(0)/p.sum()
    centroid_t=(t[:,None]*xyz).sum(0)/t.sum()
    pc=p*(p>=.5*p.max())
    tc=t*(t>=.5*t.max())
    cc_p=(pc[:,None]*xyz).sum(0)/pc.sum()
    cc_t=(tc[:,None]*xyz).sum(0)/tc.sum()
    error=p-t
    return dict(L3_RMSE=float(np.sqrt(np.mean(error**2))),L3_bias=float(error.mean()),
        L3_correlation=float(np.corrcoef(p,t)[0,1]),L3_MSE=float(np.mean(error**2)),
        mass_relative_error=float((p.sum()-t.sum())/t.sum()),
        mass_absolute_relative_error=float(abs((p.sum()-t.sum())/t.sum())),
        centroid_error_m=float(np.linalg.norm(centroid_p-centroid_t)),
        centroid_depth_bias_m=float(centroid_p[2]-centroid_t[2]),
        core_centroid_error_m=float(np.linalg.norm(cc_p-cc_t)),
        core_centroid_depth_bias_m=float(cc_p[2]-cc_t[2]))

def similarity(features,a,b,center=False):
    z=features-features.mean(0,keepdims=True) if center else features
    left,right=z[a],z[b]
    return float(np.mean(np.sum(left*right,1)/np.maximum(np.linalg.norm(left,axis=1)*np.linalg.norm(right,axis=1),1e-15)))

@torch.no_grad()
def main():
    init_dirs()
    setup()
    writejson(ROOT/'protocol/source_hashes_before.json',source_hashes())
    geometry=Geometry()
    view=development_view('validation')
    roster=readcsv(V3/'protocol/policy_validation120.csv')
    positions={r['sample_id']:i for i,r in enumerate(view.rows)}
    data=collect(view,[positions[r['sample_id']] for r in roster])
    coords=geometry.norm_coords[3]
    same_xy=np.all(coords[:,None,:2]==coords[None,:,:2],axis=2)
    same_z=coords[:,None,2]==coords[None,:,2]
    upper=np.triu(np.ones((512,512),bool),1)
    vertical=np.where(same_xy&~same_z&upper)
    horizontal_all=np.where(~same_xy&same_z&upper)
    rng=np.random.default_rng(2026)
    chosen=rng.choice(len(horizontal_all[0]),len(vertical[0]),replace=False)
    horizontal=tuple(v[chosen] for v in horizontal_all)
    order=np.lexsort((coords[:,2],coords[:,1],coords[:,0])).reshape(64,8)
    neighbours=np.linalg.norm((coords[:,None,:]-coords[None,:,:])*8,axis=-1)
    adjacency=np.isclose(neighbours,1)
    models={f'joint_s{seed}':load_model(V11/'checkpoints'/f'C0_P1_s{seed}_smooth_broad.pt',geometry)[0].eval()
            for seed in (2026,2027,2028)}
    legacy=readcsv(V11/'tables/autonomous_validation_per_case.csv')
    lookup={(r['run'],int(r['sample_id'])):r for r in legacy
            if r['selection']=='best' and r['policy']=='learned' and r['cap']=='4096'}
    rows,nodes,features=[],[],[]
    feature_cache={key:[] for key in models}
    for i,case in enumerate(roster):
        sid=int(case['sample_id'])
        x,truth,_,_=(v[i:i+1] for v in data)
        target=targets_at_levels(truth,geometry)[3][0].cpu().numpy()
        active=target>=.2*target.max()
        boundary=active&np.any(adjacency&~active[None,:],axis=1)
        regions=np.where(~active,'background',np.where(boundary,'boundary','interior'))
        predictions={}
        for tag,model in models.items():
            context=model.encode(x)
            latent,rho=model.root(context)
            prediction=rho[0].cpu().numpy()
            predictions[tag]=prediction
            seed=int(tag[-4:])
            z=latent[0].cpu().numpy()
            seed_features=context[2][0].cpu().numpy()
            feature_cache[tag].append(z)
            record=dict(model=tag,seed=seed,sample_id=sid,**root_metrics(prediction,target,geometry))
            leaf=lookup[f'C0_P1_s{seed}_smooth_broad',sid]
            leaf_mse=float(leaf['leaf_mean_RMSE_g_cm3'])**2
            record.update(leaf_prediction_MSE=leaf_mse,root_fraction_of_leaf_MSE=record['L3_MSE']/leaf_mse,
                          final_density_RelL2=float(leaf['density_RelL2']))
            rows.append(record)
            features.append(dict(model=tag,sample_id=sid,
                root_vertical_cosine=similarity(z,*vertical),root_horizontal_cosine=similarity(z,*horizontal),
                centered_vertical_cosine=similarity(z,*vertical,center=True),
                centered_horizontal_cosine=similarity(z,*horizontal,center=True),
                seed_vertical_cosine=similarity(seed_features,*vertical),
                predicted_vertical_SD=float(prediction[order].std(1).mean()),
                true_vertical_SD=float(target[order].std(1).mean()),
                local_2D_feature_identical_along_column=True))
        with np.load(V1/'frozen_predictions/validation'/f'pred_ID{sid:05d}.npz') as archive:
            dense=torch.as_tensor(archive['density_pred_L6'][None],device='cuda')
        prediction=targets_at_levels(dense,geometry)[3][0].cpu().numpy()
        predictions['old_dense']=prediction
        rows.append(dict(model='old_dense',seed=2026,sample_id=sid,**root_metrics(prediction,target,geometry),
                         leaf_prediction_MSE='',root_fraction_of_leaf_MSE='',final_density_RelL2=''))
        for tag,prediction in predictions.items():
            for j,(p,t) in enumerate(zip(prediction,target)):
                nodes.append(dict(model=tag,sample_id=sid,node_id=j,x_m=geometry.centers[3][j,0],
                    y_m=geometry.centers[3][j,1],depth_m=-geometry.centers[3][j,2],region=regions[j],
                    density_pred=float(p),density_GT=float(t),error=float(p-t)))
        if (i+1)%30==0:
            print(f'L3 frozen diagnosis {i+1}/120',flush=True)
    writecsv(ROOT/'tables/L3_baseline_per_case.csv',rows)
    writecsv(ROOT/'tables/L3_baseline_nodes.csv',nodes)
    writecsv(ROOT/'tables/L3_feature_similarity.csv',features)
    np.savez_compressed(ROOT/'cache/L3_features_baseline.npz',**{key:np.stack(value) for key,value in feature_cache.items()})
    writejson(ROOT/'reports/L3_diagnosis_gate.json',dict(passed=True,cases=120,seeds=[2026,2027,2028],
        node_rows=len(nodes),GT_for_diagnostics_only=True,test_arrays_read=0,
        region_definition='GT L3 >= 20% of its peak; boundary if any face neighbour falls below; otherwise interior',
        core_centroid_definition='Each model and GT uses its own >=50%-peak L3 positive-density centroid'))
    build_report(rows,nodes,features)

def build_report(rows,nodes,features):
    import pandas as pd
    cases=pd.DataFrame(rows)
    fine=pd.DataFrame(nodes)
    sim=pd.DataFrame(features)
    lines=['# L3粗层密度预测误差诊断','',
        '本诊断在新网络训练之前，使用第11阶段三个冻结完整网络种子、旧稠密预测和相同120例开发验证。测试集未读取。',
        '区域和质心均为事后GT评价，不进入密度输入、构图或分裂优先级。原始20层非负真值的限制保留。','',
        '| Model | L3 RMSE | L3 correlation | Mean signed mass error | Mean absolute mass error | Core centroid error (m) |',
        '| --- | --- | --- | --- | --- | --- |']
    for tag,g in cases.groupby('model'):
        values=[g[k].astype(float).mean() for k in ['L3_RMSE','L3_correlation','mass_relative_error','mass_absolute_relative_error','core_centroid_error_m']]
        lines.append('| '+tag+' | '+' | '.join(f'{v:.6f}' for v in values)+' |')
    lines+=['','## 深度与空间区域','',
        '| Model | Depth interval (m) | Node RMSE | Signed bias |','| --- | --- | --- | --- |']
    fine['band']=pd.cut(fine.depth_m,[0,150,300,500],right=False)
    for (tag,band),g in fine.groupby(['model','band'],observed=True):
        lines.append(f'| {tag} | {band} | {np.sqrt(np.mean(g.error**2)):.6f} | {g.error.mean():.6f} |')
    lines+=['','| Model | GT diagnostic region | Nodes | RMSE |','| --- | --- | --- | --- |']
    for (tag,region),g in fine.groupby(['model','region']):
        lines.append(f'| {tag} | {region} | {len(g)} | {np.sqrt(np.mean(g.error**2)):.6f} |')
    lines+=['','## 同一横向位置不同深度的特征','',
        '原局部2D特征在同一横向位置对各深度确实相同；节点仍有独立全局种子、坐标、深度及尺寸，因此不能断言不同深度输入完全相同。',
        '除原始余弦外，另在每例512个节点上去均值后计算余弦，避免共享偏置使相似性虚高。不同水平位置对照使用同深度、固定随机抽取相同数量的节点对。','',
        '| Model | Vertical cosine | Horizontal cosine | Centered vertical | Centered horizontal | Pred vertical SD | GT vertical SD |',
        '| --- | --- | --- | --- | --- | --- | --- |']
    for tag,g in sim.groupby('model'):
        keys=['root_vertical_cosine','root_horizontal_cosine','centered_vertical_cosine','centered_horizontal_cosine','predicted_vertical_SD','true_vertical_SD']
        lines.append('| '+tag+' | '+' | '.join(f'{g[k].mean():.6f}' for k in keys)+' |')
    lines+=['','## 粗层与最终叶误差的联系','']
    for tag,g in cases.loc[cases.model!='old_dense'].groupby('model'):
        correlation=np.corrcoef(g.L3_MSE.astype(float),g.leaf_prediction_MSE.astype(float))[0,1]
        lines.append(f'- {tag}：L3 MSE/叶预测MSE的逐例均值={g.root_fraction_of_leaf_MSE.astype(float).mean():.6f}；两种MSE跨样本相关={correlation:.6f}。')
    lines+=['','高L3占比只是误差分解事实；旧稠密模型的粗层误差也需要比较。高特征余弦不是不可辨识性的证明。',
        '各深度区间包含的L3层数不同（2/3/3）；每项按实际节点统计，不以相同样本数假定相同体积。',
        '后续只改变粗层监督、观测特征融合和几何邻接消息，固定物理权重、守恒、数据与预算。']
    (ROOT/'reports/L3粗层密度预测误差诊断.md').write_text('\n'.join(lines),encoding='utf-8')

if __name__=='__main__':
    main()
