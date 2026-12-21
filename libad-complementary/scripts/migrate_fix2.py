"""Explicit audited reuse before TEST; original output is never modified."""
import argparse,hashlib,shutil,sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from libad_complementary.artifacts import ROOT,read,dump,digest,fingerprint,source_hashes,verified,complete
from libad_complementary.runner import prepare,stage_signature

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--old-paths',type=Path,required=True)
    p.add_argument('--new-paths',type=Path,required=True)
    p.add_argument('--server-run',action='store_true',required=True)
    a=p.parse_args()
    op,np=read(a.old_paths),read(a.new_paths)
    old,new=Path(op['output']),Path(np['output'])
    if old.resolve()==new.resolve() or new.exists():raise ValueError('New output must be distinct and nonexistent')
    if {k:v for k,v in op.items() if k!='output'}!={k:v for k,v in np.items() if k!='output'}:
        raise ValueError('Only output path may differ')
    plan=read(old/'plan.json')
    if fingerprint({k:v for k,v in plan.items() if k!='plan_id'})!=plan['plan_id'] or plan['paths']!=op:
        raise ValueError('Old plan fingerprint/paths invalid')
    if (old/'calibration_barrier.json').exists() or (old/'branch_scores').exists():
        raise ValueError('Migration only before calibration freeze and TEST scoring')
    old_hash='7c787239f874b15b100142be32e1df1a752e04bbf0e75bc5939e7e412862437b'
    key='src/libad_complementary/conditional.py'
    if plan['source_hashes'].get(key)!=old_hash:raise ValueError('Unexpected prior source')
    current=source_hashes()
    changed={k for k,v in plan['source_hashes'].items() if current.get(k)!=v}
    if changed!={key} or set(current)-set(plan['source_hashes'])!={'scripts/migrate_fix2.py'}:
        raise ValueError('Unexpected source changes; refuse reuse')
    source=(ROOT/key).read_bytes()
    before=source.replace(b'@torch.no_grad()',b'@torch.inference_mode()')
    if hashlib.sha256(before).hexdigest()!=old_hash:raise ValueError('Patch differs from authorized decorator replacement')
    if digest(old/'splits.json')!=plan['splits_sha256']:raise ValueError('Old split file changed')
    allowed={j['run_id'] for j in plan['head_jobs'] if j['condition']!='mean_train'}
    allowed|={j['partition']+'__bank' for j in plan['head_jobs']}
    candidates=[]
    for folder in sorted((old/'fits').iterdir()):
        if folder.is_dir() and (folder/'complete.json').exists():
            if folder.name not in allowed:raise ValueError('Unexpected completed stage: '+folder.name)
            verified(folder,stage_signature(plan,'fits/'+folder.name))
            candidates.append(folder)
    prepare(SimpleNamespace(protocol=ROOT/'configs/protocol.json',paths=a.new_paths))
    fresh=read(new/'plan.json')
    for field in ('protocol','environment','cache_sha256','splits_sha256','head_jobs'):
        if fresh[field]!=plan[field]:raise ValueError('Plan mismatch: '+field)
    migrated=[]
    for src in candidates:
        dest=new/'fits'/src.name
        shutil.copytree(src,dest)
        (dest/'complete.json').unlink()
        complete(dest,stage_signature(fresh,'fits/'+src.name),extra={'migration':{
            'old_plan_id':plan['plan_id'],'old_receipt_sha256':digest(src/'complete.json'),
            'source':str(src),'reason':'Only mean_condition decorator changed; non-mean fits unaffected'}})
        verified(dest,stage_signature(fresh,'fits/'+src.name))
        migrated.append(src.name)
        print('VERIFIED REUSE',src.name,flush=True)
    dump(new/'migration_fix2.json',dict(old_output=str(old),old_plan_id=plan['plan_id'],
        new_plan_id=fresh['plan_id'],reused=migrated,incomplete_stages_copied=False,
        replay_reused=False,test_scores_copied=False,source_changes=sorted(changed)))
    print('MIGRATION COMPLETE; original preserved. Run queue with new paths.',flush=True)

if __name__=='__main__':main()
