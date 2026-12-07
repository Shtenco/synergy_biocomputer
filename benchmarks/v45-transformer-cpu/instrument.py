from pathlib import Path
p=Path('integrate45.py');s=p.read_text()
def sub(a,b):
 global s
 assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b)
sub("g,meta=restore(ROOT/'parent42/final',ROOT/'parent42/parent4106.json');l=g.lib", "setup_start=time.perf_counter();g,meta=restore(ROOT/'parent42/final',ROOT/'parent42/parent4106.json');l=g.lib")
sub("l.enable31(0)\n free=", "l.enable31(0)\n log['timing']={'setup_s':time.perf_counter()-setup_start,'relation_training_s':[],'relation_recall_s':[],'speech_training_s':[],'host_infer_s':[]};free=")
sub("  for s,a,d in obs:g.teach", "  t0=time.perf_counter()\n  for s,a,d in obs:g.teach")
sub("  g.consolidate(link,3.,0.,1);mode({link});recovered=", "  g.consolidate(link,3.,0.,1);log['timing']['relation_training_s'].append(time.perf_counter()-t0);t0=time.perf_counter();mode({link});recovered=")
sub("  info['recovered']=recovered;", "  log['timing']['relation_recall_s'].append(time.perf_counter()-t0);info['recovered']=recovered;")
sub("  sums=np.zeros(3);counts=np.zeros(3)", "  t0=time.perf_counter();sums=np.zeros(3);counts=np.zeros(3)")
sub("  log['speech_order'].append", "  log['timing']['speech_training_s'].append(time.perf_counter()-t0);log['speech_order'].append")
sub(";paths,hyp,history,alignment=infer(source,demo,rec,support,lambda x:apply(truth,hidden,x,truthperm))", ";t0=time.perf_counter();paths,hyp,history,alignment=infer(source,demo,rec,support,lambda x:apply(truth,hidden,x,truthperm));log['timing']['host_infer_s'].append(time.perf_counter()-t0)")
sub("pa,pm=hyp[0];seq=[pm[k] for k in pa];y,tr,ev=phys(wi,x,seq,ctx);tokens=", "pa,pm=hyp[0];seq=[pm[k] for k in pa];t0=time.perf_counter();y,tr,ev=phys(wi,x,seq,ctx);row['execution_s']=time.perf_counter()-t0;tokens=")
Path('timed_native.py').write_text(s)
