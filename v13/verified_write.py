"""Verify revisions by readback. A failed revision leaves the prior snapshot available."""
def recall(net,mask,state,key):
    from checkpoint import step
    _,r=step(net,mask,state,key)
    if r['invalid'] or not r['finite']:
        raise ValueError('Invalid physical run')
    return r['pred']

def revise(net,mask,old,key,target,limit=3):
    from checkpoint import step
    others={i:recall(net,mask,old,i) for i in range(3) if i!=key}
    state=old.copy()
    for i in range(1,limit+1):
        state,r=step(net,mask,state,key,target)
        if r['invalid'] or not r['finite']:
            raise ValueError('Invalid physical run')
        if recall(net,mask,state,key)==target and all(recall(net,mask,state,k)==v for k,v in others.items()):
            return state,i,True
    return old,limit,False
