from score import *
payload=json.loads((BASE/'report.html').read_text().split('<script id="data" type="application/json">')[1].split('</script>')[0])
assert payload['names']==NAMES
def match(x,y):
    np.testing.assert_allclose(x,y,atol=5.01e-7,rtol=0)
for k in range(4):
    a=group(k)
    cases=payload['samples'][str(k)]
    assert len(cases)==16
    for i,z in enumerate(cases):
        for field in z:
            if field=='strength':ref=np.linalg.norm(a['weights'][i,1:].reshape(-1,16),axis=1)
            elif field=='coeff':ref=a['maps'][i,a['times'][i]//32]
            else:ref=a[field][i]
            match(z[field],ref)
        assert len(z['times'])==10 and z['times'][:8]==[0,63,64,128,255,256,384,4095]
    v=payload['brief'][str(k)]
    match(v['raw'],a['cost'][:,(np.arange(128)%16>=4)&(np.arange(128)%16<8)].mean(1))
    for name in ['cost','effect','active']:
        match(v['curves'][name],a[name].mean(0))
print('64 histories, 640 examples, learned maps, weights and curves checked')
