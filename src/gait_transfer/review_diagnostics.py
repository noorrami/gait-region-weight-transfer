"""Post-hoc rank diagnostics; separate from the prespecified endpoint."""
import numpy as np

def rank_positions(d,gallery,people):
    assert np.all(np.diff(gallery)>0)
    order=np.argsort(d,axis=1,kind='stable')
    ranks=np.argmax(gallery[order]==people[:,None],axis=1)+1
    genuine=d[np.arange(len(people)),np.searchsorted(gallery,people)]
    independent=1+np.sum((d<genuine[:,None])|((d==genuine[:,None])&(gallery[None,:]<people[:,None])),axis=1)
    np.testing.assert_array_equal(ranks,independent)
    return ranks
