import os

import pytest
import torch

from sglang_recurrent.loopspec.tree_upload import upload_cpu_tensors
from sglang_recurrent.loopspec.echo_tree import EchoQ1Tree
from sglang_recurrent.loopspec.echo_tree_gpu import greedy_path_metadata


def sources():
    tree=EchoQ1Tree(tokens=(10,11,12),depths=(0,1,1),
        ancestor_mask=((True,False,False),(True,True,False),(True,False,True)),
        paths=((0,1),(0,2)))
    return (tree.padded_tokens(4,0),tree.absolute_positions(17,width=4),
            *tree.decode_ancestors(4),torch.tensor(tree.tokens,dtype=torch.int32),
            *greedy_path_metadata(tree))


def test_packet_preserves_typed_values_alignment_and_task_ownership():
    tensors=sources()
    views,owners=upload_cpu_tensors(tensors,'cpu')
    assert len(views)==7 and len(owners)==2
    intervals=[]
    for source,view in zip(tensors,views,strict=True):
        torch.testing.assert_close(source,view)
        assert view.data_ptr()%8==0
        start=view.data_ptr()-owners[1].data_ptr()
        intervals.append((start,start+view.numel()*view.element_size()))
    assert all(a[1]<=b[0] for a,b in zip(intervals,intervals[1:]))
    tensors[0].zero_()
    assert views[0].tolist()==[10,11,12,0]
    newer,_=upload_cpu_tensors(sources(),'cpu')
    newer[0].zero_()
    assert views[0].tolist()==[10,11,12,0]


def test_packet_rejects_noncontiguous_input():
    with pytest.raises(ValueError,match='contiguous CPU'):
        upload_cpu_tensors((torch.zeros(3,4).t(),),'cpu')


@pytest.mark.skipif(os.environ.get('LOOPSPEC_RUN_GPU_TESTS')!='1',reason='explicit GPU run')
def test_packet_async_handoff_between_cuda_streams():
    tensors=sources()
    producer,consumer=torch.cuda.Stream(),torch.cuda.Stream()
    ready,done=torch.cuda.Event(),torch.cuda.Event()
    with torch.cuda.stream(producer):
        views,owners=upload_cpu_tensors(tensors,'cuda')
        ready.record(producer)
    assert owners[0].is_pinned()
    consumer.wait_event(ready)
    with torch.cuda.stream(consumer):
        snapshots=[v.clone() for v in views]
        done.record(consumer)
    done.synchronize()
    for source,snapshot in zip(tensors,snapshots,strict=True):
        torch.testing.assert_close(source,snapshot.cpu())
