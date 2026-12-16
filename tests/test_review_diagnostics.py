"""Synthetic rank and deterministic-tie checks, not gait-performance experiments."""
import numpy as np
import pytest
from gait_transfer.review_diagnostics import rank_positions

def test_fifth_position_boundary_and_id_ties():
    d=np.array([[0.,0.,0.,0.,0.,0.],[5.,4.,3.,2.,1.,0.]])
    np.testing.assert_array_equal(rank_positions(d,np.arange(1,7),np.array([5,1])),[5,6])

def test_rank_invariant_to_strictly_increasing_affine_transform():
    d=np.array([[.3,.1,.2],[.2,.2,.1]])
    gallery=np.array([11,23,41]);people=np.array([11,23])
    np.testing.assert_array_equal(rank_positions(d,gallery,people),[3,3])
    np.testing.assert_array_equal(rank_positions(3*d+7,gallery,people),[3,3])

def test_unsorted_gallery_is_rejected():
    with pytest.raises(AssertionError):
        rank_positions(np.zeros((1,3)),np.array([3,1,2]),np.array([1]))
