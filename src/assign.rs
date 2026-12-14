//! Nearest-centroid-node assignment of streamline points (kd-tree).

use kiddo::float::kdtree::KdTree;
use kiddo::SquaredEuclidean;
use rayon::prelude::*;

use crate::geometry::P3;

/// kd-tree over centroid nodes. Bucket size is generous because centroid
/// nodes of a straight synthetic bundle can share axis coordinates.
pub struct NodeAssigner {
    tree: KdTree<f32, u32, 3, 64, u32>,
    pub nodes: Vec<P3>,
}

impl NodeAssigner {
    pub fn new(nodes: &[P3]) -> Self {
        let mut tree: KdTree<f32, u32, 3, 64, u32> = KdTree::with_capacity(nodes.len());
        for (i, p) in nodes.iter().enumerate() {
            tree.add(p, i as u32);
        }
        Self {
            tree,
            nodes: nodes.to_vec(),
        }
    }

    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Index of the nearest node and the distance to it.
    #[inline]
    pub fn nearest(&self, p: P3) -> (usize, f32) {
        let nn = self.tree.nearest_one::<SquaredEuclidean>(&p);
        (nn.item as usize, nn.distance.sqrt())
    }

    /// Nearest node per point for every streamline, in parallel.
    pub fn assign_all(&self, streamlines: &[Vec<P3>]) -> Vec<Vec<u32>> {
        streamlines
            .par_iter()
            .map(|s| s.iter().map(|&p| self.nearest(p).0 as u32).collect())
            .collect()
    }
}
