//! Exhaustive maximum common edge subgraph oracle for small labelled graphs.

/// Undirected edge `(source, destination, label)`.
pub type LabeledEdge = (usize, usize, u8);

/// Most edges one injective vertex mapping preserves along with vertex colours
/// and edge labels.
pub fn maximum_common_edge_subgraph_size<C: Copy + PartialEq>(
    first_colors: &[C],
    first_edges: &[LabeledEdge],
    second_colors: &[C],
    second_edges: &[LabeledEdge],
) -> usize {
    if first_colors.len() > second_colors.len() {
        return maximum_common_edge_subgraph_size(
            second_colors,
            second_edges,
            first_colors,
            first_edges,
        );
    }

    let second_order = second_colors.len();
    let mut second_labels = vec![None; second_order * second_order];
    for &(source, destination, label) in second_edges {
        second_labels[source * second_order + destination] = Some(label);
        second_labels[destination * second_order + source] = Some(label);
    }
    let mut earlier_neighbours = vec![Vec::new(); first_colors.len()];
    for &(source, destination, label) in first_edges {
        earlier_neighbours[source.max(destination)].push((source.min(destination), label));
    }

    MappingSearch {
        first_colors,
        second_colors,
        second_labels,
        earlier_neighbours,
        images: vec![0; first_colors.len()],
        used: vec![false; second_order],
    }
    .best_from(0)
}

struct MappingSearch<'a, C> {
    first_colors: &'a [C],
    second_colors: &'a [C],
    second_labels: Vec<Option<u8>>,
    earlier_neighbours: Vec<Vec<(usize, u8)>>,
    images: Vec<usize>,
    used: Vec<bool>,
}

impl<C: Copy + PartialEq> MappingSearch<'_, C> {
    /// Most preserved edges over every injective extension of
    /// `images[..vertex]`.
    fn best_from(&mut self, vertex: usize) -> usize {
        if vertex == self.images.len() {
            return 0;
        }
        let second_order = self.second_colors.len();
        let mut best = 0;
        for image in 0..second_order {
            if self.used[image] {
                continue;
            }
            self.used[image] = true;
            self.images[vertex] = image;
            let preserved = if self.first_colors[vertex] == self.second_colors[image] {
                self.earlier_neighbours[vertex]
                    .iter()
                    .filter(|&&(earlier, label)| {
                        let earlier_image = self.images[earlier];
                        self.first_colors[earlier] == self.second_colors[earlier_image]
                            && self.second_labels[earlier_image * second_order + image]
                                == Some(label)
                    })
                    .count()
            } else {
                0
            };
            best = best.max(preserved + self.best_from(vertex + 1));
            self.used[image] = false;
        }
        best
    }
}
