//! Tests for the Louvain community detection trait.
#![cfg(feature = "std")]

use geometric_traits::{
    impls::ValuedCSR2D,
    prelude::*,
    traits::{LouvainConfig, ModularityError},
};

type WeightedMatrix = ValuedCSR2D<usize, usize, usize, f64>;

fn build_weighted_graph(
    node_count: usize,
    directed_edges: Vec<(usize, usize, f64)>,
) -> WeightedMatrix {
    let mut edges = directed_edges;
    edges.sort_unstable_by(
        |(left_source, left_destination, _), (right_source, right_destination, _)| {
            (left_source, left_destination).cmp(&(right_source, right_destination))
        },
    );

    GenericEdgesBuilder::<_, ValuedCSR2D<usize, usize, usize, f64>>::default()
        .expected_number_of_edges(edges.len())
        .expected_shape((node_count, node_count))
        .edges(edges.into_iter())
        .build()
        .unwrap()
}

fn build_undirected_weighted_graph(
    node_count: usize,
    undirected_edges: Vec<(usize, usize, f64)>,
) -> WeightedMatrix {
    let mut directed_edges = Vec::with_capacity(undirected_edges.len() * 2);
    for (source, destination, weight) in undirected_edges {
        directed_edges.push((source, destination, weight));
        if source != destination {
            directed_edges.push((destination, source, weight));
        }
    }
    build_weighted_graph(node_count, directed_edges)
}

#[test]
fn test_louvain_detects_two_communities() {
    let graph = build_undirected_weighted_graph(
        6,
        vec![
            (0, 1, 10.0),
            (0, 2, 10.0),
            (1, 2, 10.0),
            (3, 4, 10.0),
            (3, 5, 10.0),
            (4, 5, 10.0),
            (2, 3, 0.1),
        ],
    );

    let result = Louvain::<usize>::louvain(&graph, &LouvainConfig::default()).unwrap();
    let partition = result.final_partition();

    assert_eq!(partition.len(), 6);
    assert_eq!(partition[0], partition[1]);
    assert_eq!(partition[1], partition[2]);
    assert_eq!(partition[3], partition[4]);
    assert_eq!(partition[4], partition[5]);
    assert_ne!(partition[0], partition[3]);
}

#[test]
fn test_louvain_is_deterministic_for_a_fixed_seed() {
    let graph = build_undirected_weighted_graph(
        8,
        vec![
            (0, 1, 4.0),
            (0, 2, 4.0),
            (1, 2, 4.0),
            (2, 3, 0.4),
            (3, 4, 4.0),
            (3, 5, 4.0),
            (4, 5, 4.0),
            (5, 6, 0.4),
            (6, 7, 4.0),
            (4, 7, 0.3),
        ],
    );

    let config = LouvainConfig {
        seed: 7,
        resolution: 1.0,
        modularity_threshold: 1.0e-7,
        max_levels: 100,
        max_local_passes: 100,
    };
    let first = Louvain::<usize>::louvain(&graph, &config).unwrap();
    let second = Louvain::<usize>::louvain(&graph, &config).unwrap();

    assert_eq!(first.final_partition(), second.final_partition());
    assert!((first.final_modularity() - second.final_modularity()).abs() <= 1.0e-12);
}

#[test]
fn test_louvain_returns_hierarchy_levels() {
    let graph = build_undirected_weighted_graph(
        6,
        vec![
            (0, 1, 8.0),
            (0, 2, 8.0),
            (1, 2, 8.0),
            (3, 4, 8.0),
            (3, 5, 8.0),
            (4, 5, 8.0),
            (2, 3, 0.2),
        ],
    );

    let result = Louvain::<usize>::louvain(&graph, &LouvainConfig::default()).unwrap();

    assert_ne!(result.levels(), []);
    assert_eq!(result.levels().last().unwrap().partition(), result.final_partition());
    assert!(
        (result.levels().last().unwrap().modularity() - result.final_modularity()).abs() <= 1.0e-12
    );
}

#[test]
fn test_louvain_rejects_non_positive_weights() {
    let graph = build_undirected_weighted_graph(2, vec![(0, 1, 0.0)]);

    let error = Louvain::<usize>::louvain(&graph, &LouvainConfig::default()).unwrap_err();
    assert!(matches!(error, ModularityError::NonPositiveWeight { .. }));
}

#[test]
fn test_louvain_rejects_non_symmetric_matrices() {
    let graph = build_weighted_graph(3, vec![(0, 1, 1.0), (1, 2, 1.0)]);

    let error = Louvain::<usize>::louvain(&graph, &LouvainConfig::default()).unwrap_err();
    assert!(matches!(error, ModularityError::NonSymmetricEdge { .. }));
}

#[test]
fn test_louvain_marker_overflow_returns_error() {
    let graph = build_weighted_graph(300, Vec::new());
    let error = Louvain::<u8>::louvain(&graph, &LouvainConfig::default()).unwrap_err();

    assert!(matches!(error, ModularityError::TooManyCommunities));
}

// --- Step 5: New tests ---

#[test]
fn test_louvain_rejects_zero_resolution() {
    let graph = build_undirected_weighted_graph(2, vec![(0, 1, 1.0)]);
    let config = LouvainConfig { resolution: 0.0, ..LouvainConfig::default() };
    let error = Louvain::<usize>::louvain(&graph, &config).unwrap_err();
    assert!(matches!(error, ModularityError::InvalidResolution));
}

#[test]
fn test_louvain_rejects_nan_resolution() {
    let graph = build_undirected_weighted_graph(2, vec![(0, 1, 1.0)]);
    let config = LouvainConfig { resolution: f64::NAN, ..LouvainConfig::default() };
    let error = Louvain::<usize>::louvain(&graph, &config).unwrap_err();
    assert!(matches!(error, ModularityError::InvalidResolution));
}

#[test]
fn test_louvain_rejects_negative_resolution() {
    let graph = build_undirected_weighted_graph(2, vec![(0, 1, 1.0)]);
    let config = LouvainConfig { resolution: -1.0, ..LouvainConfig::default() };
    let error = Louvain::<usize>::louvain(&graph, &config).unwrap_err();
    assert!(matches!(error, ModularityError::InvalidResolution));
}

#[test]
fn test_louvain_rejects_negative_modularity_threshold() {
    let graph = build_undirected_weighted_graph(2, vec![(0, 1, 1.0)]);
    let config = LouvainConfig { modularity_threshold: -1.0, ..LouvainConfig::default() };
    let error = Louvain::<usize>::louvain(&graph, &config).unwrap_err();
    assert!(matches!(error, ModularityError::InvalidModularityThreshold));
}

#[test]
fn test_louvain_rejects_zero_max_levels() {
    let graph = build_undirected_weighted_graph(2, vec![(0, 1, 1.0)]);
    let config = LouvainConfig { max_levels: 0, ..LouvainConfig::default() };
    let error = Louvain::<usize>::louvain(&graph, &config).unwrap_err();
    assert!(matches!(error, ModularityError::InvalidMaxLevels));
}

#[test]
fn test_louvain_rejects_zero_max_local_passes() {
    let graph = build_undirected_weighted_graph(2, vec![(0, 1, 1.0)]);
    let config = LouvainConfig { max_local_passes: 0, ..LouvainConfig::default() };
    let error = Louvain::<usize>::louvain(&graph, &config).unwrap_err();
    assert!(matches!(error, ModularityError::InvalidMaxLocalPasses));
}

#[test]
fn test_louvain_empty_graph() {
    let graph = build_weighted_graph(0, Vec::new());
    let result = Louvain::<usize>::louvain(&graph, &LouvainConfig::default()).unwrap();
    assert_eq!(result.final_partition(), [] as [usize; 0]);
    assert!(result.final_modularity().abs() <= 1.0e-12);
}

#[test]
fn test_louvain_single_node_no_edges() {
    let graph = build_weighted_graph(1, Vec::new());
    let result = Louvain::<usize>::louvain(&graph, &LouvainConfig::default()).unwrap();
    assert_eq!(result.final_partition().len(), 1);
}

#[test]
fn test_louvain_single_node_self_loop() {
    let graph = build_weighted_graph(1, vec![(0, 0, 1.0)]);
    let result = Louvain::<usize>::louvain(&graph, &LouvainConfig::default()).unwrap();
    assert_eq!(result.final_partition().len(), 1);
}

#[test]
fn test_louvain_disconnected_pairs() {
    let graph = build_undirected_weighted_graph(4, vec![(0, 1, 5.0), (2, 3, 5.0)]);
    let result = Louvain::<usize>::louvain(&graph, &LouvainConfig::default()).unwrap();
    let partition = result.final_partition();
    assert_eq!(partition.len(), 4);
    assert_eq!(partition[0], partition[1]);
    assert_eq!(partition[2], partition[3]);
    assert_ne!(partition[0], partition[2]);
}

#[test]
fn test_louvain_non_square_matrix() {
    let graph: ValuedCSR2D<usize, usize, usize, f64> =
        GenericEdgesBuilder::<_, ValuedCSR2D<usize, usize, usize, f64>>::default()
            .expected_number_of_edges(1)
            .expected_shape((2, 3))
            .edges(vec![(0, 1, 1.0)].into_iter())
            .build()
            .unwrap();
    let error = Louvain::<usize>::louvain(&graph, &LouvainConfig::default()).unwrap_err();
    assert!(matches!(error, ModularityError::NonSquareMatrix { rows: 2, columns: 3 }));
}

#[test]
fn test_louvain_non_finite_weight() {
    let graph = build_weighted_graph(2, vec![(0, 1, f64::INFINITY), (1, 0, f64::INFINITY)]);
    let error = Louvain::<usize>::louvain(&graph, &LouvainConfig::default()).unwrap_err();
    assert!(matches!(error, ModularityError::NonFiniteWeight { .. }));
}

#[test]
fn test_louvain_modularity_bounds() {
    let graph = build_undirected_weighted_graph(
        6,
        vec![
            (0, 1, 10.0),
            (0, 2, 10.0),
            (1, 2, 10.0),
            (3, 4, 10.0),
            (3, 5, 10.0),
            (4, 5, 10.0),
            (2, 3, 0.1),
        ],
    );
    let result = Louvain::<usize>::louvain(&graph, &LouvainConfig::default()).unwrap();
    let modularity = result.final_modularity();
    assert!(modularity >= -0.5, "modularity {modularity} < -0.5");
    assert!(modularity <= 1.0, "modularity {modularity} > 1.0");
    assert!(modularity > 0.3, "modularity {modularity} <= 0.3 for two-community graph");
}

#[test]
fn test_louvain_negative_weight() {
    let graph = build_weighted_graph(2, vec![(0, 1, -1.0), (1, 0, -1.0)]);
    let error = Louvain::<usize>::louvain(&graph, &LouvainConfig::default()).unwrap_err();
    assert!(matches!(error, ModularityError::NonPositiveWeight { .. }));
}

#[test]
fn test_louvain_subnormal_self_loop_does_not_produce_nan() {
    let graph = build_weighted_graph(1, vec![(0, 0, 6.4758e-319)]);
    let result = Louvain::<usize>::louvain(&graph, &LouvainConfig::default()).unwrap();
    assert_eq!(result.final_partition().len(), 1);
    let modularity = result.final_modularity();
    assert!(modularity.is_finite(), "modularity must be finite, got {modularity}");
}

#[test]
fn test_louvain_handles_isolated_nodes_in_mixed_graph() {
    // Nodes 2 and 3 are isolated (zero degree), while 0 and 1 form a
    // connected undirected component.
    let graph = build_weighted_graph(4, vec![(0, 1, 3.0), (1, 0, 3.0)]);
    let result = Louvain::<usize>::louvain(&graph, &LouvainConfig::default()).unwrap();
    let partition = result.final_partition();

    assert_eq!(partition.len(), 4);
    assert_eq!(partition[0], partition[1]);
    assert!(result.final_modularity().is_finite());
}

/// The callback fires once per recorded level, counting up from 1.
#[test]
fn test_louvain_progress_reports_every_level() {
    let graph = build_undirected_weighted_graph(
        8,
        vec![
            (0, 1, 4.0),
            (0, 2, 4.0),
            (1, 2, 4.0),
            (2, 3, 0.4),
            (3, 4, 4.0),
            (3, 5, 4.0),
            (4, 5, 4.0),
            (5, 6, 0.4),
            (6, 7, 4.0),
            (4, 7, 0.3),
        ],
    );
    let config = LouvainConfig::default();

    let mut observed: Vec<usize> = Vec::new();
    let result =
        Louvain::<usize>::louvain_with_progress(&graph, &config, &mut |level| observed.push(level))
            .unwrap();

    let expected: Vec<usize> = (1..=result.levels().len()).collect();
    assert_eq!(observed, expected);
    assert_ne!(observed, [] as [usize; 0]);
}

/// `louvain_with_progress` returns exactly what `louvain` returns.
#[test]
fn test_louvain_progress_variant_matches_plain_result() {
    let graph = build_undirected_weighted_graph(
        6,
        vec![
            (0, 1, 10.0),
            (0, 2, 10.0),
            (1, 2, 10.0),
            (3, 4, 10.0),
            (3, 5, 10.0),
            (4, 5, 10.0),
            (2, 3, 0.1),
        ],
    );
    let config = LouvainConfig::default();

    let plain = Louvain::<usize>::louvain(&graph, &config).unwrap();
    let with_progress =
        Louvain::<usize>::louvain_with_progress(&graph, &config, &mut |_| {}).unwrap();

    assert_eq!(plain.final_partition(), with_progress.final_partition());
    assert_eq!(plain.levels().len(), with_progress.levels().len());
}

/// A path `0 - 1 - ... - (node_count - 1)` with unit weights.
fn build_path_graph(node_count: usize) -> WeightedMatrix {
    build_undirected_weighted_graph(
        node_count,
        (0..node_count - 1).map(|node| (node, node + 1, 1.0)).collect(),
    )
}

fn number_of_communities(partition: &[usize]) -> usize {
    partition.iter().copied().max().map_or(0, |max| max + 1)
}

#[test]
fn test_louvain_merges_nodes_with_self_loops_below_the_resolution_threshold() {
    // Two nodes with self-loops of weight 2 joined by an edge of weight 1.
    // Merging them scores 1 - gamma, keeping them apart 2/3 - gamma/2, so they
    // belong together exactly when gamma < 2/3.
    let graph = build_undirected_weighted_graph(2, vec![(0, 0, 2.0), (1, 1, 2.0), (0, 1, 1.0)]);

    let merged =
        Louvain::<usize>::louvain(&graph, &LouvainConfig { resolution: 0.5, ..Default::default() })
            .unwrap();
    assert_eq!(merged.final_partition(), &[0, 0]);
    assert!((merged.final_modularity() - 0.5).abs() <= 1.0e-12);

    let apart =
        Louvain::<usize>::louvain(&graph, &LouvainConfig { resolution: 1.0, ..Default::default() })
            .unwrap();
    assert_eq!(apart.final_partition(), &[0, 1]);
}

#[test]
fn test_louvain_path_coarsens_as_the_resolution_falls() {
    let graph = build_path_graph(12);
    let mut previous_communities = usize::MAX;

    for resolution in [2.0, 1.0, 0.5, 0.1, 0.05] {
        let config = LouvainConfig { resolution, ..LouvainConfig::default() };
        let result = Louvain::<usize>::louvain(&graph, &config).unwrap();
        let single_community =
            UndirectedModularity::<usize>::undirected_modularity(&graph, &[0; 12], resolution)
                .unwrap();
        let communities = number_of_communities(result.final_partition());

        assert!(
            result.final_modularity() >= single_community - 1.0e-12,
            "resolution {resolution}: {} below the single community's {single_community}",
            result.final_modularity(),
        );
        assert!(
            communities <= previous_communities,
            "resolution {resolution}: {communities} communities after {previous_communities}",
        );
        previous_communities = communities;
    }

    assert_eq!(previous_communities, 1);
}
