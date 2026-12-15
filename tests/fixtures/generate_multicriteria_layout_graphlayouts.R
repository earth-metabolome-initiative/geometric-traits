# Records graphlayouts radial stress layouts (Brandes and Pich) for the multicriteria layout.
library(igraph)
library(graphlayouts)
library(jsonlite)

record <- function(name, g) {
  set.seed(42)
  cent <- betweenness(g)
  n <- vcount(g)
  r <- unname(diameter(g) / 2 * (1 - ((cent - min(cent)) / (max(cent) - min(cent) + 1))))
  D <- distances(g, weights = NA)
  W <- 1 / D^2
  diag(W) <- 0
  xinit <- layout_with_mds(g) + matrix(runif(n * 2, -0.1, 0.1), n, 2)
  x <- graphlayouts:::stress_major(xinit, W, D, 500, 1e-4)
  x <- graphlayouts:::stress_radii(x, W, D, r, seq(0, 1, 0.2))
  list(
    name = name,
    edges = as_edgelist(g, names = FALSE) - 1,
    radii = r,
    start = xinit,
    expected = x
  )
}

set.seed(7)
graphs <- list(
  record("zachary", make_graph("Zachary")),
  record("binary_tree", make_tree(31, 2, mode = "undirected")),
  record("lattice", make_lattice(c(5, 5))),
  record("random", largest_component(sample_gnp(24, 0.15)))
)
fixture <- list(graphlayouts_version = as.character(packageVersion("graphlayouts")), cases = graphs)
connection <- gzfile("multicriteria_layout_graphlayouts.json.gz", "w")
writeLines(toJSON(fixture, digits = NA, auto_unbox = TRUE, matrix = "rowmajor"), connection)
close(connection)
