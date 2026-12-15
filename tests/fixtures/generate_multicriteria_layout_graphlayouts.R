# Records graphlayouts radial stress layouts (Brandes and Pich) and SPX crossing counts for the multicriteria layout.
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
  x0 <- graphlayouts:::stress_major(xinit, W, D, 500, 1e-4)
  x <- graphlayouts:::stress_radii(x0, W, D, r, seq(0, 1, 0.2))
  el <- as_edgelist(g, names = FALSE) - 1L
  storage.mode(el) <- "integer"
  spx <- graphlayouts:::spx_major(x0, W, D, el, 2, 500, 1e-4)
  list(
    name = name,
    edges = el,
    radii = r,
    start = xinit,
    expected = x,
    spx_crossings = graphlayouts:::count_crossings(spx, el)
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
