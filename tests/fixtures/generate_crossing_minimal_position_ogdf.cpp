// Records OGDF's exact crossing-minimal vertex moves on random straight-line
// drawings as JSON on standard output.
#include <CGAL/Gmpq.h>
#include <ogdf/basic/Graph.h>
#include <ogdf/basic/GraphAttributes.h>
#include <ogdf/basic/LayoutStatistics.h>
#include <ogdf/basic/basic.h>
#include <ogdf/geometric/CrossingMinimalPosition.h>

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <random>
#include <set>
#include <utility>
#include <vector>

using namespace ogdf;

constexpr int GRAPHS = 60;
constexpr double LOW = -5.0;
constexpr double HIGH = 25.0;

static long crossings(const GraphAttributes& attributes) {
	long sum = 0;
	for (size_t count : LayoutStatistics::numberOfCrossings(attributes)) {
		sum += static_cast<long>(count);
	}
	return sum / 2;
}

int main() {
	std::mt19937_64 random(20261215);
	setSeed(1);
	std::uniform_real_distribution<double> coordinate(0.0, 20.0);
	std::cout << std::setprecision(17) << "{\"oracle\":\"OGDF CrossingMinimalPosition<CGAL::Gmpq>"
			  << " exact\",\"bounding_box\":[" << LOW << "," << LOW << "," << HIGH << "," << HIGH
			  << "],\"cases\":[";
	bool first = true;
	for (int graph = 0; graph < GRAPHS; ++graph) {
		const int count = 5 + static_cast<int>(random() % 6);
		const int edge_count = count + static_cast<int>(random() % (count + 1));
		Graph g;
		std::vector<node> nodes;
		for (int index = 0; index < count; ++index) {
			nodes.push_back(g.newNode());
		}
		std::set<std::pair<int, int>> seen;
		std::vector<std::pair<int, int>> edges;
		while (static_cast<int>(edges.size()) < edge_count) {
			const int source = static_cast<int>(random() % count);
			const int target = static_cast<int>(random() % count);
			if (source == target || !seen.insert(std::minmax(source, target)).second) {
				continue;
			}
			g.newEdge(nodes[source], nodes[target]);
			edges.emplace_back(source, target);
		}
		GraphAttributes attributes(g, GraphAttributes::nodeGraphics | GraphAttributes::edgeGraphics);
		for (node v : nodes) {
			attributes.x(v) = coordinate(random);
			attributes.y(v) = coordinate(random);
			attributes.width(v) = 0.0;
			attributes.height(v) = 0.0;
		}
		for (int index = 0; index < count; ++index) {
			node v = nodes[index];
			if (v->degree() < 2) {
				continue;
			}
			CrossingMinimalPosition<CGAL::Gmpq> solver;
			solver.setExactComputation();
			solver.setBoundingBox(LOW, LOW, HIGH, HIGH);
			const DPoint moved = solver.call(attributes, v);
			const long before = crossings(attributes);
			const double x = attributes.x(v);
			const double y = attributes.y(v);
			attributes.x(v) = moved.m_x;
			attributes.y(v) = moved.m_y;
			const long after = crossings(attributes);
			attributes.x(v) = x;
			attributes.y(v) = y;

			std::cout << (first ? "" : ",") << "{\"positions\":[";
			first = false;
			for (int other = 0; other < count; ++other) {
				std::cout << (other ? "," : "") << "[" << attributes.x(nodes[other]) << ","
						  << attributes.y(nodes[other]) << "]";
			}
			std::cout << "],\"edges\":[";
			for (size_t edge = 0; edge < edges.size(); ++edge) {
				std::cout << (edge ? "," : "") << "[" << edges[edge].first << ","
						  << edges[edge].second << "]";
			}
			std::cout << "],\"node\":" << index << ",\"before\":" << before
					  << ",\"after\":" << after << ",\"moved\":[" << moved.m_x << "," << moved.m_y
					  << "]}";
		}
	}
	std::cout << "]}" << std::endl;
}
