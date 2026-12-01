#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Polygon_mesh_processing/triangulate_hole.h>
#include <cstddef>
#include <iostream>
#include <iterator>
#include <tuple>
#include <vector>

int main() {
  using Kernel = CGAL::Exact_predicates_inexact_constructions_kernel;
  using Point = Kernel::Point_3;
  std::size_t count = 0;
  if (!(std::cin >> count) || count < 3) return 1;
  std::vector<Point> points;
  points.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    double x, y, z;
    if (!(std::cin >> x >> y >> z)) return 2;
    points.emplace_back(x, y, z);
  }
  std::vector<std::tuple<std::size_t, std::size_t, std::size_t>> patch;
  CGAL::Polygon_mesh_processing::triangulate_hole_polyline(
      points, std::back_inserter(patch));
  if (patch.empty()) return 3;
  std::cout << patch.size() << '\n';
  for (const auto& f : patch)
    std::cout << std::get<0>(f) << ' ' << std::get<1>(f) << ' '
              << std::get<2>(f) << '\n';
}
