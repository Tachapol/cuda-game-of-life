#include "common/grid.hpp"
#include "cpu/life_cpu.hpp"

#include <cassert>
#include <filesystem>
#include <iostream>
#include <string>

namespace {

void test_block(const std::string& data_dir) {
    const life::Grid initial = life::load_grid_file(data_dir + "/block_4x4.txt");
    const life::Grid after_1 = life::run_cpu(initial, 1);
    const life::Grid after_2 = life::run_cpu(initial, 2);
    assert(life::grids_equal(initial, after_1));
    assert(life::grids_equal(initial, after_2));
    std::cout << "[PASS] block_4x4 (odd=1, even=2)\n";
}

void test_blinker(const std::string& data_dir) {
    const life::Grid initial = life::load_grid_file(data_dir + "/blinker_5x5.txt");
    const life::Grid after_1 = life::run_cpu(initial, 1);
    const life::Grid after_2 = life::run_cpu(initial, 2);

    // After 1 step, horizontal (y=2, x=1..3) becomes vertical (x=2, y=1..3)
    assert(life::count_alive(after_1) == 3);
    assert(after_1.cells[1 * 5 + 2] == 1);
    assert(after_1.cells[2 * 5 + 2] == 1);
    assert(after_1.cells[3 * 5 + 2] == 1);
    assert(!life::grids_equal(initial, after_1));

    // After 2 steps, returns to initial
    assert(life::grids_equal(initial, after_2));
    std::cout << "[PASS] blinker_5x5 (odd=1, even=2)\n";
}

void test_glider_toroidal(const std::string& data_dir) {
    const life::Grid initial = life::load_grid_file(data_dir + "/glider_8x8.txt");
    assert(life::count_alive(initial) == 5);

    // Check intermediate steps crossing boundary
    for (int s : {1, 2, 3, 4, 8, 16, 25, 26}) {
        const life::Grid g = life::run_cpu(initial, s);
        assert(life::count_alive(g) == 5);
    }

    // After 4 steps, glider shifts (+1, +1) mod 8:
    // Initial: (6,5), (7,6), (5,7), (6,7), (7,7)
    // Shifted: (7,6), (0,7), (6,0), (7,0), (0,0)
    const life::Grid after_4 = life::run_cpu(initial, 4);
    assert(after_4.cells[6 * 8 + 7] == 1);
    assert(after_4.cells[7 * 8 + 0] == 1);
    assert(after_4.cells[0 * 8 + 6] == 1);
    assert(after_4.cells[0 * 8 + 7] == 1);
    assert(after_4.cells[0 * 8 + 0] == 1);

    // After 32 steps (4 * 8), glider returns to exact starting state
    const life::Grid after_32 = life::run_cpu(initial, 32);
    assert(life::grids_equal(initial, after_32));
    std::cout << "[PASS] glider_8x8 toroidal wrap (steps 1..4, 32)\n";
}

void test_grid_33x35(const std::string& data_dir) {
    const life::Grid initial = life::load_grid_file(data_dir + "/grid_33x35.txt");
    assert(initial.width == 33 && initial.height == 35);

    const life::Grid after_25 = life::run_cpu(initial, 25);
    const life::Grid after_25_plus_1 = life::run_cpu(after_25, 1);
    const life::Grid after_26 = life::run_cpu(initial, 26);
    assert(life::grids_equal(after_25_plus_1, after_26));

    // File I/O round-trip
    const std::string tmp_path = "/tmp/cpe393_test_33x35_25.txt";
    life::save_grid_file(tmp_path, after_25);
    const life::Grid reloaded = life::load_grid_file(tmp_path);
    assert(life::grids_equal(after_25, reloaded));
    std::filesystem::remove(tmp_path);

    std::cout << "[PASS] grid_33x35 (odd=25, even=26, file round-trip)\n";
}

}  // namespace

int main(int argc, char** argv) {
    const std::string data_dir = (argc > 1) ? argv[1] : "data";
    test_block(data_dir);
    test_blinker(data_dir);
    test_glider_toroidal(data_dir);
    test_grid_33x35(data_dir);
    std::cout << "All CPU tests passed.\n";
    return 0;
}
