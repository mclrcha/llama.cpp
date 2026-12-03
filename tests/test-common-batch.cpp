#include "common.h"
#include "testing.h"

static void test_seq_rows(testing & t) {
    common_batch batch;
    std::vector<std::vector<int32_t>> rows(3);

    batch.add(10, 0, std::vector<llama_seq_id>{0, 1}, false);
    batch.add(11, 1, 1, false);
    batch.add(12, 1, 0, false);
    batch.add(13, 2, 1, false);
    batch.add_seq(3, 1); // repeated membership still represents one row
    batch.get_seq_rows(rows);
    const std::vector<std::vector<int32_t>> expected = {{0, 2}, {0, 1, 3}, {}};
    t.assert_true("interleaved and shared input rows retain their original indices", rows == expected);

    batch.clear();
    batch.add(14, 0, 2, false);
    batch.get_seq_rows(rows);
    const std::vector<std::vector<int32_t>> next = {{}, {}, {0}};
    t.assert_true("a new batch drops all previous row memberships", rows == next);
}

int main() {
    testing t;
    t.test("seq_rows", test_seq_rows);
    return t.summary();
}
