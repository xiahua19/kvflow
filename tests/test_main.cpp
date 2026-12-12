#include "testing.h"

#include <cstring>
#include <exception>

namespace kvt {

namespace {
int g_failures = 0;
const char* g_current = "";
}  // namespace

std::vector<TestCase>& Registry() {
  static std::vector<TestCase> tests;
  return tests;
}

void Fail(const char* file, int line, const std::string& what) {
  g_failures++;
  std::printf("  FAIL %s:%d in %s: %s\n", file, line, g_current, what.c_str());
}

}  // namespace kvt

int main(int argc, char** argv) {
  const char* filter = argc > 1 ? argv[1] : nullptr;
  int ran = 0;
  int failed_tests = 0;
  for (const kvt::TestCase& t : kvt::Registry()) {
    if (filter != nullptr && std::strstr(t.name, filter) == nullptr) continue;
    kvt::g_current = t.name;
    int before = kvt::g_failures;
    std::printf("[ RUN  ] %s\n", t.name);
    std::fflush(stdout);
    try {
      t.fn();
    } catch (const std::exception& e) {
      kvt::Fail(__FILE__, __LINE__, std::string("uncaught exception: ") + e.what());
    } catch (...) {
      kvt::Fail(__FILE__, __LINE__, "uncaught unknown exception");
    }
    ran++;
    if (kvt::g_failures != before) {
      failed_tests++;
      std::printf("[ FAIL ] %s\n", t.name);
    } else {
      std::printf("[  OK  ] %s\n", t.name);
    }
  }
  std::printf("\n%d test(s) run, %d failed, %d check failure(s)\n", ran, failed_tests,
              kvt::g_failures);
  return kvt::g_failures == 0 ? 0 : 1;
}
