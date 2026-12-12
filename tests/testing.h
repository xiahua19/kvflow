// A deliberately tiny test harness: no dependencies, one binary, clear output.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace kvt {

struct TestCase {
  const char* name;
  void (*fn)();
};

std::vector<TestCase>& Registry();
void Fail(const char* file, int line, const std::string& what);

struct Registrar {
  Registrar(const char* name, void (*fn)()) { Registry().push_back(TestCase{name, fn}); }
};

// Renders a value for a failure message without requiring every type to be
// printable.
template <typename T>
std::string Show(const T& v) {
  if constexpr (std::is_floating_point_v<T>) {
    return std::to_string(v);
  } else if constexpr (std::is_integral_v<T> || std::is_enum_v<T>) {
    return std::to_string(static_cast<long long>(v));
  } else if constexpr (std::is_convertible_v<T, std::string_view>) {
    return std::string(std::string_view(v));
  } else {
    return "<value>";
  }
}

template <typename A, typename B>
void CheckEq(const A& a, const B& b, const char* ea, const char* eb, const char* file, int line) {
  if (!(a == b)) {
    Fail(file, line,
         std::string(ea) + " == " + eb + " (" + Show(a) + " vs " + Show(b) + ")");
  }
}

}  // namespace kvt

#define TEST(name)                                         \
  static void name();                                      \
  static kvt::Registrar kvt_reg_##name(#name, &name);      \
  static void name()

#define CHECK(cond)                                   \
  do {                                                \
    if (!(cond)) kvt::Fail(__FILE__, __LINE__, #cond); \
  } while (0)

#define CHECK_EQ(a, b) kvt::CheckEq((a), (b), #a, #b, __FILE__, __LINE__)
