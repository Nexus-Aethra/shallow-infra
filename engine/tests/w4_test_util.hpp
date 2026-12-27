// W4 test shared helpers: CHECK counter, config resolution, spec loading.
#pragma once

#include "../model_spec.hpp"

#include <cstdio>
#include <fstream>
#include <string>

namespace w4test {

inline int & failures() {
    static int f = 0;
    return f;
}

inline int & checks() {
    static int c = 0;
    return c;
}

#define W4_CHECK(cond)                                                                              \
    do {                                                                                            \
        ++w4test::checks();                                                                         \
        if (!(cond)) {                                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            ++w4test::failures();                                                                   \
        }                                                                                           \
    } while (0)

#define W4_CHECK_EQ(a, b)                                                                           \
    do {                                                                                            \
        ++w4test::checks();                                                                         \
        const auto w4_a_ = (a);                                                                     \
        const auto w4_b_ = (b);                                                                     \
        if (!(w4_a_ == w4_b_)) {                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s == %s (%lld vs %lld)\n", __FILE__, __LINE__, #a,  \
                         #b, static_cast<long long>(w4_a_), static_cast<long long>(w4_b_));        \
            ++w4test::failures();                                                                   \
        }                                                                                           \
    } while (0)

inline std::string resolveConfig(const std::string & dir, const std::string & name) {
    for (const std::string & p :
         {dir + "/" + name, "../" + dir + "/" + name, "../../" + dir + "/" + name,
          "../../../" + dir + "/" + name, "/home/wpp/si-wt/w4/configs/" + name,
          "/home/wpp/shallow-infra/configs/" + name}) {
        std::ifstream f(p);
        if (f.good()) return p;
    }
    return dir + "/" + name;
}

inline bool loadSpec(const std::string & cfg_dir, const std::string & name,
                     si::ModelSpec & spec, std::string & err) {
    const std::string path = resolveConfig(cfg_dir, name);
    if (!si::load_model_spec_file(path, spec, &err)) {
        std::fprintf(stderr, "FAIL load %s: %s\n", path.c_str(), err.c_str());
        return false;
    }
    return true;
}

inline int finish(const char * suite) {
    if (failures() == 0) {
        std::printf("%s: OK (%d checks)\n", suite, checks());
        return 0;
    }
    std::printf("%s: %d FAILURES (%d checks)\n", suite, failures(), checks());
    return 1;
}

} // namespace w4test
