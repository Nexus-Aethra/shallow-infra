#pragma once

#include <cstddef>
#include <vector>

namespace si {

float sigmoidf_fast(float x);
float siluf(float x);
float softplusf(float x);
int argmax_vec(const std::vector<float> & v);
void rmsnorm(const float * x, const float * w, int n, float eps, float * y);
void rmsnorm_inplace(float * x, const float * w, int n, float eps);
void l2norm_inplace(float * x, int n, float eps);
void rope_partial(float * x, int head_dim, int pos, int rope_dim, float freq_base);

} // namespace si
