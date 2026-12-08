#include "layer.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

#include "network.h"

float relu (float in) {
  return in < 0.0 ? 0.0 : in;
}


Layer::Layer (int in_dim, int out_dim, int bias) {

    this->in_dim = in_dim;
    this->out_dim = out_dim;
    this->bias = bias;

    init_w(in_dim, out_dim);
  }

void Layer::init_w (int in, int out) {

  weights = std::vector<std::vector<float>> (out, std::vector<float> (in, 1.0));
  
  std::random_device rnd;
  std::mt19937 gen(rnd());

  std::normal_distribution<float> gaus (1.0, 0.1);
  
  for (size_t i = 0; i < out; i++) {

    for (size_t j = 0; j < in; j++) {
      weights[i][j] = gaus(gen);
    }
  }

  }

void Layer::forward(const std::vector<float> &in_vec, std::vector<float> &out_vector) {

    //std::vector<float> out_vec = std::vector<float>();
    //out_vec.reserve(out_dim);
    matmul(in_vec, out_vector);

    //std::vector<float> out_relu = std::vector<float> ();

    // or just if-assign?
    //for (auto &it : out_vector) {
    //  it = relu(it);
    //}

    //out_vector = out_relu;

    //out_vec = out_relu;
  }

void Layer::matmul (const std::vector<float> &in, std::vector<float> &out) {

    assert(in.size()==in_dim);
    assert(out.size() == out_dim);
    assert(weights.size()==out_dim);

    for (size_t r = 0; r < weights.size(); r++) {
      float y = 0.0 + bias;

      for (size_t c = 0; c < in.size(); c++) {
        y += weights[r][c] * in[c];
      }
      
      out[r] = y;
    }

  }


void Relu::forward(const std::vector<float> &in, std::vector<float> &out) {

  assert((in.size() == dim) + (out.size() == dim) == 2);
  
  for (size_t i = 0; i < in.size(); i++) {
    out[i] = relu(in[i]);
  }
}

void Softmax::forward (const std::vector<float> &in, std::vector<float> &out) {

  std::cout << in.size() << out.size() << dim << std::endl;
  assert((in.size() == dim) + (out.size() == dim) == 2);

  float numer = 0.0;

  // SORCERY
  float m = *std::max_element(in.begin(), in.end());
  
  for (const float& logit : in) {

    numer += std::exp(logit-m);
  }

  assert(numer != 0.0);
  
  for (size_t i = 0; i < in.size(); i++) {

    float prob_k = std::exp(in[i]-m);
    out[i] = prob_k / numer;
  }
}

void Loss::forward(const std::vector<float> &in, std::vector<float> &out) {

  assert(in.size() == in_dim && out.size() == out_dim);

  float m = *std::max_element(in.begin(), in.end());
  
  
  
}
