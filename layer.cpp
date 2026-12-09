#include "layer.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <random>
#include <vector>

Layer::Layer (int in_dim, int out_dim, float bias) {

    this->in_dim = in_dim;
    this->out_dim = out_dim;
    this->bias = std::vector<float> (out_dim, bias);

    init_w(in_dim, out_dim);
}

void Layer::init_w (int in, int out) {

  weights = std::vector<std::vector<float>> (out, std::vector<float> (in, 1.0));
  
  std::random_device rnd;
  std::mt19937 gen(rnd());

  std::normal_distribution<float> gaus (0.0, 0.1);
  
  for (size_t i = 0; i < out; i++) {

    for (size_t j = 0; j < in; j++) {
      weights[i][j] = gaus(gen);
    }
  }
}

void Layer::forward(const std::vector<float> &in, std::vector<float> &out) {

    matmul(in, out);
}
void Layer::backward(std::vector<float> &in, std::vector<float> &out) {

  // out is either softmax or relu

  // d(l) = ((W(l+1)T * d(l+1)) elem_wise (act'(z(l))))

  // out is incoming d(l+1) = dL/dy
  //
  // dL/dw_ij = dL/y_i * dy_i/dw_ij
  // we got dL/y and we know dy/dw
  // 
  // gradient for layer's parameters : outer prod with cached input

  std::vector<std::vector<float>> dldw(out_dim, std::vector<float>(in_dim));

  // this should be optimized, effc
  for (size_t i = 0; i < out_dim; i++) {

    for (size_t j = 0; j < in_dim; j++) {

      dldw[i][j] = out[i] * in[j];
    }
  }

  // bias diff
  // dL/db_i = dL/dy_i * 1 -> dL/db = out
  std::vector<float> &dldb = out;
  optimize_bias(dldb);

  // dL/dx = WT * dL/dy
  // 
  // VJP
  std::vector<float> dldx(in_dim);

  // pre-transpose W or jump by stride? eff-c ugh

  //size_t stride = in_dim;
  
  for (size_t j = 0; j < out_dim; j++) {

    for (size_t i = 0; i < in_dim; i++) {

      dldx[i] += weights[j][i] * out[j];
    }
  } // jonas is happy :)

  optimize_weights(dldw);

  in = dldx;
}

void Layer::optimize_weights(const std::vector<std::vector<float>> &dldw) {

  assert(weights.size() == dldw.size());
  assert(weights[0].size() == dldw[0].size());

  for (size_t i = 0; i < out_dim; i++) {

    for (size_t j = 0; j < in_dim; j++) {

      weights[i][j] -= eta * dldw[i][j];
    }
  }
}

void Layer::optimize_bias(const std::vector<float> &dldb) {

  assert(bias.size() == dldb.size());
  
  for (size_t i = 0; i < bias.size(); i++) {
    bias[i] -= eta * dldb[i];
  }
}

void Layer::matmul (const std::vector<float> &in, std::vector<float> &out) {

    assert(in.size()==in_dim);
    assert(out.size() == out_dim);
    assert(weights.size()==out_dim);

    for (size_t r = 0; r < weights.size(); r++) {
      float y = 0.0;

      for (size_t c = 0; c < in.size(); c++) {
        y += weights[r][c] * in[c];
      }
      out[r] = y + bias[r];
    }
}


void Relu::forward(const std::vector<float> &in, std::vector<float> &out) {

  assert((in.size() == dim) + (out.size() == dim) == 2);
  
  for (size_t i = 0; i < in.size(); i++) {
    out[i] = in[i] > 0.0 ? in[1] : 0.0;
  }
}
void Relu::backward(std::vector<float> &in, std::vector<float> &out) {

  assert(dim == in.size());
  assert(dim == out.size());

  // optimize won't need
  std::vector<float> d(dim, 0.0);

  for (size_t i = 0; i < dim; i++) {

    d[i] = in[i] > 0.0 ? 1.0 : 0.0;
    d[i] *= out[i];
  }
  in = d;
}

void Softmax::forward (const std::vector<float> &in, std::vector<float> &out) {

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

void Softmax::backward(std::vector<float> &in, std::vector<float> &out) {

  in = out;
}

void Loss::forward(const std::vector<float> &in, std::vector<float> &out) {

  assert(in.size() == in_dim);
  assert(out.size() == out_dim);

  //std::vector<float>::const_iterator max_p = std::max_element(in.begin(), in.end());

  // could check via max or find

  std::vector<float>::iterator true_label =
    std::find(real.begin(), real.end(), 1.0);

  std::ptrdiff_t true_i = std::distance(real.begin(), true_label);
  //bool true_pred = std::distance(in.begin(), max_p) == std::distance(real.begin(), true_label);

  float loss = 0.0;

  for (auto it = in.begin(); it != in.end(); it++) {
    bool true_pred = std::distance(in.begin(), it) == true_i;
    loss += true_pred ? log(*it) : log(1-*it);
  }

  out[0] = -loss; 

  bool correct = std::distance(in.begin(), std::max_element(in.begin(), in.end())) 
            == std::distance(real.begin(), std::max_element(real.begin(), real.end()));

  if (correct) hits++;
}

void Loss::backward(std::vector<float> &in, const std::vector<float> &out) {

  assert(in.size() == in_dim);
  assert(real.size() == in_dim);

  auto &p = in;
  auto &y = real;

  std::vector<float> d (in_dim);

  for (size_t i = 0; i < in.size(); i++) {

    d[i] = p[i] - y[i];
  }

  in = d;
}
