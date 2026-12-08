#include "layer.h"
#include <cassert>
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
  }

void Layer::forward(const std::vector<float> &in_vec, std::vector<float> &out_vector) {

    std::vector<float> out_vec = std::vector<float>();
    //out_vec.reserve(out_dim);
    matmul(in_vec, out_vector);

    //std::vector<float> out_relu = std::vector<float> ();

    // or just if-assign?
    for (auto &it : out_vector) {
      it = relu(it);
    }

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


class Output: public Layer {

  
};
