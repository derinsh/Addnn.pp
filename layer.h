#ifndef _LAYER_H
#define _LAYER_H

#include <vector>

class Layer {
public:
  Layer (int in_dim, int out_dim, int bias);

  int in_dim;
  int out_dim;
  int bias;

  std::vector<float> out_vector;

  // Weights
  // pxq * qxr = pxr
  // Wx = y
  // x = in_dim x 1
  // W = out_dim x in_dim
  std::vector<std::vector<float>> weights;

  void init_w(int in, int out);
  
void forward(const std::vector<float> &in_vec, std::vector<float> &out_vector);

  void matmul (const std::vector<float> &in, std::vector<float> &out);
  
};


#endif
