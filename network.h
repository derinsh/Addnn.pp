#ifndef _NETWORK_H
#define _NETWORK_H
#include <vector>

class Network;

class Tensor {
public:
  std::vector<float> data;
  Tensor (int dim);
  Tensor (std::vector<float> &data) : data(data) {}
};

class Edge {
public:
  Edge (Tensor* from, Tensor* to);
  Tensor* from_tensor;
  Tensor* to_tensor;
};

#endif
