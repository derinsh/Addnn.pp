#ifndef _NETWORK_H
#define _NETWORK_H
#include <vector>

class Network;
class Tensor {
public:
  Tensor (int dim);
  std::vector<float> data;
  Tensor (std::vector<float> &data) : data(data) {}
};

class Edge {
public:
  Edge (Tensor* from, Tensor* to);
  Tensor* from_tensor;
  Tensor* to_tensor;
};

#endif
